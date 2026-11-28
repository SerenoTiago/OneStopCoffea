"""Production preflight (F3): checks before processing, recorded as F1
``preflight`` / ``canary`` failures.

* **Module resources** (submit host): ``module.preflight(metadata)`` for
  every module of the pipelines each task actually runs, skipping modules
  whose ``should_run`` is false for that metadata; once per distinct
  (module, sample type, era, dataset) combination.  Modules validate their
  own payloads (checksums, keys, signatures, representative evaluations);
  the default is the module's ``preloadForMeta``.
* **Configuration**: ``osca lint`` errors (``runLint``), including the
  NominalJetCalibration / Type1PuppiMET coupling.
* **Input schema**: per group of tasks with the same pipelines, sample type,
  era and NanoAOD version, one representative input is opened with the
  NanoAOD schema the analysis uses (``mode="virtual"``: no event data read);
  every declared module input not produced by an earlier module must exist,
  plus the modules' own ``preflightSchema`` checks.  An input that cannot be
  opened is reported as inaccessible (not as a schema problem) and the next
  candidate is tried (up to ``schema_files``).  This cannot prove that every
  file of a dataset has the same schema.
* **Canary** (worker side): per group, the module checks and a small entry
  range of the representative file run through ``executor.runOnWorkers``;
  its result is serialized and discarded, never saved, so it cannot
  contribute to the production results.
"""

from __future__ import annotations

import logging
import socket
import sys

from attrs import define

from analyzer.core.columns import Column
from analyzer.core.run_report import ProcessingFailure

logger = logging.getLogger("analyzer")


@define
class PreflightOptions:
    schema: bool = True
    canary: bool = False
    canary_events: int = 200
    schema_files: int = 3
    canary_timeout: float | None = 1800.0


def groupKey(task):
    meta = task.metadata
    st = meta.get("sample_type")
    era = meta.get("era")
    era_name = era.get("name") if hasattr(era, "get") else str(era)
    nano = (meta.get("other_data") or {}).get("nanoversion")
    return (tuple(sorted(task.pipelines)), getattr(st, "value", st), era_name, nano)


def _pipelineModules(analyzer, pipelines, metadata):
    from analyzer.core.analysis_modules import AnalyzerModule

    for name in pipelines:
        for m in analyzer.base_pipelines[name]:
            if not isinstance(m, AnalyzerModule):
                continue  # event source
            if m.should_run is not None and not m.should_run.evaluate(metadata):
                continue
            yield name, m


def modulePreflight(analyzer, metadata, pipelines, seen=None):
    """[(module name, exception)] of failing ``module.preflight`` calls."""
    st = metadata.get("sample_type")
    era = metadata.get("era")
    mkey = (getattr(st, "value", st), era.get("name") if hasattr(era, "get") else str(era),
            metadata.get("dataset_name"))
    errors = []
    for _, m in _pipelineModules(analyzer, pipelines, metadata):
        key = (id(m), mkey)
        if seen is not None:
            if key in seen:
                continue
            seen.add(key)
        try:
            m.preflight(metadata)
        except Exception as e:  # noqa: BLE001 - reported
            errors.append((m.name(), e))
    return errors


def requiredInputs(analyzer, pipelines, metadata):
    """Declared inputs not produced by an earlier module of the pipeline."""
    out = set()
    for name in pipelines:
        produced = []
        for _, m in _pipelineModules(analyzer, [name], metadata):
            inputs = m.inputs(metadata)
            if inputs != "EVENTS":
                for c in inputs:
                    c = Column(c)
                    if c.fields and c.fields[0] in ("Selection", "Weights", "INTERNAL_USE"):
                        continue
                    if not any(p.contains(c) for p in produced):
                        out.add(c)
            outputs = m.outputs(metadata)
            if outputs != "EVENTS":
                produced += [Column(c) for c in outputs]
    return sorted(out, key=str)


def eventFields(events):
    out = {}
    for f in events.fields:
        sub = events[f]
        out[f] = set(getattr(sub, "fields", []) or [])
    return out


def missingInputs(required, fields):
    missing = []
    for c in required:
        head, rest = c.fields[0], c.fields[1:]
        if head not in fields:
            missing.append(str(c))
        elif rest and rest[0] not in fields[head]:
            missing.append(str(c))
    return missing


def openRepresentative(path, tree_name="Events"):
    """(fields, nevents) of an input via the NanoAOD schema (no event data)."""
    import uproot
    from coffea.nanoevents import NanoAODSchema, NanoEventsFactory

    nevents = uproot.open({path: None})[tree_name].num_entries
    events = NanoEventsFactory.from_root({path: tree_name}, schemaclass=NanoAODSchema,
                                         entry_stop=min(nevents, 1), mode="virtual").events()
    return eventFields(events), nevents


def runSubmitPreflight(analysis, analyzer, tasks, report, options: PreflightOptions, open_file=openRepresentative):
    """Submit-side checks; returns {group key: representative (path, tree, nevents)}."""
    from analyzer.core.linting import LintLevel, runLint

    checks = {"modules": 0, "lint": None, "schema_groups": 0, "schema_files_opened": 0, "groups": []}
    # configuration
    if analysis is not None:
        msgs = runLint(analysis)
        checks["lint"] = [str(m) for m in msgs]
        for msg in msgs:
            if msg.level == LintLevel.ERROR:
                report.recordFailure(ProcessingFailure(
                    stage="preflight", exception_type="LintError", message=str(msg),
                    classification="deterministic"))
    # module resources
    seen = set()
    for task in tasks:
        for name, e in modulePreflight(analyzer, task.metadata, task.pipelines, seen):
            report.recordFailure(ProcessingFailure.fromException(
                "preflight", RuntimeError(f"{name}: {type(e).__name__}: {e}"),
                metadata=task.metadata, output_name=task.output_name,
                classification="deterministic"))
        checks["modules"] = len(seen)
    # schema
    groups = {}
    for task in tasks:
        groups.setdefault(groupKey(task), []).append(task)
    representatives = {}
    if options.schema:
        for key, group in groups.items():
            checks["schema_groups"] += 1
            candidates = [(t, p, info.tree_name or "Events") for t in group for p, info in t.file_set.files.items()]
            tried = []
            for task, path, tree in candidates[: max(1, options.schema_files)]:
                try:
                    fields, nevents = open_file(path, tree)
                except Exception as e:  # noqa: BLE001 - inaccessible, try the next one
                    tried.append(f"{path}: {type(e).__name__}: {str(e)[:200]}")
                    continue
                checks["schema_files_opened"] += 1
                meta = task.metadata
                problems = []
                missing = missingInputs(requiredInputs(analyzer, task.pipelines, meta), fields)
                if missing:
                    problems.append(f"missing input branches/collections {missing}")
                for _, m in _pipelineModules(analyzer, task.pipelines, meta):
                    problems += m.preflightSchema(meta, fields)
                for prob in problems:
                    report.recordFailure(ProcessingFailure(
                        stage="preflight", exception_type="SchemaError", message=prob,
                        dataset_name=meta["dataset_name"], sample_name=meta["sample_name"],
                        output_name=task.output_name, file_path=path, classification="deterministic"))
                representatives[key] = (task, path, tree, nevents)
                checks["groups"].append(dict(group=list(map(str, key)), file=path, nevents=nevents,
                                             problems=problems, inaccessible_tried=tried))
                break
            else:
                t = group[0]
                report.recordFailure(ProcessingFailure(
                    stage="preflight", exception_type="InputInaccessible",
                    message=f"schema not verified: no representative input could be opened ({tried})",
                    dataset_name=t.metadata["dataset_name"], sample_name=t.metadata["sample_name"],
                    output_name=t.output_name, classification="unknown"))
                checks["groups"].append(dict(group=list(map(str, key)), file=None, inaccessible_tried=tried))
    report.preflight = {**(report.preflight or {}), "submit": checks}
    return representatives


@define
class CanaryItem:
    analyzer: object
    metadata: dict
    pipelines: list
    file_path: str
    tree_name: str
    n_events: int
    file_nevents: int
    retry: object = None  # RetryPolicy: transient failures retried as in production


def canaryCheck(item: CanaryItem):
    """Worker-side: module checks, then a small entry range end to end
    (analysis, finalize, serialization).  The result is discarded."""
    import copy

    import correctionlib

    from analyzer.core.event_collection import FileChunk
    from analyzer.core.executors.finalizers import basicFinalizer

    errors = modulePreflight(item.analyzer, item.metadata, item.pipelines)
    if errors:
        name, e = errors[0]
        raise RuntimeError(f"{name}: {type(e).__name__}: {e}")
    from analyzer.core.retry import callWithRetry

    chunk = FileChunk(item.file_path, 0, item.n_events, item.tree_name, None, None, item.file_nevents)

    def attempt():
        a = copy.deepcopy(item.analyzer)
        res = a.run(chunk, item.metadata, item.pipelines)
        res.finalize(basicFinalizer)
        return res.toBytes()

    out = callWithRetry(attempt, item.retry, f"canary chunk of {item.file_path}")
    if out.exception is not None:
        raise out.exception
    return dict(host=socket.gethostname(), events=item.n_events, result_bytes=len(out.value),
                attempts=out.attempts, python=sys.version.split()[0], correctionlib=correctionlib.__version__)


def runCanaries(executor, analyzer, representatives, report, options: PreflightOptions, retry=None):
    items, keys = [], []
    for key, (task, path, tree, nevents) in representatives.items():
        n = max(1, min(options.canary_events, nevents)) if nevents else options.canary_events
        items.append(CanaryItem(analyzer, task.metadata, list(task.pipelines), path, tree, n, nevents, retry))
        keys.append((key, task))
    results = executor.runOnWorkers(canaryCheck, items, timeout=options.canary_timeout) if items else []
    summary = []
    for (key, task), (ok, value) in zip(keys, results):
        if ok:
            summary.append(dict(group=list(map(str, key)), ok=True, **value))
        else:
            report.recordFailure(ProcessingFailure.fromException(
                "canary", value, metadata=task.metadata, output_name=task.output_name,
                file_path=items[keys.index((key, task))].file_path))
            summary.append(dict(group=list(map(str, key)), ok=False,
                                error=f"{type(value).__name__}: {str(value)[:300]}"))
    report.preflight = {**(report.preflight or {}), "canary": summary}
    return summary
