from pathlib import Path

from analyzer.core.analysis import loadAnalysis, getSamples
from collections import defaultdict
from analyzer.configuration import CONFIG
from analyzer.core.executors import getPremadeExcutors, ExecutionTask
from analyzer.utils.structure_tools import getWithMeta, globWithMeta
from analyzer.core.results import loadResults
from analyzer.core.event_collection import buildMissingFileset
from analyzer.logging import logger


def getUniqueFilename(file_name):
    p = Path(file_name)
    orig_stem = p.stem
    i = 1
    while p.exists():
        p = p.with_stem(orig_stem + "_" + str(i))
        i += 1
    return p


class Saver:
    def __init__(self, output):
        self.output = output

    def __call__(self, key, result):
        """Write atomically (temporary file + rename in the output directory);
        never overwrites an existing result.  Returns the path written."""
        from analyzer.utils.atomic_io import atomicWriteBytes

        if result is None:
            raise RuntimeError(f"No serialized result to save for {key}")
        self.output.mkdir(exist_ok=True, parents=True)
        output_file = self.output / f"{key}.result"
        real_path = getUniqueFilename(output_file)
        logger.info(f"Saving file '{real_path}'")
        return atomicWriteBytes(real_path, result)


def getRepos(extra_dataset_paths=None, extra_era_paths=None):
    from analyzer.core.datasets import DatasetRepo
    from analyzer.core.era import EraRepo

    extra_dataset_paths = extra_dataset_paths or []
    extra_era_paths = extra_era_paths or []

    default_dataset_paths = CONFIG.datasets.default_dataset_paths
    default_era_paths = CONFIG.datasets.default_era_paths

    dataset_repo = DatasetRepo()
    era_repo = EraRepo()

    for path in default_dataset_paths + extra_dataset_paths:
        dataset_repo.addFromDirectory(path)
    for path in default_era_paths + extra_era_paths:
        era_repo.addFromDirectory(path)

    return dataset_repo, era_repo


def getMatchedCollections(dataset_repo, descs):
    ret = defaultdict(list)
    for k in dataset_repo:
        for desc in descs:
            matched = desc.dataset.match(k)
            if matched:
                ret[k].append(desc)
    return ret


def getTasks(
    dataset_repo,
    era_repo,
    dataset_descs,
    location_priorities=None,
    filter_dataset=None,
    filter_sample=None,
):
    todo = []
    matched = getMatchedCollections(dataset_repo, dataset_descs)
    if any(len(x) != 1 for x in matched.values()):
        raise RuntimeError("More than one matching pattern.")
    todo = [(k, x[0]) for k, x in matched.items()]
    ret = []
    if filter_dataset:
        todo = [(k, v) for k, v in todo if filter_dataset.match(k)]
    for dataset_name, desc in todo:
        dataset = dataset_repo[dataset_name]
        for sample in dataset:
            if filter_sample is not None and not filter_sample.match(sample.name):
                continue
            sample, meta = getWithMeta(dataset, sample.name)
            meta = dict(meta)
            meta["era"] = era_repo[meta["era"]]
            meta["mc_normalization"] = desc.mc_normalization.value
            file_set = sample.source.getFileSet(location_priorities=location_priorities)
            ret.append(
                ExecutionTask(
                    file_set=file_set,
                    metadata=meta,
                    pipelines=desc.pipelines,
                    output_name=meta["dataset_name"] + "__" + meta["sample_name"],
                )
            )
    return ret


def getTasksExplicit(
    dataset_repo, era_repo, dataset_descs, samples, location_priorities=None
):
    ret = []
    for dataset_name, sample_name in samples:
        matched = [x for x in dataset_descs if x.dataset.match(dataset_name)]
        if len(matched) != 1:
            raise RuntimeError("More than one matching pattern")
        pipelines = matched[0].pipelines
        dataset = dataset_repo[dataset_name]
        sample, meta = getWithMeta(dataset, sample_name)
        meta = dict(meta)
        meta["era"] = era_repo[meta["era"]]
        meta["mc_normalization"] = matched[0].mc_normalization.value
        file_set = sample.source.getFileSet(location_priorities=location_priorities)
        ret.append(
            ExecutionTask(
                file_set=file_set,
                metadata=meta,
                pipelines=pipelines,
                output_name=meta["dataset_name"] + "__" + meta["sample_name"],
            )
        )
    return ret


SUMMARY_NAME = "run_summary.json"


def runTasks(
    analyzer, tasks, executor, output, max_sample_events=None, strict=False, summary_path=None,
    preflight=None, retry=None, fail_fast=None, analysis=None, provenance=None,
):
    """Run ``tasks`` and write their results and a run summary.

    Returns the ``RunReport``.  A result's provenance counts as processed only
    once the result has been written; failed writes, failed chunks, files
    that could not be prepared and executor errors are recorded as failures
    (see ``analyzer.core.run_report``).  The summary is written to
    ``summary_path`` (default ``<output>/run_summary.json``, a new name if
    that exists) even if the executor raises.

    F3 options: ``preflight`` (``analyzer.core.preflight.PreflightOptions``):
    submit-side resource, lint and input-schema checks before the executor
    starts, and with ``canary`` a small chunk per task group on the workers
    (result discarded) before the bulk submission; any preflight failure
    stops the run before processing.  ``retry``
    (``analyzer.core.retry.RetryPolicy``): bounded retries of transient
    failures per chunk / file.  ``fail_fast``: stop after this many
    deterministic failures with one signature (unstarted work stays
    missing).  An expected-input snapshot (``analyzer.core.snapshot``) is
    written next to the summary.
    """
    from analyzer.core.run_report import ProcessingFailure, RunReport
    from analyzer.core.snapshot import productionProvenance, writeSnapshot

    report = RunReport(strict=strict, max_sample_events=max_sample_events, fail_fast=fail_fast)
    report.registerTasks(tasks)
    if provenance is None:
        provenance = productionProvenance(executor_name=type(executor).__name__)
    provenance = {**provenance, "strict": strict, "max_sample_events": max_sample_events,
                  "retry": None if retry is None else dict(max_retries=retry.max_retries, delay=retry.delay),
                  "preflight": None if preflight is None else dict(schema=preflight.schema, canary=preflight.canary)}

    def finish():
        report.writeSummary(summary_path)
        try:
            writeSnapshot(report, output, provenance)
        except Exception as e:  # noqa: BLE001 - the summary is already written
            logger.error(f"Could not write the expected-input snapshot: {type(e).__name__}: {e}")
    output = Path(output)
    summary_path = Path(summary_path) if summary_path else getUniqueFilename(output / SUMMARY_NAME)

    needed_resources = set()
    for task in tasks:
        needed_resources |= set(analyzer.neededResources(task.metadata))
    needed_resources = list(needed_resources)

    saver = Saver(output)
    try:
        if preflight is not None:
            from analyzer.core.preflight import runSubmitPreflight

            representatives = runSubmitPreflight(analysis, analyzer, tasks, report, preflight)
            if report.failures:
                logger.error(f"Preflight failed ({len(report.failures)} problem(s)); nothing processed.")
                finish()
                return report
        executor.setup(needed_resources)
        if preflight is not None and preflight.canary:
            from analyzer.core.preflight import runCanaries

            runCanaries(executor, analyzer, representatives, report, preflight, retry)
            if report.failures:
                logger.error("Worker canary failed; nothing processed.")
                finish()
                return report
        run_kwargs = dict(max_sample_events=max_sample_events, report=report)
        if retry is not None:  # executors without retry support keep working
            run_kwargs["retry"] = retry
        for result in executor.run(analyzer, tasks, **run_kwargs):
            try:
                path = saver(result.output_name, result.result)
            except Exception as e:  # noqa: BLE001 - recorded; exit status != 0
                report.recordWriteFailure(result.output_name, result.result, e)
                continue
            report.recordWritten(result.output_name, result.result, path)
        if report.abortRequested:
            report.recordFailure(ProcessingFailure(
                stage="executor", exception_type="FailFastAbort", message=report.abort_reason,
                classification="deterministic"))
    except BaseException as e:
        report.recordFailure(ProcessingFailure.fromException("executor", e))
        finish()
        raise
    finish()
    return report


def datasetSamples(dataset_repo, dataset_names):
    return {ds: sorted(x.name for x in dataset_repo[ds]) for ds in sorted(dataset_names)}


def runFromPath(
    path,
    output,
    executor_name,
    max_sample_events=None,
    filter_dataset=None,
    filter_sample=None,
    limit_pipelines=None,
    return_analyzer=False,
    strict=False,
    summary_path=None,
    return_report=False,
    preflight=None,
    retry=None,
    fail_fast=None,
):
    from analyzer.utils.querying import BasePattern
    from analyzer.core.serialization import converter

    logger.info(f'Running analysis from path "{path}" with executor {executor_name}')
    output = Path(output)
    analysis = loadAnalysis(path)
    dataset_repo, era_repo = getRepos(
        analysis.extra_dataset_paths, analysis.extra_era_paths
    )
    all_executors = getPremadeExcutors()
    all_executors = {**all_executors, **analysis.extra_executors}

    executor = all_executors[executor_name]

    filters = dict(filter_dataset=filter_dataset, filter_sample=filter_sample)
    if filter_dataset is not None:
        filter_dataset = converter.structure(filter_dataset, BasePattern)
    if filter_sample is not None:
        filter_sample = converter.structure(filter_sample, BasePattern)

    tasks = getTasks(
        dataset_repo,
        era_repo,
        analysis.event_collections,
        location_priorities=analysis.location_priorities,
        filter_dataset=filter_dataset,
        filter_sample=filter_sample,
    )
    logger.info("Initializing analyzer")
    for t in tasks:
        analysis.analyzer.initModules(t.metadata)
    logger.info(
        f"Preparing to run {len(tasks)} tasks. Max events per sample is {max_sample_events}"
    )
    from analyzer.core.snapshot import productionProvenance

    report = runTasks(
        analysis.analyzer, tasks, executor, output, max_sample_events=max_sample_events,
        strict=strict, summary_path=summary_path, preflight=preflight, retry=retry,
        fail_fast=fail_fast, analysis=analysis,
        provenance=productionProvenance(path, executor_name, {
            "command": "run", **{k: v if v is None else str(v) for k, v in filters.items()},
            # every sample of each produced dataset at production time, so a
            # filtered snapshot cannot stand in for a whole dataset
            "dataset_samples": datasetSamples(dataset_repo, {t.metadata["dataset_name"] for t in tasks})}),
    )
    if return_analyzer:
        return analysis.analyzer
    if return_report:
        return report


def patchFromPath(
    path,
    existing,
    output,
    executor_name,
    filter_dataset=None,
    filter_sample=None,
    limit_pipelines=None,
    strict=False,
    summary_path=None,
    preflight=None,
    retry=None,
    fail_fast=None,
):

    from analyzer.utils.querying import BasePattern
    from analyzer.core.serialization import converter

    logger.info(f'Running analysis from path "{path}" with executor {executor_name}')
    output = Path(output)
    analysis = loadAnalysis(path)
    dataset_repo, era_repo = getRepos(
        analysis.extra_dataset_paths, analysis.extra_era_paths
    )
    all_executors = getPremadeExcutors()
    all_executors.update(analysis.extra_executors)
    executor = all_executors[executor_name]

    if filter_dataset is not None:
        filter_dataset = converter.structure(filter_dataset, BasePattern)
    if filter_sample is not None:
        filter_sample = converter.structure(filter_sample, BasePattern)

    results = loadResults(existing, peek_only=True)

    provenances = globWithMeta(results, ("*", "*", "_provenance"))
    all_samples = getSamples(
        analysis,
        dataset_repo,
        filter_dataset=filter_dataset,
        filter_sample=filter_sample,
    )
    present = set((x["dataset_name"], x["sample_name"]) for _, x in provenances)
    missing = sorted(all_samples - present)
    missing_tasks = getTasksExplicit(
        dataset_repo,
        era_repo,
        analysis.event_collections,
        missing,
        location_priorities=analysis.location_priorities,
    )

    # matched = getMatchedCollections(dataset_repo, analysis.event_collections)
    all_tasks = missing_tasks

    for provenance, meta in provenances:
        dataset_name = meta["dataset_name"]
        sample_name = meta["sample_name"]
        n_events = meta["n_events"]
        if provenance.chunked_events == n_events:
            continue
        s = dataset_repo[dataset_name][sample_name]
        source = s.source
        task = getTasksExplicit(
            dataset_repo,
            era_repo,
            analysis.event_collections,
            [(dataset_name, sample_name)],
            location_priorities=analysis.location_priorities,
        )[0]
        task.file_set = buildMissingFileset(
            source, provenance.file_set, location_priorities=analysis.location_priorities
        )
        if not task.file_set.empty:
            all_tasks.append(task)

    logger.info(f"Preparing to run {len(all_tasks)} tasks.")
    from analyzer.core.snapshot import productionProvenance

    return runTasks(
        analysis.analyzer, all_tasks, executor, output, strict=strict, summary_path=summary_path,
        preflight=preflight, retry=retry, fail_fast=fail_fast, analysis=analysis,
        provenance=productionProvenance(path, executor_name, {"command": "patch", "existing": list(existing)}),
    )
