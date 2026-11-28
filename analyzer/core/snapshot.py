"""Expected-input snapshots (F3): the inputs a production intended to
process, frozen at production time, so that completeness can later be
checked without re-querying dataset definitions or Rucio.

Written by ``runTasks`` as ``<output>/expected_inputs.json`` (a new name if
one exists; never overwritten; made read-only) from the F1 intended work
(each task's file set before preparation) and the event counts learned
during preparation (``null`` where a file could not be opened: unknown,
never zero).  Each sample records its dataset definition (``n_events``,
``sample_type``) and a ``scope``:

* ``full_dataset``: whole files of an unlimited run -> usable as expectation;
* ``event_limited`` (``--max-sample-events``) or ``missing_work`` (a patch
  run): informative only.

Only a snapshot whose every sample is ``full_dataset`` is ``authoritative``;
``expectedFromSnapshots`` refuses any other, so a test run or a patch can
never stand in for the original production.  A snapshot lists what was
intended, never what was processed: observed coverage always comes from the
result files being checked.

``authoritative`` is per listed sample: a ``--filter-sample`` /
``--filter-dataset`` run is authoritative for the samples it lists, not for
the analysis.  ``osca run`` records the filters and, per produced dataset,
its sample list at production time (``provenance.dataset_samples``); a
dataset-level ``require`` pattern (e.g. a datacard background) then needs
every one of those samples in the snapshots used, so a filtered snapshot can
never stand in for a whole dataset.
"""

from __future__ import annotations

import datetime
import fnmatch
import hashlib
import json
import os
import subprocess
from pathlib import Path

SNAPSHOT_VERSION = 1
SNAPSHOT_KIND = "expected_inputs"
SNAPSHOT_NAME = "expected_inputs.json"


def _gitInfo(path):
    try:
        cwd = Path(path).resolve().parent
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd,
                               capture_output=True, text=True, timeout=10)
        if rev.returncode == 0:
            return dict(revision=rev.stdout.strip(), dirty=bool(dirty.stdout.strip()))
    except Exception:  # noqa: BLE001 - provenance is best effort
        pass
    return None


def productionProvenance(config_path=None, executor_name=None, extra=None):
    prov = dict(created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                host=os.uname().nodename, executor=executor_name)
    if config_path is not None:
        p = Path(config_path)
        prov["config"] = str(p.resolve())
        try:
            prov["config_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            prov["config_sha256"] = None
        prov["git"] = _gitInfo(p)
    prov.update(extra or {})
    return prov


def buildSnapshot(report, provenance=None) -> dict:
    from analyzer.core.completeness import logicalFileId

    samples = {}
    for rec in report.tasks.values():
        whole = all(v is None for v in rec.intended.values())
        scope = "event_limited" if report.max_sample_events is not None else (
            "full_dataset" if whole else "missing_work")
        files = []
        for path in sorted(rec.intended):
            info = rec.file_set.files.get(path)
            files.append(dict(logical=logicalFileId(path), physical=path,
                              nevents=info.nevents if info is not None else None,
                              ranges=None if rec.intended[path] is None else [list(r) for r in rec.intended[path]]))
        samples[f"{rec.dataset_name}/{rec.sample_name}"] = dict(
            dataset_name=rec.dataset_name, sample_name=rec.sample_name,
            sample_type=rec.sample_type, n_events=rec.dataset_n_events, scope=scope, files=files)
    authoritative = bool(samples) and all(s["scope"] == "full_dataset" for s in samples.values())
    return dict(snapshot_version=SNAPSHOT_VERSION, kind=SNAPSHOT_KIND, authoritative=authoritative,
                max_sample_events=report.max_sample_events, provenance=provenance or {}, samples=samples)


def writeSnapshot(report, output_dir, provenance=None):
    from analyzer.core.running import getUniqueFilename
    from analyzer.utils.atomic_io import atomicWriteBytes

    path = getUniqueFilename(Path(output_dir) / SNAPSHOT_NAME)
    atomicWriteBytes(path, json.dumps(buildSnapshot(report, provenance), indent=1).encode())
    os.chmod(path, 0o444)  # immutable by convention
    return path


def _validate(path, data):
    from analyzer.core.completeness import CompletenessError

    def bad(msg):
        raise CompletenessError(f"invalid expected-input snapshot {path}: {msg}")

    if data.get("kind") != SNAPSHOT_KIND or data.get("snapshot_version") != SNAPSHOT_VERSION:
        bad(f"kind/version {data.get('kind')!r}/{data.get('snapshot_version')!r}")
    samples = data.get("samples")
    if not isinstance(samples, dict) or not samples:
        bad("no samples")
    scopes = {s.get("scope") for s in samples.values()}
    if not data.get("authoritative") or scopes != {"full_dataset"} or data.get("max_sample_events") is not None:
        bad(f"not an original full-production snapshot (scopes {sorted(map(str, scopes))}, "
            f"max_sample_events={data.get('max_sample_events')}): event-limited or patch runs cannot "
            "define the expected inputs")
    for key, s in samples.items():
        if key != f"{s.get('dataset_name')}/{s.get('sample_name')}":
            bad(f"sample key {key!r} does not match its content")
        if not isinstance(s.get("n_events"), int) or s["n_events"] < 0:
            bad(f"{key}: invalid n_events {s.get('n_events')!r}")
        files = s.get("files")
        if not isinstance(files, list) or not files:
            bad(f"{key}: no input files")
        lids = [f.get("logical") for f in files]
        if len(set(lids)) != len(lids) or not all(isinstance(x, str) and x for x in lids):
            bad(f"{key}: missing or duplicate logical file ids")
        counts = [f.get("nevents") for f in files]
        if not all(c is None or (isinstance(c, int) and c >= 0) for c in counts):
            bad(f"{key}: invalid file event counts")
        if all(c is not None for c in counts) and sum(counts) != s["n_events"]:
            bad(f"{key}: file event counts sum to {sum(counts)}, dataset n_events {s['n_events']}")


def loadSnapshot(path):
    data = json.loads(Path(path).read_text())
    _validate(path, data)
    return data


def expectedFromSnapshots(paths, require=None):
    """``ExpectedCoverage`` from one or more authoritative snapshots (e.g.
    backgrounds and signals produced separately).  A sample in several
    snapshots must have identical definitions."""
    from analyzer.core.completeness import CompletenessError, ExpectedCoverage, ExpectedSample, _matches_require

    out = ExpectedCoverage(configs=[str(p) for p in paths], require=require)
    out.source = "snapshot"
    used = set()
    members = {}  # dataset -> (sample names at production time, snapshot)
    for path in paths:
        data = loadSnapshot(path)
        for ds, names in ((data.get("provenance") or {}).get("dataset_samples") or {}).items():
            prev = members.setdefault(ds, (sorted(names), str(path)))
            if prev[0] != sorted(names):
                raise CompletenessError(f"dataset {ds}: snapshots {prev[1]} and {path} were produced with "
                                        f"different sample lists {prev[0]} and {sorted(names)}")
        for s in data["samples"].values():
            ds, sn = s["dataset_name"], s["sample_name"]
            if not _matches_require(ds, sn, require):
                continue
            if require is not None:
                used.update(p for p in require if _matches_require(ds, sn, [p]))
            exp = ExpectedSample(ds, sn, s.get("sample_type"), s["n_events"],
                                 sorted(f["logical"] for f in s["files"]), None, [str(path)],
                                 file_nevents={f["logical"]: f["nevents"] for f in s["files"]})
            prev = out.samples.get((ds, sn))
            if prev is None:
                out.samples[(ds, sn)] = exp
            elif (prev.files, prev.n_events, prev.file_nevents) != (exp.files, exp.n_events, exp.file_nevents):
                raise CompletenessError(
                    f"{ds}/{sn}: conflicting expected inputs in snapshots {prev.source_configs} and {path}")
            else:
                prev.source_configs.append(str(path))
    if require is not None:
        unused = [p for p in require if p not in used]
        if unused:
            raise CompletenessError(f"required pattern(s) {unused} match no sample of the snapshots {out.configs}")
        # A dataset-level pattern requires the whole dataset: every sample it
        # had at production time must be in the snapshots (a --filter-sample
        # run is authoritative only for the samples it lists).
        for pat in (p for p in require if "/" not in p):
            for ds in sorted({d for d, _ in out.samples if fnmatch.fnmatchcase(d, pat)}):
                if ds not in members:
                    raise CompletenessError(
                        f"required dataset {ds} ({pat!r}): the snapshots do not record its sample list, so "
                        "they cannot show that the whole dataset is expected")
                absent = sorted(set(members[ds][0]) - {sn for d, sn in out.samples if d == ds})
                if absent:
                    raise CompletenessError(
                        f"required dataset {ds} ({pat!r}) is only partially covered by the snapshots "
                        f"{out.configs}: samples {absent} are in no snapshot (filtered production?)")
    return out
