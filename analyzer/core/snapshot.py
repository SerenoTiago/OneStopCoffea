"""Expected-input snapshots: the inputs a full production intended to
process, frozen at production time, so that completeness can later be
checked without re-querying dataset definitions or Rucio.

Written by ``runTasks`` as ``<output>/expected_inputs.json`` (a new name if
one exists; never overwritten; made read-only) for unlimited, non-patch
runs only: an event-limited or patch run never defines the expected inputs.
Per sample it records the dataset definition (``n_events``, ``sample_type``)
and every intended file (F1's registration, before preparation) with its
event count learned during preparation: ``null`` where a file could not be
opened (unknown, never zero).  A ``null`` count is later taken from the
provenance of the processed file (``FileInfo.nevents``, the ROOT tree's
``num_entries``), never from the processed ranges.  A snapshot lists what
was intended, never what was processed.

A ``--filter-sample`` / ``--filter-dataset`` run is authoritative for the
samples it lists, not for the analysis: the provenance records the filters
and, per produced dataset, its sample list at production time
(``dataset_samples``), so a dataset-level ``require`` pattern (e.g. a
datacard background) needs every one of those samples in the snapshots used.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import subprocess
from pathlib import Path

SNAPSHOT_VERSION = 2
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


def productionProvenance(config_path, extra=None):
    p = Path(config_path)
    try:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        sha = None
    return dict(config=str(p.resolve()), config_sha256=sha, git=_gitInfo(p), **(extra or {}))


def buildSnapshot(report, provenance=None) -> dict | None:
    """The snapshot of a full production, or ``None`` for an event-limited
    or patch run."""
    from analyzer.core.completeness import logicalFileId

    recs = list(report.tasks.values())
    if (not recs or report.max_sample_events is not None
            or any(r is not None for rec in recs for r in rec.intended.values())):
        return None
    samples = {}
    for rec in recs:
        files = [dict(logical=logicalFileId(path), physical=path,
                      nevents=getattr(rec.file_set.files.get(path), "nevents", None))
                 for path in sorted(rec.intended)]
        samples[f"{rec.dataset_name}/{rec.sample_name}"] = dict(
            dataset_name=rec.dataset_name, sample_name=rec.sample_name,
            sample_type=rec.sample_type, n_events=rec.dataset_n_events, files=files)
    return dict(snapshot_version=SNAPSHOT_VERSION, kind=SNAPSHOT_KIND, provenance=provenance or {},
                samples=samples)


def writeSnapshot(report, output_dir, provenance=None):
    from analyzer.core.running import getUniqueFilename
    from analyzer.utils.atomic_io import atomicWriteBytes

    data = buildSnapshot(report, provenance)
    if data is None:
        return None
    path = getUniqueFilename(Path(output_dir) / SNAPSHOT_NAME)
    atomicWriteBytes(path, json.dumps(data, indent=1).encode())
    os.chmod(path, 0o444)  # immutable by convention
    return path


def _validate(path, data):
    from analyzer.core.completeness import CompletenessError

    def bad(msg):
        raise CompletenessError(f"invalid expected-input snapshot {path}: {msg}")

    if data.get("kind") != SNAPSHOT_KIND or data.get("snapshot_version") != SNAPSHOT_VERSION:
        bad(f"kind/version {data.get('kind')!r}/{data.get('snapshot_version')!r} (only full productions "
            f"write version {SNAPSHOT_VERSION} snapshots)")
    samples = data.get("samples")
    if not isinstance(samples, dict) or not samples:
        bad("no samples")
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
    """``ExpectedCoverage`` from one or more snapshots (e.g. backgrounds and
    signals produced separately).  A sample in several snapshots must have
    identical definitions, and a dataset identical sample lists."""
    from analyzer.core.completeness import CompletenessError, ExpectedCoverage, ExpectedSample, collectExpected

    members = {}  # dataset -> (sample names at production time, snapshot)
    entries = []
    for path in paths:
        data = loadSnapshot(path)
        for ds, names in ((data.get("provenance") or {}).get("dataset_samples") or {}).items():
            prev = members.setdefault(ds, (sorted(names), str(path)))
            if prev[0] != sorted(names):
                raise CompletenessError(f"dataset {ds}: snapshots {prev[1]} and {path} were produced with "
                                        f"different sample lists {prev[0]} and {sorted(names)}")
        entries += [(ExpectedSample(s["dataset_name"], s["sample_name"], s.get("sample_type"), s["n_events"],
                                    sorted(f["logical"] for f in s["files"]), None, [str(path)],
                                    file_nevents={f["logical"]: f["nevents"] for f in s["files"]}), path)
                    for s in data["samples"].values()]
    out = collectExpected(ExpectedCoverage(configs=[str(p) for p in paths], require=require, source="snapshot"),
                          entries)
    # A dataset-level pattern requires the whole dataset: every sample it had
    # at production time must be in the snapshots.
    for pat in (p for p in require or () if "/" not in p):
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
