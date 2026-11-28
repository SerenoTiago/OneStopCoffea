"""Result-level completeness evaluation and normalization policy (F2).

Completeness is judged from the provenance of the result files actually being
consumed (exact per-file entry ranges, ``ResultProvenance``), compared with
the expected inputs of each sample taken from the dataset definitions of the
analysis configurations that produced them.  Run summaries are not used: they
describe a past run, not the files at hand.

Input files are identified by their logical name: for paths containing
``/store/`` everything from ``/store/`` on (so XRootD replicas of the same
file are one input), otherwise the normalized path.

Per sample, ``complete`` requires:

* the expected file list is known (from the dataset source), every expected
  file has provenance and no other file does;
* every file's processed ranges cover exactly ``[0, nevents)``, with no
  duplicate or overlapping range (also across replicas and result files);
* the event counts of the files sum to the dataset ``n_events``, which must
  agree between the result metadata and the dataset definition.

Anything else is ``incomplete`` (missing files or ranges, e.g. a failed chunk
or an event-limited run), ``overlapping``, ``inconsistent``, ``missing`` (no
result at all), ``unexpected`` (a result for a sample outside the expected
set) or ``unknown`` (the expected inputs cannot be established).

``CompletenessPolicy`` selects how ``mergeAndScale`` uses this:

* ``legacy`` (default, unchanged shared-framework behaviour): no evaluation;
  incomplete data scaled by ``n_events / processed``; MC normalized with the
  processed-subset denominator;
* ``strict``: every consumed and every expected sample must be complete,
  checked before any normalization; otherwise ``CompletenessError``;
* ``diagnostic`` (never a final physics product): collision data keeps its
  observed counts (never extrapolated); incomplete MC is normalized over its
  processed subset, i.e. extrapolated to the full sample; every incomplete
  sample is warned about and every merged sample and dataset is labelled with
  its completeness.  Incomplete, missing, unknown or unexpected samples are
  allowed, but ``overlapping`` and ``inconsistent`` ones
  (``INTEGRITY_FAILURES``: duplicate or overlapping ranges, including across
  replicas, out-of-range provenance, contradictory metadata) are refused as
  in strict mode.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import os
from typing import Literal

from attrs import asdict, define, field

from analyzer.core.exceptions import ResultIntegrityError
from analyzer.utils import intervals

logger = logging.getLogger("analyzer.core")

STATUSES = ("complete", "incomplete", "overlapping", "inconsistent", "missing", "unexpected", "unknown")
# Corrupted or contradictory provenance: never consumed, not even by the
# diagnostic policy (it would double count events or use invalid ranges).
INTEGRITY_FAILURES = ("overlapping", "inconsistent")


class CompletenessError(ResultIntegrityError):
    """Consumed results do not cover the expected inputs exactly."""


def logicalFileId(path) -> str:
    p = str(path)
    i = p.find("/store/")
    if i >= 0:
        return p[i:]
    return os.path.normpath(p)


# ------------------------------------------------------------ expected
@define
class ExpectedSample:
    dataset_name: str
    sample_name: str
    sample_type: str | None
    n_events: int | None
    files: list[str] | None  # logical ids; None if they could not be listed
    files_error: str | None = None
    source_configs: list[str] = field(factory=list)
    # logical id -> expected entry count (snapshots; None = unknown)
    file_nevents: dict | None = None


@define
class ExpectedCoverage:
    samples: dict[tuple[str, str], ExpectedSample] = field(factory=dict)
    configs: list[str] = field(factory=list)
    require: list[str] | None = None
    source: str = "configuration"  # or "snapshot"


def _matches_require(dataset, sample, require):
    if require is None:
        return True
    return any(
        fnmatch.fnmatchcase(f"{dataset}/{sample}", pat) if "/" in pat else fnmatch.fnmatchcase(dataset, pat)
        for pat in require
    )


def collectExpected(out: ExpectedCoverage, entries) -> ExpectedCoverage:
    """Add ``(ExpectedSample, source)`` entries matching ``out.require`` to
    ``out``.  A sample defined differently by two sources is an error, and
    so is a required pattern that matches no sample."""
    require, used = out.require, set()
    for exp, source in entries:
        ds, sn = exp.dataset_name, exp.sample_name
        if not _matches_require(ds, sn, require):
            continue
        if require is not None:
            used.update(p for p in require if _matches_require(ds, sn, [p]))
        prev = out.samples.get((ds, sn))
        if prev is None:
            out.samples[(ds, sn)] = exp
        elif (prev.files, prev.n_events, prev.file_nevents) != (exp.files, exp.n_events, exp.file_nevents):
            raise CompletenessError(f"{ds}/{sn}: conflicting expected inputs in {prev.source_configs} and {source}")
        else:
            prev.source_configs.append(str(source))
    unused = [p for p in require or () if p not in used]
    if unused:
        raise CompletenessError(f"required pattern(s) {unused} match no sample of {out.configs}")
    return out


def expectedFromAnalyses(config_paths, require=None) -> ExpectedCoverage:
    """Expected samples and input files of the analysis configurations
    (their event collections), optionally restricted to ``require``
    patterns: ``"dataset"`` or ``"dataset/sample"`` (fnmatch globs).  A
    pattern that matches no sample is an error."""
    from analyzer.core.analysis import loadAnalysis
    from analyzer.core.running import getRepos, getMatchedCollections

    def entries():
        for cfg in config_paths:
            analysis = loadAnalysis(str(cfg))
            dataset_repo, _ = getRepos(analysis.extra_dataset_paths, analysis.extra_era_paths)
            for dataset_name in getMatchedCollections(dataset_repo, analysis.event_collections):
                dataset = dataset_repo[dataset_name]
                for sample in dataset:
                    if not _matches_require(dataset_name, sample.name, require):
                        continue  # not queried
                    try:
                        fs = sample.source.getFileSet(location_priorities=analysis.location_priorities)
                        files, err = sorted({logicalFileId(f) for f in fs.files}), None
                    except Exception as e:  # noqa: BLE001 - recorded as unknown coverage
                        files, err = None, f"{type(e).__name__}: {e}"
                    st = getattr(dataset, "sample_type", None)
                    yield ExpectedSample(dataset_name, sample.name, getattr(st, "value", st), sample.n_events,
                                         files, err, [str(cfg)]), cfg

    return collectExpected(ExpectedCoverage(configs=[str(c) for c in config_paths], require=require), entries())


# ------------------------------------------------------------ observed
@define
class _Contribution:
    label: str  # result file, or "merged"
    n_events: int | None
    sample_type: str | None
    files: dict[str, tuple[int | None, list[tuple[int, int]], str]]  # logical -> (nevents, ranges, physical)


def observeResults(results, label="merged"):
    """Sample key -> list of contributions from a (merged) ResultGroup."""
    from analyzer.utils.structure_tools import globWithMeta

    out = {}
    for prov, meta in globWithMeta(results, ["*", "*", "_provenance"]):
        files = {}
        for path, info in prov.file_set.files.items():
            lid = logicalFileId(path)
            nev, ranges, phys = files.get(lid, (info.nevents, [], path))
            if nev != info.nevents:
                nev = None if nev is None else -1  # replicas with different counts
            files[lid] = (nev, ranges + sorted(info.chunks or ()), phys)
        out.setdefault((meta["dataset_name"], meta["sample_name"]), []).append(
            _Contribution(label, meta.get("n_events"), meta.get("sample_type"), files))
    return out


def observePaths(paths):
    """Like ``observeResults`` but per result file (peek headers only), so
    duplicated or overlapping files are attributed rather than rejected.
    Paths are expanded like ``loadResults`` (globs; a path given twice is
    read once); distinct copies of a result are still detected."""
    from analyzer.core.results import ResultGroup
    from analyzer.utils.file_tools import iterPaths

    out = {}
    for p in dict.fromkeys(map(str, iterPaths([str(x) for x in paths]))):
        with open(p, "rb") as f:
            peek = ResultGroup.peekBytes(f.read())
        for key, cs in observeResults(peek, label=str(p)).items():
            out.setdefault(key, []).extend(cs)
    return out


# ------------------------------------------------------------ evaluate
@define
class SampleCompleteness:
    dataset_name: str
    sample_name: str
    status: str
    sample_type: str | None = None
    issues: list[str] = field(factory=list)
    expected_events: int | None = None
    processed_events: int = 0
    n_expected_files: int | None = None
    n_files_with_provenance: int = 0
    missing_files: list[str] = field(factory=list)
    unexpected_files: list[str] = field(factory=list)
    incomplete_files: dict[str, list[tuple[int, int]]] = field(factory=dict)
    out_of_range: dict[str, list[tuple[int, int]]] = field(factory=dict)
    overlaps: list[tuple[str, tuple[int, int], tuple[int, int]]] = field(factory=list)
    result_files: list[str] = field(factory=list)

    @property
    def complete(self):
        return self.status == "complete"


@define
class CompletenessReport:
    samples: dict[tuple[str, str], SampleCompleteness]
    expected_known: bool
    configs: list[str] = field(factory=list)
    require: list[str] | None = None
    expected_source: str | None = None

    @property
    def complete(self):
        return bool(self.samples) and all(s.complete for s in self.samples.values())

    @property
    def status(self):
        return "complete" if self.complete else "incomplete"

    def get(self, dataset_name, sample_name):
        return self.samples.get((dataset_name, sample_name))

    def problems(self):
        return [s for s in self.samples.values() if not s.complete]

    def describe(self, limit=20):
        bad = self.problems()
        lines = [f"{len(bad)} of {len(self.samples)} sample(s) not complete"
                 + ("" if self.expected_known else " (expected inputs not provided)")]
        for s in bad[:limit]:
            lines.append(
                f"  {s.dataset_name}/{s.sample_name}: {s.status}; processed {s.processed_events}"
                f" / expected {s.expected_events} events; " + "; ".join(s.issues[:6]))
        if len(bad) > limit:
            lines.append(f"  ... and {len(bad) - limit} more")
        return "\n".join(lines)

    def integrityProblems(self):
        return [s for s in self.samples.values() if s.status in INTEGRITY_FAILURES]

    def raiseIfInvalid(self, context="results"):
        """Raise for duplicate / overlapping ranges (also across replicas),
        out-of-range provenance or contradictory metadata; incomplete or
        unverified coverage is allowed (diagnostic policy)."""
        bad = self.integrityProblems()
        if bad:
            lines = [f"  {s.dataset_name}/{s.sample_name}: {s.status}; " + "; ".join(s.issues[:6]) for s in bad[:20]]
            raise CompletenessError(
                f"Integrity check failed for {context}: {len(bad)} sample(s) with corrupted or "
                "contradictory provenance (refused even in diagnostic mode):\n" + "\n".join(lines))

    def raiseIfIncomplete(self, context="results"):
        if not self.complete:
            raise CompletenessError(f"Strict completeness check failed for {context}:\n{self.describe()}")

    def toDict(self):
        return dict(
            status=self.status, complete=self.complete, expected_known=self.expected_known,
            expected_source=self.expected_source, configs=self.configs, require=self.require,
            n_samples=len(self.samples), n_incomplete=len(self.problems()),
            samples={f"{k[0]}/{k[1]}": asdict(v) for k, v in sorted(self.samples.items())},
        )

    def writeJson(self, path):
        from analyzer.utils.atomic_io import atomicWriteBytes

        atomicWriteBytes(path, json.dumps(self.toDict(), indent=1, default=list).encode())


def evaluateCompleteness(observed, expected: ExpectedCoverage | None = None, exclude=None) -> CompletenessReport:
    """Compare observed provenance (``observeResults``/``observePaths``) with
    the expected coverage.  ``exclude``: sample keys to ignore entirely
    (e.g. samples dropped on purpose by ``mergeAndScale``)."""
    exclude = set(exclude or ())
    keys = set(observed) | (set(expected.samples) if expected else set())
    out = {}
    for key in sorted(keys - exclude):
        exp = expected.samples.get(key) if expected else None
        contribs = observed.get(key, [])
        rec = SampleCompleteness(key[0], key[1], "complete", result_files=sorted({c.label for c in contribs}))
        if exp is not None:
            rec.sample_type, rec.expected_events = exp.sample_type, exp.n_events
        if not contribs:
            rec.status = "missing"
            rec.issues.append("no result for this expected sample")
            out[key] = rec
            continue
        if expected is not None and exp is None:
            rec.status = "unexpected"
            rec.issues.append("sample not in the expected set")
        flags = set()
        # metadata consistency
        meta_n = {c.n_events for c in contribs}
        types = {c.sample_type for c in contribs}
        rec.sample_type = rec.sample_type or next(iter(types))
        if len(meta_n) > 1:
            flags.add("inconsistent")
            rec.issues.append(f"result files disagree on n_events {sorted(meta_n, key=str)}")
        n_meta = next(iter(meta_n))
        if rec.expected_events is None:
            rec.expected_events = n_meta
        elif n_meta is not None and n_meta != rec.expected_events:
            flags.add("inconsistent")
            rec.issues.append(f"result n_events {n_meta} != dataset definition {rec.expected_events}")
        # per logical file
        files: dict[str, dict] = {}
        for c in contribs:
            for lid, (nev, ranges, phys) in c.files.items():
                f = files.setdefault(lid, {"nevents": set(), "ranges": [], "physical": set()})
                f["nevents"].add(nev)
                f["ranges"] += [(tuple(r), c.label) for r in ranges]
                f["physical"].add(phys)
        rec.n_files_with_provenance = len(files)
        total_nevents = 0
        known_counts = True
        for lid, f in sorted(files.items()):
            ranges = [r for r, _ in f["ranges"]]
            pairs = intervals.overlappingPairs(ranges)
            if pairs:
                flags.add("overlapping")
                rec.overlaps += [(lid, a, b) for a, b in pairs[:10]]
            nev = f["nevents"]
            if len(nev) != 1 or None in nev or -1 in nev:
                flags.add("inconsistent")
                known_counts = False
                rec.issues.append(f"{lid}: event count unknown or inconsistent {sorted(nev, key=str)}")
                continue
            n = next(iter(nev))
            want = (exp.file_nevents or {}).get(lid) if exp is not None else None
            if want is not None and want != n:
                flags.add("inconsistent")
                rec.issues.append(f"{lid}: provenance has {n} entries, the snapshot {want}")
            total_nevents += n
            inside, outside, missing = intervals.coverage(ranges, [(0, n)])
            if outside:
                flags.add("inconsistent")
                rec.out_of_range[lid] = outside
            rec.processed_events += intervals.length(inside)
            if missing:
                rec.incomplete_files[lid] = missing
        if exp is not None and exp.files is not None:
            rec.n_expected_files = len(exp.files)
            rec.missing_files = sorted(set(exp.files) - set(files))
            rec.unexpected_files = sorted(set(files) - set(exp.files))
            if rec.unexpected_files:
                flags.add("inconsistent")
                rec.issues.append(f"{len(rec.unexpected_files)} result file(s) not among the expected inputs")
            if not rec.missing_files and known_counts and rec.expected_events is not None \
                    and total_nevents != rec.expected_events:
                flags.add("inconsistent")
                rec.issues.append(f"file event counts sum to {total_nevents}, dataset n_events {rec.expected_events}")
        else:
            flags.add("unknown")
            rec.issues.append("expected input files unknown" + (f" ({exp.files_error})" if exp and exp.files_error else
                                                               "" if expected is None else ""))
        if rec.missing_files:
            rec.issues.append(f"{len(rec.missing_files)} expected file(s) without provenance")
        if rec.incomplete_files:
            rec.issues.append(
                f"{len(rec.incomplete_files)} file(s) partially processed, "
                f"{sum(intervals.length(v) for v in rec.incomplete_files.values())} entries missing")
        if rec.out_of_range:
            rec.issues.insert(0, f"entry ranges beyond the file event count in {len(rec.out_of_range)} file(s)")
        if rec.overlaps:
            rec.issues.insert(0, f"{len(rec.overlaps)} overlapping/duplicate entry range(s)")
        # integrity failures take precedence, also over "unexpected"
        for st in ("overlapping", "inconsistent"):
            if st in flags:
                rec.status = st
                break
        else:
            if rec.status != "unexpected":
                if rec.missing_files or rec.incomplete_files:
                    rec.status = "incomplete"
                elif "unknown" in flags:
                    rec.status = "unknown"
        out[key] = rec
    return CompletenessReport(out, expected is not None,
                              expected.configs if expected else [], expected.require if expected else None,
                              expected.source if expected else None)


# ------------------------------------------------------------ policy
@define
class CompletenessPolicy:
    """How ``mergeAndScale`` treats completeness (see module docstring).

    ``analysis_configs`` (current dataset definitions) or
    ``expected_snapshots`` (frozen at production), and ``require``, define the
    expected coverage."""

    mode: Literal["legacy", "strict", "diagnostic"] = "legacy"
    analysis_configs: list[str] = field(factory=list)
    require: list[str] | None = None
    # Expected inputs frozen at production time (analyzer.core.snapshot);
    # mutually exclusive with analysis_configs: the source is always explicit.
    expected_snapshots: list[str] = field(factory=list)

    def __attrs_post_init__(self):
        if self.mode not in ("legacy", "strict", "diagnostic"):
            raise ValueError(f"unknown completeness mode {self.mode!r}")
        if self.analysis_configs and self.expected_snapshots:
            raise ValueError("give either analysis_configs (live dataset definitions) or "
                             "expected_snapshots (frozen production inputs), not both")

    def expected(self) -> ExpectedCoverage | None:
        if self.expected_snapshots:
            from analyzer.core.snapshot import expectedFromSnapshots

            return expectedFromSnapshots(self.expected_snapshots, self.require)
        if not self.analysis_configs:
            return None
        return expectedFromAnalyses(self.analysis_configs, self.require)

    def evaluatePaths(self, paths, exclude=None) -> CompletenessReport:
        return evaluateCompleteness(observePaths(paths), self.expected(), exclude)

    def evaluateResults(self, results, exclude=None) -> CompletenessReport:
        return evaluateCompleteness(observeResults(results), self.expected(), exclude)

    def check(self, evaluation: CompletenessReport, consumed=(), context="results"):
        """Refuse inputs before anything is normalized or written: any
        consumed sample the evaluation does not cover (a precomputed
        evaluation cannot authorize other inputs) and integrity failures; in
        strict mode also any sample that is not complete."""
        if self.mode == "legacy":
            return
        uncovered = [f"{d}/{s}" for d, s in consumed if evaluation.get(d, s) is None]
        if uncovered:
            raise CompletenessError(f"{context}: consumed sample(s) {uncovered[:20]} not covered by the "
                                    "completeness evaluation")
        evaluation.raiseIfInvalid(context)
        if self.mode == "strict":
            evaluation.raiseIfIncomplete(context)
