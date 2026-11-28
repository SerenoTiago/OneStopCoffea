"""Processing-failure records, run summary and exit status.

Executors report every failed unit of work (file preparation, chunk, task,
result write) to a ``RunReport``; the driver records the provenance of every
result it has *successfully written*.  At the end the intended work of each
task (its file set as handed to the executor, before preparation) is compared
with the written provenance and the failures, using the existing exact
per-file entry-range bookkeeping.

``strict`` processing (``osca run/patch --strict``) turns any recorded
failure or incomplete intended coverage into a non-zero exit status;
permissive mode (the default, legacy behaviour) only reports.  A failed
result write always gives a non-zero exit status (previously it aborted the
run with a traceback).
"""

from __future__ import annotations

import json
import logging
import re
import traceback as tb_module
from pathlib import Path
from typing import Any

from attrs import asdict, define, field

logger = logging.getLogger("analyzer")

EXIT_OK = 0
EXIT_INCOMPLETE = 3  # strict mode: failures or incomplete intended coverage
EXIT_WRITE_FAILURE = 4  # a result could not be written (both modes)

SUMMARY_VERSION = 1
MAX_TRACEBACK_CHARS = 4000

STAGES = ("preparation", "chunk", "task", "write", "executor", "preflight", "canary")


@define
class ProcessingFailure:
    """One failed unit of work (picklable: no exception objects)."""

    stage: str
    exception_type: str
    message: str
    dataset_name: str | None = None
    sample_name: str | None = None
    output_name: str | None = None
    file_path: str | None = None
    event_start: int | None = None
    event_stop: int | None = None
    traceback: str | None = None
    classification: str | None = None  # transient / deterministic / unknown (analyzer.core.retry)
    attempts: int = 1

    @classmethod
    def fromException(cls, stage, exc, *, metadata=None, output_name=None, chunk=None,
                      file_path=None, event_start=None, event_stop=None, traceback=None,
                      classification=None, attempts=1):
        if stage not in STAGES:
            raise ValueError(f"unknown failure stage {stage!r}")
        metadata = metadata or {}
        if chunk is not None:
            file_path = chunk.file_path
            event_start, event_stop = chunk.event_start, chunk.event_stop
        if traceback is None and exc.__traceback__ is not None:
            traceback = "".join(tb_module.format_exception(exc))
        if traceback is not None and len(traceback) > MAX_TRACEBACK_CHARS:
            traceback = "...\n" + traceback[-MAX_TRACEBACK_CHARS:]
        return cls(
            stage=stage,
            exception_type=type(exc).__name__,
            message=str(exc)[:1000],
            dataset_name=metadata.get("dataset_name"),
            sample_name=metadata.get("sample_name"),
            output_name=output_name,
            file_path=file_path,
            event_start=event_start,
            event_stop=event_stop,
            traceback=traceback,
            classification=classification or _classify(exc),
            attempts=attempts,
        )

    def describe(self):
        where = f"{self.dataset_name}/{self.sample_name}" if self.sample_name else (self.output_name or "?")
        rng = ""
        if self.file_path is not None:
            rng = f" file {self.file_path}"
            if self.event_start is not None:
                rng += f" entries [{self.event_start}, {self.event_stop})"
        tries = f" after {self.attempts} attempts" if self.attempts > 1 else ""
        return (f"{self.stage} failure in {where}{rng}{tries} [{self.classification}]: "
                f"{self.exception_type}: {self.message}")


def _classify(exc):
    from analyzer.core.retry import classifyException

    try:
        return classifyException(exc)
    except Exception:  # noqa: BLE001
        return "unknown"


@define
class RetryRecord:
    """A unit of work (chunk or file preparation) that needed retries."""

    stage: str
    output_name: str | None
    file_path: str | None
    event_start: int | None
    event_stop: int | None
    attempts: int
    recovered: bool
    errors: list[str] = field(factory=list)


def failureSignature(failure):
    """Exception type and message with numbers and paths normalized."""
    msg = re.sub(r"\S*[/\\]\S*", "<path>", failure.message)
    msg = re.sub(r"\d+", "<n>", msg)
    return (failure.stage, failure.exception_type, msg[:200])


# ------------------------------------------------------------ intervals
def _merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def _subtract(intervals, remove):
    remove = _merge(remove)
    out = []
    for a, b in _merge(intervals):
        cur = a
        for c, d in remove:
            if d <= cur or c >= b:
                continue
            if c > cur:
                out.append((cur, c))
            cur = max(cur, d)
        if cur < b:
            out.append((cur, b))
    return out


def _length(intervals):
    return sum(b - a for a, b in _merge(intervals))


def _overlapping_pairs(intervals):
    """Pairs of ranges that overlap (half-open [start, stop)); an identical
    range listed twice (a duplicate) is an overlapping pair."""
    s = sorted(intervals)
    pairs = []
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if s[j][0] >= s[i][1]:
                break
            pairs.append((s[i], s[j]))
    return pairs


# --------------------------------------------------------------- report
@define
class _TaskRecord:
    output_name: str
    dataset_name: str
    sample_name: str
    dataset_n_events: int | None
    sample_type: str | None
    # intended work: file -> list of ranges, or None for "the whole file"
    intended: dict[str, list[tuple[int, int]] | None]
    file_set: Any  # the executor's (mutated) file set, for prepared nevents
    processed: dict[str, list[tuple[int, int]]] = field(factory=dict)
    written: list[str] = field(factory=list)


class RunReport:
    def __init__(self, strict: bool = False, max_sample_events: int | None = None,
                 fail_fast: int | None = None):
        self.strict = strict
        self.max_sample_events = max_sample_events
        self.tasks: dict[str, _TaskRecord] = {}
        self.failures: list[ProcessingFailure] = []
        self._tb_signatures: set = set()
        self.retries: list[RetryRecord] = []
        # fail-fast: abort after this many *deterministic* failures with one signature
        self.fail_fast = fail_fast
        self._deterministic_counts: dict = {}
        self.abort_reason: str | None = None
        self.preflight: dict | None = None

    # -- registration -------------------------------------------------
    def registerTasks(self, tasks):
        for task in tasks:
            meta = task.metadata
            intended = {
                path: (None if info.chunks is None else sorted(info.chunks))
                for path, info in task.file_set.files.items()
            }
            rec = self.tasks.get(task.output_name)
            if rec is None:
                st = meta.get("sample_type")
                self.tasks[task.output_name] = _TaskRecord(
                    task.output_name, meta["dataset_name"], meta["sample_name"],
                    meta.get("n_events"), getattr(st, "value", st), intended, task.file_set,
                )
            else:  # same sample split over several tasks
                rec.intended.update(intended)

    # -- events ---------------------------------------------------------
    def recordRetries(self, stage, retried, recovered, *, output_name=None, file_path=None,
                      event_start=None, event_stop=None, attempts=None):
        """Retried attempts of one unit (``analyzer.core.retry.AttemptRecord``s);
        ``recovered``: the final attempt succeeded."""
        if not retried:
            return
        self.retries.append(RetryRecord(
            stage, output_name, file_path, event_start, event_stop,
            attempts if attempts is not None else len(retried) + 1, recovered,
            [f"{r.exception_type}: {r.message[:200]}" for r in retried]))

    @property
    def abortRequested(self):
        return self.abort_reason is not None

    def recordFailure(self, failure: ProcessingFailure):
        self.failures.append(failure)
        if self.fail_fast and failure.classification == "deterministic":
            sig = failureSignature(failure)
            n = self._deterministic_counts.get(sig, 0) + 1
            self._deterministic_counts[sig] = n
            if n >= self.fail_fast and self.abort_reason is None:
                self.abort_reason = (
                    f"fail-fast: {n} deterministic {failure.stage} failures with the same "
                    f"signature ({failure.exception_type}: {failure.message[:150]})")
                logger.error(f"{self.abort_reason}; remaining work is not started")
        signature = (failure.stage, failure.exception_type, failure.message[:200])
        if failure.traceback and signature not in self._tb_signatures:
            self._tb_signatures.add(signature)
            logger.error(f"{failure.describe()}\n{failure.traceback}")
        else:
            logger.error(failure.describe())

    def recordWritten(self, output_name, result_bytes, path):
        """Count the provenance of a result as processed (only once written)."""
        rec = self.tasks.get(output_name)
        if rec is None:
            raise RuntimeError(f"result for unregistered task {output_name}")
        rec.written.append(str(path))
        for path_, ranges in provenanceRanges(result_bytes).items():
            rec.processed.setdefault(path_, []).extend(ranges)

    def recordWriteFailure(self, output_name, result_bytes, exc):
        rec = self.tasks.get(output_name)
        meta = {"dataset_name": rec.dataset_name, "sample_name": rec.sample_name} if rec else {}
        try:
            lost = provenanceRanges(result_bytes)
        except Exception:  # noqa: BLE001 - the bytes may be what failed
            lost = {}
        if not lost:
            self.recordFailure(ProcessingFailure.fromException("write", exc, metadata=meta, output_name=output_name))
        for f, ranges in lost.items():
            for a, b in _merge(ranges):
                self.recordFailure(ProcessingFailure.fromException(
                    "write", exc, metadata=meta, output_name=output_name, file_path=f,
                    event_start=a, event_stop=b))

    # -- summary --------------------------------------------------------
    def _compute(self) -> dict:
        samples = {}
        totals = dict(expected_events=0, processed_events=0, failed_events=0, missing_events=0)
        any_unknown = False
        for name, rec in self.tasks.items():
            files = {}
            s_expected = s_processed = s_failed = s_missing = 0
            unknown = []
            unexpected = []
            overlaps = []
            fails = [f for f in self.failures if f.output_name == name or (
                f.output_name is None and f.dataset_name == rec.dataset_name and f.sample_name == rec.sample_name)]
            for path in sorted(set(rec.intended) | set(rec.processed)):
                info = rec.file_set.files.get(path)
                nevents = info.nevents if info is not None else None
                processed = rec.processed.get(path, [])
                overlaps += [(path, a, b) for a, b in _overlapping_pairs(processed)]
                failed_ranges = [(f.event_start, f.event_stop) for f in fails
                                 if f.file_path == path and f.event_start is not None]
                file_failed = any(f.file_path == path and f.event_start is None for f in fails)
                if path not in rec.intended:
                    unexpected += [(path, a, b) for a, b in _merge(processed)]
                    files[path] = dict(status="unexpected", processed=_merge(processed))
                    continue
                intended = rec.intended[path]
                if intended is None:
                    intended = None if nevents is None else [(0, nevents)]
                if intended is None:  # event count unknown (preparation failed / not attempted)
                    unknown.append(path)
                    files[path] = dict(status="failed" if file_failed else "unknown", nevents=None,
                                       processed=_merge(processed))
                    continue
                outside = _subtract(processed, intended)
                unexpected += [(path, a, b) for a, b in outside]
                done = _subtract(_merge(processed), outside)
                missing = _subtract(intended, done)
                failed = [r for r in _merge(failed_ranges) if r[0] is not None]
                missing_unattempted = _subtract(missing, failed)
                e, p, fl = _length(intended), _length(done), _length(_subtract(failed, done))
                s_expected += e
                s_processed += p
                s_failed += fl
                s_missing += _length(missing_unattempted)
                status = "complete" if not missing else ("failed" if failed or file_failed else "incomplete")
                files[path] = dict(status=status, nevents=nevents, intended=intended, processed=done,
                                   failed=failed, missing=missing_unattempted)
            limited = self.max_sample_events is not None
            n_fail = len(fails)
            if limited:
                # --max-sample-events: partial coverage is intended (executors
                # stop after the first chunk(s)); only failures and range
                # integrity count, plus some work done if any was expected.
                complete = n_fail == 0 and not overlaps and not unexpected and (
                    s_processed > 0 or s_expected == 0)
            else:
                complete = (n_fail == 0 and not unknown and not overlaps and not unexpected
                            and s_processed == s_expected)
            status = "complete" if complete else ("failed" if n_fail else "incomplete")
            if unknown:
                any_unknown = True
            full_files = all(v is None for v in rec.intended.values())
            matches = ((s_expected == rec.dataset_n_events and not unknown)
                       if (full_files and rec.dataset_n_events is not None and not limited) else None)
            if limited:
                scope = "event_limited"
                full_dataset_complete = False
            elif not full_files:
                scope = "missing_work"  # a patch run: only part of the dataset was requested
                full_dataset_complete = None  # needs the other result directories
            else:
                scope = "full_dataset"
                full_dataset_complete = bool(complete and matches is not False)
            samples[name] = dict(
                dataset_name=rec.dataset_name,
                sample_name=rec.sample_name,
                status=status,
                expected_events=s_expected,
                expected_events_known=not unknown,
                processed_events=s_processed,
                failed_events=s_failed,
                missing_events=s_missing,
                dataset_n_events=rec.dataset_n_events,
                matches_dataset_n_events=matches,
                scope=scope,
                requested_work_complete=complete,
                full_dataset_complete=full_dataset_complete,
                files_unknown_nevents=unknown,
                overlapping_ranges=overlaps,
                unexpected_ranges=unexpected,
                n_failures=n_fail,
                written_results=rec.written,
                files=files,
            )
            totals["expected_events"] += s_expected
            totals["processed_events"] += s_processed
            totals["failed_events"] += s_failed
            totals["missing_events"] += s_missing
        unassigned = [f for f in self.failures if not any(
            f.output_name == n or (f.output_name is None and f.dataset_name == r.dataset_name
                                   and f.sample_name == r.sample_name)
            for n, r in self.tasks.items())]
        write_failures = [f for f in self.failures if f.stage == "write"]
        complete = all(s["status"] == "complete" for s in samples.values()) and not unassigned
        fdc = [s["full_dataset_complete"] for s in samples.values()]
        if unassigned or not samples or any(x is False for x in fdc):
            full_dataset_complete = False
        elif any(x is None for x in fdc):
            full_dataset_complete = None
        else:
            full_dataset_complete = True
        status = "complete" if complete else ("failed" if self.failures else "incomplete")
        return dict(
            summary_version=SUMMARY_VERSION,
            strict=self.strict,
            max_sample_events=self.max_sample_events,
            status=status,
            # ``complete`` / ``status`` refer to the work requested from this
            # run.  Whether it covers the whole dataset is separate:
            complete=complete,
            execution_succeeded=not self.failures,
            requested_work_complete=complete,
            event_limited=self.max_sample_events is not None,
            full_dataset_complete=full_dataset_complete,
            n_samples=len(samples),
            n_failures=len(self.failures),
            n_write_failures=len(write_failures),
            any_unknown_event_counts=any_unknown,
            **totals,
            samples=samples,
            failures=[asdict(f) for f in self.failures],
            retries=dict(
                n_units_retried=len(self.retries),
                n_recovered=sum(r.recovered for r in self.retries),
                n_exhausted=sum(not r.recovered for r in self.retries),
                records=[asdict(r) for r in self.retries],
            ),
            aborted=self.abort_reason,
            preflight=self.preflight,
        )

    def summary(self) -> dict:
        data = self._compute()
        data["exit_code"] = self._exitCode(data)
        return data

    def _exitCode(self, data):
        if data["n_write_failures"]:
            return EXIT_WRITE_FAILURE
        if self.strict and not data["complete"]:
            return EXIT_INCOMPLETE
        return EXIT_OK

    def exitCode(self):
        return self._exitCode(self._compute())

    def writeSummary(self, path):
        from analyzer.utils.atomic_io import atomicWriteBytes

        data = self.summary()
        path = Path(path)
        atomicWriteBytes(path, json.dumps(data, indent=1, default=_json_default).encode())
        s = data
        logger.info(
            f"Run summary written to {path}: status={s['status']}, processed {s['processed_events']}"
            f" / expected {s['expected_events']} events, failed {s['failed_events']},"
            f" missing {s['missing_events']}, {s['n_failures']} failure record(s)"
            + (", some event counts unknown" if s["any_unknown_event_counts"] else "")
        )
        return data


def _json_default(o):
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def provenanceRanges(result_bytes) -> dict[str, list[tuple[int, int]]]:
    """File -> processed ranges of every sample provenance in a serialized
    result (read from the cheap peek header)."""
    from analyzer.core.results import ResultGroup

    peek = ResultGroup.peekBytes(result_bytes)
    out: dict[str, list[tuple[int, int]]] = {}
    for ds in peek.results.values():
        for sample in ds.results.values():
            prov = sample.results.get("_provenance") if hasattr(sample, "results") else None
            if prov is None:
                continue
            for path, info in prov.file_set.files.items():
                out.setdefault(path, []).extend(sorted(info.chunks or ()))
    return out
