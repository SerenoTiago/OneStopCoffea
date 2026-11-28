"""Synthetic modules for the processing-reliability tests (F1)."""

from attrs import define, field

from analyzer.core.analysis_modules import AnalyzerModule
from analyzer.core.columns import Column
from analyzer.core.results import ScaledEventCount


@define
class FailOnChunkStart(AnalyzerModule):
    """Raise a deterministic error for chunks starting at ``fail_starts``."""

    fail_starts: list[int] = field(factory=list)

    def run(self, columns, params):
        start = columns.metadata["chunk"]["event_start"]
        if start in self.fail_starts:
            raise RuntimeError(f"synthetic module failure at entry {start}")
        return columns, []

    def inputs(self, metadata):
        return [Column("event")]

    def outputs(self, metadata):
        return []


@define
class CountEvents(AnalyzerModule):
    """Results: all processed events, and events passing a selection that
    rejects everything (a chunk with zero selected events)."""

    def run(self, columns, params):
        n = len(columns[Column("event")])
        return columns, [ScaledEventCount("n_processed", float(n)), ScaledEventCount("n_selected", 0.0)]

    def inputs(self, metadata):
        return [Column("event")]

    def outputs(self, metadata):
        return []


@define
class NeedsColumn(AnalyzerModule):
    """Declares and reads ``column`` (smoke-chunk schema tests)."""

    column: str = "event"

    def run(self, columns, params):
        columns[Column(self.column)]
        return columns, []

    def inputs(self, metadata):
        return [Column(self.column)]

    def outputs(self, metadata):
        return []


FLAKY_CALLS: dict = {}


@define
class FlakyIO(AnalyzerModule):
    """Raise ``kind`` for the first ``times`` attempts of each chunk (counted
    per chunk start across attempts, in ``FLAKY_CALLS``)."""

    kind: str = "transient"
    times: int = 1
    tag: str = "default"

    def run(self, columns, params):
        start = columns.metadata["chunk"]["event_start"]
        key = (self.tag, start)
        FLAKY_CALLS[key] = FLAKY_CALLS.get(key, 0) + 1
        if FLAKY_CALLS[key] <= self.times:
            if self.kind == "transient":
                raise OSError("XRootD error: [ERROR] Operation expired in file x.root")
            if self.kind == "unknown":
                raise OSError("File did not open properly: [FATAL] Invalid address")
            raise RuntimeError(f"deterministic failure at {start}")
        return columns, []

    def inputs(self, metadata):
        return [Column("event")]

    def outputs(self, metadata):
        return []


@define
class RecordResults(AnalyzerModule):
    """Emit a histogram, a cutflow and an event count (all events), so that a
    later module failing in the same attempt leaves partially built results
    (retry-isolation tests)."""

    def run(self, columns, params):
        import hist

        from analyzer.core.results import Histogram, SelectionFlow

        n = len(columns[Column("event")])
        h = hist.Hist(hist.axis.Regular(1, 0.0, 1.0, name="x"), storage=hist.storage.Weight())
        h.fill(x=[0.5] * n)
        return columns, [Histogram("h_partial", axes=None, histogram=h),
                         SelectionFlow("cutflow_partial", cuts=["all"], cutflow={"all": n}),
                         ScaledEventCount("n_partial", float(n))]

    def inputs(self, metadata):
        return [Column("event")]

    def outputs(self, metadata):
        return []
