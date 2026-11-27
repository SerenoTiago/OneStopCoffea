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
