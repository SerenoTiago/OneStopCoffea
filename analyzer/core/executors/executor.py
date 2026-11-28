from __future__ import annotations

import abc
import functools as ft
from attrs import define
from typing import Any
from analyzer.core.event_collection import FileSet
from cattrs.strategies import include_subclasses, configure_tagged_union


@define
class ExecutionTask:
    file_set: FileSet
    metadata: dict
    pipelines: list[str]
    output_name: str


@define
class CompletedTask:
    result: Any
    metadata: dict
    output_name: str


@define
class Executor(abc.ABC):

    @abc.abstractmethod
    def run(self, analyzer, tasks: list[ExecutionTask], max_sample_events=None, report=None,
            retries=0):
        """Yield ``CompletedTask``s.  Every failed unit of work (file
        preparation, chunk, task) must be recorded in ``report``
        (``analyzer.core.run_report.RunReport``) instead of being dropped
        silently.  ``retries``: transient failures are retried per chunk /
        file (``analyzer.core.retry.callWithRetry``), nowhere else."""

    def runSmoke(self, analyzer, tasks, n_events, report, retries=0):
        """Process about ``n_events`` of each task through the ordinary
        runtime path, where the bulk work runs (after ``setup``), for
        ``running.runSmokeChunks``; the caller discards the results.
        Default: ``run`` limited to ``n_events``."""
        return self.run(analyzer, tasks, max_sample_events=n_events, report=report,
                        **({"retries": retries} if retries else {}))

    def setup(self, needed_resources): ...

    def teardown(self): ...


def configureConverter(conv):
    union_strategy = ft.partial(configure_tagged_union, tag_name="executor_name")
    include_subclasses(Executor, conv, union_strategy=union_strategy)
