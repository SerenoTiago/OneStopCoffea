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
            retry=None):
        """Yield ``CompletedTask``s.  Every failed unit of work (file
        preparation, chunk, task) must be recorded in ``report``
        (``analyzer.core.run_report.RunReport``) instead of being dropped
        silently.  ``retry`` (``analyzer.core.retry.RetryPolicy``): transient
        failures are retried per chunk / file, nowhere else."""

    def runOnWorkers(self, func, items, timeout=None):
        """Run ``func(item)`` where the analysis work runs (validation /
        canaries).  Returns ``[(ok, value_or_exception), ...]``.  Default:
        in this process (the immediate executor's workers)."""
        out = []
        for item in items:
            try:
                out.append((True, func(item)))
            except Exception as e:  # noqa: BLE001 - reported by the caller
                out.append((False, e))
        return out

    def setup(self, needed_resources): ...

    def teardown(self): ...


def configureConverter(conv):
    union_strategy = ft.partial(configure_tagged_union, tag_name="executor_name")
    include_subclasses(Executor, conv, union_strategy=union_strategy)
