from __future__ import annotations

import copy
from .finalizers import basicFinalizer
from .executor import Executor, CompletedTask
import logging
from attrs import define

from analyzer.core.retry import callWithRetry
from analyzer.core.run_report import ProcessingFailure, RunReport

logger = logging.getLogger("analyzer")


@define
class ImmediateExecutor(Executor):
    chunk_size: int = 100000
    deepcopy_analyzer: bool = True

    def run(self, analyzer, tasks, max_sample_events=None, report: RunReport | None = None, retries=0):
        """Process chunks one by one.  Failures are handled per file
        (preparation) and per chunk (analysis and serialization): each is
        recorded in ``report`` and the remaining work of the sample still
        runs.  Failed chunks never yield a result, so they are absent from the
        written provenance and recoverable with ``osca patch``.  Transient
        failures are retried per chunk / file up to ``retries`` times, each
        attempt on a fresh copy of the analyzer."""
        report = report if report is not None else RunReport()
        if self.deepcopy_analyzer:
            orig_analyzer = copy.deepcopy(analyzer)
        else:
            orig_analyzer = analyzer

        for task in tasks:
            logger.info(f"Running task with output {task.output_name}")
            try:
                file_set = task.file_set
                file_set.updateFromCache()
                needed_updates = file_set.getNeededUpdatesFuncs()
                for update in needed_updates:
                    path = update.args[0]
                    try:
                        info = callWithRetry(update, retries, f"preparation of {path}")
                    except Exception as e:  # noqa: BLE001 - recorded, file stays intended work
                        report.recordFailure(ProcessingFailure.fromException(
                            "preparation", e, metadata=task.metadata, output_name=task.output_name,
                            file_path=path))
                        continue
                    file_set.updateFileInfo(info)
                    if (
                        max_sample_events
                        and file_set.total_file_events >= max_sample_events
                    ):
                        break
                chunked = file_set.toChunked(max_sample_events or self.chunk_size)
                for chunk in chunked.iterChunks():

                    def process(chunk=chunk):
                        a = copy.deepcopy(orig_analyzer) if self.deepcopy_analyzer else orig_analyzer
                        result = a.run(chunk, task.metadata, task.pipelines)
                        result.finalize(basicFinalizer)
                        return result.toBytes()

                    try:
                        data = callWithRetry(
                            process, retries,
                            f"chunk [{chunk.event_start}, {chunk.event_stop}) of {chunk.file_path}")
                    except Exception as e:  # noqa: BLE001 - recorded per chunk
                        report.recordFailure(ProcessingFailure.fromException(
                            "chunk", e, metadata=task.metadata, output_name=task.output_name, chunk=chunk))
                        continue
                    yield CompletedTask(data, task.metadata, task.output_name)
                    if max_sample_events:
                        break
            except Exception as e:  # noqa: BLE001 - unexpected task-level failure
                report.recordFailure(ProcessingFailure.fromException(
                    "task", e, metadata=task.metadata, output_name=task.output_name))
                continue
