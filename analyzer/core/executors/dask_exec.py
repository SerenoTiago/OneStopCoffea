from __future__ import annotations
import copy

import functools as ft
import logging

# import analyzer.core.dask_sizes  # noqa
import math
from pathlib import Path
from typing import Any

import dask
from analyzer.configuration import CONFIG
from analyzer.core.event_collection import FileChunk
from analyzer.core.results import ResultBase
from attrs import define, field
from dask.sizeof import sizeof
from distributed import Client, LocalCluster, as_completed
from rich.progress import (
    Progress,
    TimeElapsedColumn,
    MofNCompleteColumn,
    TextColumn,
    BarColumn,
    TaskProgressColumn,
    ProgressColumn,
    Task,
)
from rich.text import Text
from .condor_tools import createCondorPackage
from .executor import CompletedTask, Executor
from .finalizers import basicFinalizer
from concurrent.futures import ProcessPoolExecutor, TimeoutError
from analyzer.core.retry import RetryPolicy, callWithRetry
from analyzer.core.run_report import ProcessingFailure, RetryRecord, RunReport

logger = logging.getLogger("analyzer")


class RateColumn(ProgressColumn):
    def render(self, task: Task) -> Text:
        speed = task.finished_speed or task.speed
        if speed is None:
            return Text("", style="progress.percentage")
        return Text(f"{speed:.1f} it/s", style="progress.percentage")


def configureDask():
    from analyzer import static
    import importlib.resources
    import yaml

    default_dask_config_path = importlib.resources.files(static) / "dask_config.yaml"

    with open(default_dask_config_path) as f:
        defaults = yaml.safe_load(f)
        dask.config.update(dask.config.config, defaults, priority="new")


def _unpickleAndCall(payload):
    import cloudpickle

    func, args, kwargs = cloudpickle.loads(payload)
    res = func(*args, **kwargs)
    return cloudpickle.dumps(res)


def callTimeoutCloud(process_timeout, function, *args, **kwargs):
    import cloudpickle

    payload = cloudpickle.dumps((function, args, kwargs))
    with ProcessPoolExecutor(max_workers=1) as executor:
        try:
            future = executor.submit(_unpickleAndCall, payload)
            res_payload = future.result(timeout=process_timeout)
            return cloudpickle.loads(res_payload)
        except TimeoutError:
            for _, process in executor._processes.items():
                process.terminate()
            raise


def callTimeout(process_timeout, function, *args, **kwargs):
    with ProcessPoolExecutor(max_workers=1) as executor:
        try:
            future = executor.submit(function, *args, **kwargs)
            return future.result(timeout=process_timeout)
        except TimeoutError:
            for _, process in executor._processes.items():
                process.terminate()
            raise


class AnalyzerRuntimeError(ExceptionGroup):
    def derive(self, excs):
        return AnalyzerRuntimeError(self.message, excs)


@define
class DaskRunException:
    chunk: FileChunk
    exception: Exception


@define
class DaskRunResult:
    maybe_result: CompletedTask | ResultBase | None
    # ProcessingFailure records of the chunks merged into this result
    maybe_exceptions: list[ProcessingFailure] = field(factory=list)
    events_processed: int = 0  # successfully processed events only
    retries: list[RetryRecord] = field(factory=list)  # retried chunks (recovered or not)

    def __iadd__(self, other: DaskRunResult):
        if self.maybe_result is None and other.maybe_result is not None:
            self.maybe_result = other.maybe_result
        elif self.maybe_result is not None and other.maybe_result is not None:
            self.maybe_result += other.maybe_result
        self.maybe_exceptions += other.maybe_exceptions
        self.events_processed += other.events_processed
        self.retries += other.retries
        return self


@sizeof.register(DaskRunResult)
def _(obj):
    ret = sizeof(obj.maybe_result)
    return ret


@sizeof.register(CompletedTask)
def _(obj):
    ret = sizeof(obj.result)
    return ret


@sizeof.register(ResultBase)
def _(obj):
    ret = obj.approxSize()
    return ret


def iaddMany(to_add):
    ret = to_add[0]
    for x in to_add[1:]:
        ret += x
    return ret


def reduceResults(
    client,
    reduction_function,
    futures,
    reduction_factor=5,
    target_final_count=1,
    close_to_target_frac=0.8,
    key_suffix="",
):
    layer = 0
    while len(futures) > target_final_count:
        if (len(futures) / reduction_factor) < (
            target_final_count * close_to_target_frac
        ):
            reduction_factor = math.ceil(len(futures) / target_final_count)
        futures = [
            client.submit(
                reduction_function,
                futures[i : i + reduction_factor],
                key=f"merge-{layer}-{i}" + str(key_suffix),
            )
            for i in range(0, len(futures), reduction_factor)
        ]

        layer += 1
    return futures


def runWithFinalize(analyzer, *args, **kwargs):
    analyzer = copy.deepcopy(analyzer)
    ret = analyzer.run(*args, **kwargs)
    ret.finalize(basicFinalizer)
    return ret


def _retryRecord(stage, task, out, chunk=None, file_path=None):
    if not out.retried:
        return []
    return [RetryRecord(
        stage, task.output_name, chunk.file_path if chunk is not None else file_path,
        chunk.event_start if chunk is not None else None,
        chunk.event_stop if chunk is not None else None,
        out.attempts, out.exception is None,
        [f"{r.exception_type}: {r.message[:200]}" for r in out.retried])]


def getPrepFunc(task, retry=None):
    """File preparation with transient retries, run on a worker.  Returns
    (FileInfo or None, ProcessingFailure or None, retry records)."""

    def prep(update):
        path = update.args[0]
        out = callWithRetry(update, retry, f"preparation of {path}")
        failure = None
        if out.exception is not None:
            failure = ProcessingFailure.fromException(
                "preparation", out.exception, metadata=task.metadata, output_name=task.output_name,
                file_path=path, classification=out.classification, attempts=out.attempts)
        return out.value, failure, _retryRecord("preparation", task, out, file_path=path)

    return prep


def getAnalyzerRunFunc(analyzer, task, timeout=120, retry: RetryPolicy | None = None):
    from analyzer.utils.load import DYNAMIC_MODULES_LOADED

    if DYNAMIC_MODULES_LOADED:
        run_func = callTimeoutCloud
    else:
        run_func = callTimeout

    def attempt(chunk):
        if timeout is None:
            return runWithFinalize(analyzer, chunk, task.metadata, task.pipelines)
        return run_func(timeout, runWithFinalize, analyzer, chunk, task.metadata, task.pipelines)

    def inner(chunk):
        # One retry layer only: transient failures of this chunk, here.
        out = callWithRetry(
            lambda: attempt(chunk), retry,
            f"chunk [{chunk.event_start}, {chunk.event_stop}) of {chunk.file_path}")
        records = _retryRecord("chunk", task, out, chunk=chunk)
        if out.exception is None:
            return DaskRunResult(out.value, [], chunk.nevents, records)
        failure = ProcessingFailure.fromException(
            "chunk", out.exception, metadata=task.metadata, output_name=task.output_name, chunk=chunk,
            classification=out.classification, attempts=out.attempts)
        return DaskRunResult(None, [failure], 0, records)

    return inner


def dumpAndComplete(metadata, output_name, dask_result):
    result, exceptions = dask_result.maybe_result, list(dask_result.maybe_exceptions)
    if result is not None:
        try:
            result = result.toBytes()
        except Exception as e:  # noqa: BLE001 - the whole merged result is lost
            exceptions.append(ProcessingFailure.fromException(
                "task", e, metadata=metadata, output_name=output_name))
            result = None

    return DaskRunResult(
        CompletedTask(result, metadata, output_name),
        exceptions,
        dask_result.events_processed,
        list(dask_result.retries),
    )


def processTask(
    client,
    analyzer,
    task,
    chunk_size,
    reduction_factor,
    max_sample_events=None,
    timeout=120,
    target_final_count=1,
    retry=None,
):
    chunked = task.file_set.toChunked(chunk_size)
    n_events = chunked.chunked_events
    chunks = list(chunked.iterChunks())
    if max_sample_events:
        new_chunks = []
        total = 0
        for c in chunks:
            total += c.nevents or 0
            new_chunks.append(c)
            if total > max_sample_events:
                break

        chunks = new_chunks

    with dask.annotate(priority=0):
        task_futures = client.map(
            getAnalyzerRunFunc(analyzer, task, timeout=timeout, retry=retry),
            chunks,
            key=f"analyze--{task.metadata['dataset_name']}-{task.metadata['sample_name']}",
        )
    with dask.annotate(priority=50):
        reduced_futures = reduceResults(
            client,
            iaddMany,
            task_futures,
            target_final_count=target_final_count,
            reduction_factor=reduction_factor,
            key_suffix=f"{task.metadata['dataset_name']}-{task.metadata['sample_name']}",
        )
    with dask.annotate(priority=100):
        final = client.map(
            ft.partial(dumpAndComplete, task.metadata, task.output_name),
            reduced_futures,
            key=f"complete--{task.metadata['dataset_name']}-{task.metadata['sample_name']}",
        )
    return n_events, final, task_futures, reduced_futures


def run(
    client,
    chunk_size,
    reduction_factor,
    analyzer,
    tasks,
    max_sample_events=None,
    timeout=120,
    target_final_count=1,
    report: RunReport | None = None,
    retry: RetryPolicy | None = None,
):
    report = report if report is not None else RunReport()
    tasks = {i: x for i, x in enumerate(tasks)}

    file_prep_tasks = {}
    file_prep_task_mapping = {}
    file_prep_file_mapping = {}
    complete_task_mapping = {}

    progress_bar = Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        RateColumn(),
    )
    total_prep = 0
    total_events = 0
    total_chunks = 0
    bar_prep = progress_bar.add_task("Prep Tasks")
    # bar_events = progress_bar.add_task("Analyzed Events")
    # bar_chunks = progress_bar.add_task("Chunks")
    bar_completed = progress_bar.add_task("Completed Events")

    for i, task in tasks.items():
        file_set = task.file_set
        file_set.updateFromCache()
        needed_updates = file_set.getNeededUpdatesFuncs()
        futures = client.map(
            getPrepFunc(task, retry),
            needed_updates,
            key=f"prep--{task.metadata['dataset_name']}-{task.metadata['sample_name']}",
        )
        total_prep += len(needed_updates)
        file_prep_tasks[i] = set(futures)
        for f, update in zip(futures, needed_updates):
            file_prep_task_mapping[f] = i
            file_prep_file_mapping[f] = update.args[0]

    progress_bar.update(bar_prep, total=total_prep)
    # progress_bar.update(bar_events, total=0)

    as_comp = as_completed((y for x in file_prep_tasks.values() for y in x))
    # all_analysis_tasks = set()
    # all_merge_tasks = set()
    all_complete_tasks = set()

    def handleTaskProcess(n_events, completion_tasks, analysis_tasks, merge_tasks, index):
        nonlocal total_events, total_chunks
        for f in completion_tasks:
            complete_task_mapping[f] = index
        as_comp.update(completion_tasks)
        # as_comp.update(analysis_tasks)
        # as_comp.update(merge_tasks)
        # all_analysis_tasks.update(analysis_tasks)
        all_complete_tasks.update(completion_tasks)
        # all_merge_tasks.update(merge_tasks)
        total_events += n_events
        # total_chunks += len(analysis_tasks)
        # progress_bar.update(bar_events, total=total_events)
        # progress_bar.update(bar_chunks, total=total_chunks)
        progress_bar.update(bar_completed, total=total_events)

    for i, task in tasks.items():
        if not file_prep_tasks[i]:
            n_events, completion_tasks, analysis_tasks, merge_tasks = processTask(
                client,
                analyzer,
                task,
                chunk_size,
                reduction_factor,
                max_sample_events=max_sample_events,
                timeout=timeout,
                target_final_count=target_final_count,
                retry=retry,
            )
            handleTaskProcess(n_events, completion_tasks, analysis_tasks, merge_tasks, i)

    with progress_bar:
        for batch in as_comp.batches():
            for future in batch:
                #     if future in all_analysis_tasks or future in all_merge_tasks:
                #         chunk_processed_events = client.get_events("chunks_processed")
                #         chunk_error_events = client.get_events("chunks_error")
                #         progress_bar.update(bar_chunks, advance=len(chunk_processed_events))
                #         progress_bar.update(bar_chunks, advance=len(chunk_error_events))
                #         for chunk in chunk_processed_events:
                #             progress_bar.update(bar_events, advance=chunk.nevents)
                #         continue

                error = None
                try:
                    result = future.result()
                except Exception as e:  # noqa: BLE001 - recorded below
                    error = e
                    result = None

                if future in file_prep_task_mapping:
                    progress_bar.update(bar_prep, advance=1)
                    index = file_prep_task_mapping.pop(future)
                    path = file_prep_file_mapping.pop(future, None)
                    if error is not None:
                        report.recordFailure(ProcessingFailure.fromException(
                            "preparation", error, metadata=tasks[index].metadata,
                            output_name=tasks[index].output_name, file_path=path))
                    elif result is not None:
                        info, failure, records = result
                        for r in records:
                            report.retries.append(r)
                        if failure is not None:
                            report.recordFailure(failure)
                        if info is not None:
                            tasks[index].file_set.updateFileInfo(info)
                    future.cancel()
                    file_prep_tasks[index].remove(future)
                    if not file_prep_tasks[index]:
                        task = tasks[index]
                        n_events, completion_tasks, analysis_tasks, merge_tasks = (
                            processTask(
                                client,
                                analyzer,
                                task,
                                chunk_size,
                                reduction_factor,
                                max_sample_events=max_sample_events,
                                timeout=timeout,
                                target_final_count=target_final_count,
                                retry=retry,
                            )
                        )
                        handleTaskProcess(
                            n_events, completion_tasks, analysis_tasks, merge_tasks, index
                        )

                elif future in all_complete_tasks:
                    index = complete_task_mapping.pop(future, None)
                    if result is None:
                        # Worker loss (KilledWorker), merge or scheduler failure:
                        # everything merged into this future is lost.
                        task = tasks[index] if index is not None else None
                        report.recordFailure(ProcessingFailure.fromException(
                            "task", error if error is not None else RuntimeError("no result"),
                            metadata=task.metadata if task else None,
                            output_name=task.output_name if task else None))
                        future.cancel()
                        continue
                    for r in result.retries:
                        report.retries.append(r)
                    for failure in result.maybe_exceptions:
                        report.recordFailure(failure)
                    ret = result.maybe_result
                    progress_bar.update(bar_completed, advance=result.events_processed)
                    if ret.result is not None:
                        yield ret

                    future.cancel()
                if report.abortRequested:
                    # fail-fast: stop scheduling; outstanding work stays missing
                    pending = [f for f in list(file_prep_task_mapping) + list(complete_task_mapping)]
                    client.cancel(pending)
                    return
                # elif future in all_analysis_tasks:
                #     ret = result.maybe_result
                #     progress_bar.update(bar_events, advance=result.events_processed)
                #     progress_bar.update(bar_chunks, advance=1)


def runOnDaskWorkers(client, func, items, timeout=None):
    """``Executor.runOnWorkers`` on Dask workers (one task per item, not
    cached, never merged into results)."""
    import time
    import uuid

    futures = [client.submit(func, item, pure=False, key=f"preflight-{uuid.uuid4().hex}") for item in items]
    deadline = None if timeout is None else time.monotonic() + timeout
    out = []
    for f in futures:
        try:
            left = None if deadline is None else max(1.0, deadline - time.monotonic())
            out.append((True, f.result(timeout=left)))
        except Exception as e:  # noqa: BLE001 - reported by the caller (incl. timeouts)
            out.append((False, e))
    client.cancel(futures)
    return out


@define
class LocalDaskExecutor(Executor):
    max_workers: int
    min_workers: int

    worker_memory: str = "4GB"
    dashboard_address: str = "localhost:8789"
    schedd_address: str | None = "localhost:12358"
    adapt: bool = True
    chunk_size: int | None = 100000
    processes: bool = True
    cluster: Any = None
    client: Any = None
    reduction_factor: int = 2
    target_final_count: int = 1
    timeout: int = 600

    def runOnWorkers(self, func, items, timeout=None):
        return runOnDaskWorkers(self.client, func, items, timeout)

    def setup(self, needed_resources):
        configureDask()
        self.cluster = LocalCluster(
            dashboard_address=self.dashboard_address,
            memory_limit=self.worker_memory,
            n_workers=self.max_workers,
            scheduler_kwargs={"host": self.schedd_address},
            processes=self.processes,
        )

        self.client = Client(self.cluster)

    def run(self, analyzer, tasks, max_sample_events=None, report=None, retry=None):
        with self.cluster:
            yield from run(
                self.client,
                self.chunk_size,
                self.reduction_factor,
                analyzer,
                tasks,
                max_sample_events=max_sample_events,
                timeout=self.timeout,
                target_final_count=self.target_final_count,
                report=report,
                retry=retry,
            )


@define
class LPCCondorDask(Executor):
    container: str
    venv_path: str = ".venv"
    x509_path: str | None = None
    log_path: str = "logs/condor"
    worker_timeout: int | None = 7200
    min_workers: int = 1
    max_workers: int = 10

    worker_memory: str = "4GB"
    dashboard_address: str | None = "localhost:8789"
    schedd_address: str | None = "localhost:12358"
    adapt: bool = True
    chunk_size: int | None = 100000
    reduction_factor: int = 5
    timeout: int = 1200
    cluster: Any = None
    client: Any = None
    target_final_count: int = 1

    def run(self, analyzer, tasks, max_sample_events=None, report=None, retry=None):
        with self.cluster:
            yield from run(
                self.client,
                self.chunk_size,
                self.reduction_factor,
                analyzer,
                tasks,
                max_sample_events=max_sample_events,
                timeout=self.timeout,
                target_final_count=self.target_final_count,
                report=report,
                retry=retry,
            )

    def runOnWorkers(self, func, items, timeout=None):
        # Runs on the adaptive cluster's workers; with few queued tasks the
        # cluster stays at its minimum size (min_workers).
        return runOnDaskWorkers(self.client, func, items, timeout)

    def setup(self, needed_resources):
        configureDask()

        condor_temp_loc = (
            Path(CONFIG.general.base_data_path) / CONFIG.condor.temp_location
        )
        condor_temp_loc / ".cmslpc-local-conf"
        # os.environ["LPC_CONDOR_CONFIG"] = "/etc/condor/config.d/01_cmslpc_interactive"
        #         os.environ["LPC_CONDOR_LOCAL"] = str(condor_config)
        # os.environ["CONDOR_CONFIG"] = os.environ["LPC_CONDOR_CONFIG"]
        #
        #
        #         if not condor_config.exists():
        #             with open(condor_config, "w") as f:
        #                 f.write(
        #                     """#!/bin/bash
        # python3 /usr/local/bin/cmslpc-local-conf.py | grep -v "LOCAL_CONFIG_FILE"""
        #                 )
        #         breakpoint()
        from lpcjobqueue import LPCCondorCluster

        package = createCondorPackage(self.container, self.venv_path, needed_resources)
        logpath = Path(self.log_path).resolve()
        logpath.mkdir(exist_ok=True, parents=True)
        kwargs = {}
        kwargs["worker_extra_args"] = [
            *dask.config.get("jobqueue.lpccondor.worker_extra_args")
        ]
        kwargs["job_extra_directives"] = {
            "+MaxRuntime": self.worker_timeout,
        }
        kwargs["python"] = f"{str(self.venv_path)}/bin/python"
        # prologue = dask.config.get("jobqueue.lpccondor.job-script-prologue")

        prologue = ["export DASK_DISTRIBUTED__WORKER__DAEMON=0", "source setup.sh"]
        prologue.append(
            "export DASK_INTERNAL_INHERIT_CONFIG="
            + dask.config.serialize(dask.config.global_config)
        )

        self.cluster = LPCCondorCluster(
            ship_env=False,
            image=package.container,
            memory=self.worker_memory,
            transfer_input_files=package.transfer_file_list,
            log_directory=logpath,
            scheduler_options=dict(dashboard_address=self.dashboard_address),
            job_script_prologue=prologue,
            **kwargs,
        )
        logger.info(f"Started cluster {self.cluster}")
        self.cluster.adapt(minimum_jobs=self.min_workers, maximum_jobs=self.max_workers)
        self.client = Client(self.cluster)
