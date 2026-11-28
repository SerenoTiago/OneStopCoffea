"""Processing failure handling, run summary, strict exit status, bookkeeping
and atomic writes (F1, 2026-11-27)."""

import json
import os
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from analyzer.core.event_collection import (
    DasCollection,
    FileChunk,
    FileInfo,
    FileSet,
    FileListCollection,
    buildMissingFileset,
)
from analyzer.core.exceptions import ResultIntegrityError
from analyzer.core.executors.executor import ExecutionTask
from analyzer.core.results import ResultGroup, ResultProvenance, loadResults
from analyzer.utils.intervals import overlappingPairs
from analyzer.core.run_report import (
    EXIT_INCOMPLETE,
    EXIT_OK,
    EXIT_WRITE_FAILURE,
    ProcessingFailure,
    RunReport,
)
from analyzer.core.running import runFromPath, patchFromPath, runTasks
from analyzer.utils.atomic_io import atomicWriteBytes

REPO = Path(__file__).parents[2]
DATA = REPO / "tests" / "test_data" / "nano_dy.root"
MODULES = REPO / "tests" / "modules" / "reliability_test_modules.py"
N = 40  # entries in nano_dy.root; chunks of 10


# ------------------------------------------------------------ fixtures
def _setup(tmp_path, fail_starts=(), extra_files=(), name="analysis.yaml", location_priorities=None):
    (tmp_path / "eras").mkdir(exist_ok=True)
    (tmp_path / "datasets").mkdir(exist_ok=True)
    yaml.dump([{"name": "test_era", "luminosity": 1.0}], open(tmp_path / "eras" / "e.yaml", "w"))
    yaml.dump([{
        "name": "dy", "title": "DY", "era": "test_era", "sample_type": "MC",
        "samples": [{"name": "s", "n_events": N, "x_sec": 1.0, "source": {
            "type": "FileListCollection", "tree_name": "Events",
            "files": [str(DATA)] + [str(f) for f in extra_files]}}],
    }], open(tmp_path / "datasets" / "d.yaml", "w"))
    cfg = {
        "analyzer": {"default_run_builder": {"strategy_name": "NoSystematics"}, "nominal": [
            {"module_name": "FailOnChunkStart", "fail_starts": list(fail_starts)},
            {"module_name": "CountEvents"},
        ]},
        "event_collections": [{"dataset": "dy", "pipelines": ["nominal"]}],
        "extra_dataset_paths": [str(tmp_path / "datasets")],
        "extra_era_paths": [str(tmp_path / "eras")],
        "extra_module_paths": [str(MODULES)],
        "extra_executors": {"imm-10": {"executor_name": "ImmediateExecutor", "chunk_size": 10}},
    }
    if location_priorities:
        cfg["location_priorities"] = location_priorities
    path = tmp_path / name
    yaml.dump(cfg, open(path, "w"))
    return path


def _run(cfg, out, **kw):
    return runFromPath(str(cfg), str(out), "imm-10", return_report=True, **kw)


def _summary(out):
    return json.loads((Path(out) / "run_summary.json").read_text())


def _counts(out_dirs):
    files = sorted(str(f) for d in out_dirs for f in Path(d).glob("*.result"))
    res = loadResults(files)
    sample = res["dy"]["s"]
    return res, sample, sample["pipelines"]["nominal"]


# ------------------------------------------------- successful processing
def test_successful_run_is_complete_with_exact_provenance(tmp_path):
    cfg = _setup(tmp_path)
    report = _run(cfg, tmp_path / "out", strict=True)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_OK and s["status"] == "complete" and s["exit_code"] == 0
    assert (s["execution_succeeded"], s["requested_work_complete"], s["event_limited"], s["full_dataset_complete"]) == (True, True, False, True)
    smp = s["samples"]["dy__s"]
    assert smp["scope"] == "full_dataset" and smp["full_dataset_complete"] is True
    assert smp["expected_events"] == smp["processed_events"] == N and smp["matches_dataset_n_events"] is True
    assert smp["files"][str(DATA)]["processed"] == [[0, N]] and smp["missing_events"] == 0
    _, sample, nominal = _counts([tmp_path / "out"])
    assert sorted(sample["_provenance"].file_set.files[str(DATA)].chunks) == [(0, 10), (10, 20), (20, 30), (30, 40)]
    # zero selected events in every chunk is still complete processing
    assert nominal["n_selected"].count == 0.0 and nominal["n_processed"].count == N


# ------------------------------------------------- deterministic failures
def test_module_failure_is_recorded_per_chunk_and_strict_fails(tmp_path, caplog):
    cfg = _setup(tmp_path, fail_starts=[10])
    report = _run(cfg, tmp_path / "out", strict=True)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_INCOMPLETE and s["status"] == "failed"
    (f,) = s["failures"]
    assert (f["stage"], f["file_path"], f["event_start"], f["event_stop"]) == ("chunk", str(DATA), 10, 20)
    assert f["exception_type"] == "RuntimeError" and "synthetic module failure" in f["message"]
    assert f["sample_name"] == "s" and "Traceback" in f["traceback"]
    smp = s["samples"]["dy__s"]
    assert smp["processed_events"] == 30 and smp["failed_events"] == 10
    assert smp["files"][str(DATA)]["failed"] == [[10, 20]]
    # remaining chunks still processed; the failed one is not in the provenance
    _, sample, nominal = _counts([tmp_path / "out"])
    chunks = sample["_provenance"].file_set.files[str(DATA)].chunks
    assert (10, 20) not in chunks and len(chunks) == 3 and nominal["n_processed"].count == 30
    assert any("entries [10, 20)" in r.getMessage() for r in caplog.records)


def test_permissive_mode_reports_but_exits_zero(tmp_path):
    cfg = _setup(tmp_path, fail_starts=[0])
    report = _run(cfg, tmp_path / "out", strict=False)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_OK and s["status"] == "failed" and s["n_failures"] == 1


def test_cli_exit_status(tmp_path):
    from analyzer.cli.cli import cli

    ok = _setup(tmp_path, name="ok.yaml")
    bad = _setup(tmp_path, fail_starts=[20], name="bad.yaml")
    r = CliRunner()
    assert r.invoke(cli, ["run", str(ok), str(tmp_path / "o1"), "-e", "imm-10", "--strict"]).exit_code == 0
    assert r.invoke(cli, ["run", str(bad), str(tmp_path / "o2"), "-e", "imm-10", "--strict"]).exit_code == EXIT_INCOMPLETE
    res = r.invoke(cli, ["run", str(bad), str(tmp_path / "o3"), "-e", "imm-10"])
    assert res.exit_code == 0 and _summary(tmp_path / "o3")["status"] == "failed"
    summ = tmp_path / "custom.json"
    r.invoke(cli, ["run", str(ok), str(tmp_path / "o4"), "-e", "imm-10", "--summary", str(summ)])
    assert json.loads(summ.read_text())["complete"] is True


# ------------------------------------------------- preparation failures
def test_inaccessible_file_stays_intended_work(tmp_path):
    missing = tmp_path / "does_not_exist.root"
    cfg = _setup(tmp_path, extra_files=[missing])
    report = _run(cfg, tmp_path / "out", strict=True)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_INCOMPLETE
    smp = s["samples"]["dy__s"]
    assert smp["files_unknown_nevents"] == [str(missing)] and smp["expected_events_known"] is False
    assert smp["files"][str(missing)]["status"] == "failed" and smp["files"][str(missing)]["nevents"] is None
    assert smp["matches_dataset_n_events"] is False  # unknown size, not silently zero
    (f,) = s["failures"]
    assert f["stage"] == "preparation" and f["file_path"] == str(missing)


def test_tochunked_keeps_unprepared_files_in_the_intended_set(caplog):
    fs = FileSet(files={"a": FileInfo("a", 20, "Events"), "b": FileInfo("b", None, "Events")})
    chunked = fs.toChunked(10)
    assert sorted(chunked.files) == ["a"] and fs.unprepared() == ["b"] and "b" in fs.files
    assert any("cannot be chunked" in r.getMessage() for r in caplog.records)


# -------------------------------------------------------------- patching
def test_patch_recovers_only_missing_work_without_duplication(tmp_path):
    bad = _setup(tmp_path, fail_starts=[10, 30], name="bad.yaml")
    good = _setup(tmp_path, name="good.yaml")
    _run(bad, tmp_path / "main")
    report = patchFromPath(str(good), [str(p) for p in (tmp_path / "main").glob("*.result")],
                           str(tmp_path / "patch"), "imm-10", strict=True)
    assert report.exitCode() == EXIT_OK
    pss = _summary(tmp_path / "patch")
    ps = pss["samples"]["dy__s"]
    assert ps["expected_events"] == 20 and ps["processed_events"] == 20  # only the missing work
    # the patch covers its requested work; dataset completeness needs all directories
    assert ps["scope"] == "missing_work" and ps["full_dataset_complete"] is None
    assert pss["requested_work_complete"] is True and pss["full_dataset_complete"] is None
    ms = _summary(tmp_path / "main")
    assert (ms["execution_succeeded"], ms["requested_work_complete"], ms["full_dataset_complete"]) == (False, False, False)
    # combined: complete, no overlap (merge would raise), same yields as a full run
    _, sample, nominal = _counts([tmp_path / "main", tmp_path / "patch"])
    assert sample["_provenance"].chunked_events == N and nominal["n_processed"].count == N
    _run(good, tmp_path / "full")
    _, _, full = _counts([tmp_path / "full"])
    assert full["n_processed"].count == nominal["n_processed"].count
    # patching again finds nothing to do
    again = patchFromPath(str(good), [str(p) for d in ("main", "patch") for p in (tmp_path / d).glob("*.result")],
                          str(tmp_path / "patch2"), "imm-10", strict=True)
    assert again.exitCode() == EXIT_OK and not list((tmp_path / "patch2").glob("*.result"))
    # a second copy of the patch output is a duplicate contribution: rejected
    dups = [str(_copy(p, tmp_path / "dup")) for p in (tmp_path / "patch").glob("*.result")]
    with pytest.raises(ResultIntegrityError):
        loadResults([str(p) for d in ("main", "patch") for p in (tmp_path / d).glob("*.result")] + dups)


def _copy(p, d):
    d.mkdir(exist_ok=True)
    q = d / p.name
    q.write_bytes(p.read_bytes())
    return q


def test_patch_forwards_location_priorities(tmp_path, monkeypatch):
    import analyzer.core.running as running

    cfg = _setup(tmp_path, fail_starts=[10], location_priorities=["T1_PREFERRED"])
    _run(cfg, tmp_path / "main")
    seen = {}
    orig_tasks, orig_missing = running.getTasksExplicit, running.buildMissingFileset

    def spy_tasks(*a, **kw):
        seen["tasks"] = kw.get("location_priorities")
        return orig_tasks(*a, **kw)

    def spy_missing(*a, **kw):
        seen["missing"] = kw.get("location_priorities")
        return orig_missing(*a, **kw)

    monkeypatch.setattr(running, "getTasksExplicit", spy_tasks)
    monkeypatch.setattr(running, "buildMissingFileset", spy_missing)
    patchFromPath(str(cfg), [str(p) for p in (tmp_path / "main").glob("*.result")], str(tmp_path / "p"), "imm-10")
    assert seen == {"tasks": ["T1_PREFERRED"], "missing": ["T1_PREFERRED"]}


def test_missing_das_files_use_replica_priorities(monkeypatch):
    import analyzer.core.event_collection as ec

    replicas = [{"root://bad//f1": "T2_BAD", "root://good//f1": "T1_GOOD"},
                {"root://bad//f2": "T2_BAD", "root://good//f2": "T1_GOOD"}]
    monkeypatch.setattr(ec, "getDasFileSet", lambda das: replicas)
    src = DasCollection("/X/Y/NANOAOD")
    done = FileSet(files={"root://good//f1": FileInfo("root://good//f1", 10, "Events", chunks={(0, 10)}, target_chunk_size=10)})
    for _ in range(20):
        missing = buildMissingFileset(src, done, location_priorities=["T1_GOOD"])
        assert set(missing.files) == {"root://good//f1", "root://good//f2"}
        assert missing.files["root://good//f1"].chunks == set()  # nothing left of f1


# ----------------------------------------------- range bookkeeping rules
def _sample(chunks, chunk_size=10, nevents=40, path="f.root"):
    root = ResultGroup("ROOT"); ds = ResultGroup("d"); s = ResultGroup("s", metadata={"n_events": nevents})
    root.addResult(ds); ds.addResult(s)
    s.addResult(ResultProvenance("_provenance", FileSet(files={path: FileInfo(
        path, nevents, "Events", chunks=set(chunks), target_chunk_size=chunk_size)})))
    return root


def test_duplicate_overlapping_and_incompatible_ranges_are_rejected():
    with pytest.raises(ResultIntegrityError, match="Overlapping"):
        _sample({(0, 10)}).__iadd__(_sample({(0, 10)}))
    with pytest.raises(ResultIntegrityError, match="more than once"):
        _sample({(0, 10)}).__iadd__(_sample({(5, 15)}))
    with pytest.raises(RuntimeError, match="target_chunk_size: 10 vs 5"):
        _sample({(0, 10)}).__iadd__(_sample({(10, 15)}, chunk_size=5))
    merged = _sample({(0, 10)})
    merged += _sample({(10, 20)})  # adjacent ranges are fine
    assert merged["d"]["s"]["_provenance"].chunked_events == 20
    assert overlappingPairs([(0, 10), (10, 20)]) == [] and overlappingPairs([(0, 10), (9, 20)]) == [((0, 10), (9, 20))]


def test_summary_flags_unexpected_duplicate_and_missing_ranges(tmp_path):
    fs = FileSet(files={"f": FileInfo("f", 40, "Events")})
    task = ExecutionTask(fs, {"dataset_name": "d", "sample_name": "s", "n_events": 40}, [], "d__s")
    rep = RunReport(strict=True)
    rep.registerTasks([task])
    rep.recordWritten("d__s", _sample({(0, 10)}, path="f").toBytes(), "a")
    rep.recordWritten("d__s", _sample({(0, 10)}, path="f").toBytes(), "b")  # duplicate
    rep.recordWritten("d__s", _sample({(40, 50)}, nevents=40, path="f").toBytes(), "c")  # beyond nevents
    rep.recordWritten("d__s", _sample({(0, 10)}, path="other").toBytes(), "d")  # not intended
    s = rep.summary()["samples"]["d__s"]
    assert s["status"] == "incomplete" and rep.exitCode() == EXIT_INCOMPLETE
    assert ("f", (0, 10), (0, 10)) in s["overlapping_ranges"]
    assert ("f", 40, 50) in s["unexpected_ranges"] and ("other", 0, 10) in s["unexpected_ranges"]
    assert s["processed_events"] == 10 and s["missing_events"] == 30


def test_event_limited_runs():
    fs = FileSet(files={"f": FileInfo("f", 40, "Events"), "g": FileInfo("g", None, "Events")})
    task = ExecutionTask(fs, {"dataset_name": "d", "sample_name": "s", "n_events": 80}, [], "d__s")
    rep = RunReport(strict=True, max_sample_events=10)
    rep.registerTasks([task])
    rep.recordWritten("d__s", _sample({(0, 10)}, path="f").toBytes(), "a")
    s = rep.summary()
    assert s["complete"] and rep.exitCode() == EXIT_OK  # unprepared "g": not attempted by design
    assert s["samples"]["d__s"]["matches_dataset_n_events"] is None
    # a failure still fails an event-limited strict run
    rep.recordFailure(ProcessingFailure.fromException("chunk", RuntimeError("x"),
                      metadata={"dataset_name": "d", "sample_name": "s"}, output_name="d__s",
                      chunk=FileChunk("f", 10, 20)))
    assert rep.exitCode() == EXIT_INCOMPLETE


def test_event_limited_run_end_to_end(tmp_path):
    cfg = _setup(tmp_path)
    report = _run(cfg, tmp_path / "out", strict=True, max_sample_events=10)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_OK and s["max_sample_events"] == 10
    assert s["samples"]["dy__s"]["processed_events"] == 10
    # successful and complete for the requested work, but never a complete dataset
    assert (s["execution_succeeded"], s["requested_work_complete"], s["event_limited"], s["full_dataset_complete"]) == (True, True, True, False)
    assert s["samples"]["dy__s"]["scope"] == "event_limited" and s["samples"]["dy__s"]["full_dataset_complete"] is False


# ------------------------------------------------- write failures / atomic
def test_atomic_write_preserves_existing_file_and_cleans_up(tmp_path):
    target = tmp_path / "x.result"
    target.write_bytes(b"valid")

    class Boom:
        def __len__(self):
            return 3

    with pytest.raises(TypeError):
        atomicWriteBytes(target, Boom())
    assert target.read_bytes() == b"valid" and [p.name for p in tmp_path.iterdir()] == ["x.result"]
    atomicWriteBytes(target, b"new")
    assert target.read_bytes() == b"new"


def test_atomic_write_permissions(tmp_path):
    """Ordinary creation permissions (umask applied by the kernel, as for
    open()), not mkstemp's 0600; a replaced file keeps its mode."""
    import os
    import stat

    old = os.umask(0o022)  # test process only
    try:
        new = atomicWriteBytes(tmp_path / "new.result", b"x")
        assert stat.S_IMODE(new.stat().st_mode) == 0o644
        shared = tmp_path / "shared.result"
        shared.write_bytes(b"old")
        os.chmod(shared, 0o664)
        atomicWriteBytes(shared, b"new")
        assert stat.S_IMODE(shared.stat().st_mode) == 0o664 and shared.read_bytes() == b"new"
    finally:
        os.umask(old)


def test_result_write_failure_gives_exit_4_and_is_not_processed(tmp_path, monkeypatch):
    import analyzer.utils.atomic_io as aio

    cfg = _setup(tmp_path)
    real = aio.atomicWriteBytes
    calls = {"n": 0}

    def flaky(path, data):
        calls["n"] += 1
        if calls["n"] == 2 and str(path).endswith(".result"):
            raise OSError("disk full (simulated)")
        return real(path, data)

    monkeypatch.setattr(aio, "atomicWriteBytes", flaky)
    report = _run(cfg, tmp_path / "out", strict=False)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_WRITE_FAILURE and s["n_write_failures"] == 1
    smp = s["samples"]["dy__s"]
    assert smp["processed_events"] == 30 and smp["failed_events"] == 10 and s["status"] == "failed"
    assert len(list((tmp_path / "out").glob("*.result"))) == 3
    assert not [p for p in (tmp_path / "out").iterdir() if p.name.startswith(".")]


def test_executor_exception_still_writes_summary(tmp_path):
    class Exploding:
        def setup(self, needed):
            pass

        def run(self, analyzer, tasks, max_sample_events=None, report=None):
            raise RuntimeError("cluster went away (simulated)")
            yield

    class A:
        def neededResources(self, meta):
            return []

    task = ExecutionTask(FileSet(files={"f": FileInfo("f", 10, "Events")}),
                         {"dataset_name": "d", "sample_name": "s", "n_events": 10}, [], "d__s")
    with pytest.raises(RuntimeError, match="cluster went away"):
        runTasks(A(), [task], Exploding(), tmp_path / "out", strict=True)
    s = _summary(tmp_path / "out")
    assert s["status"] == "failed" and s["failures"][0]["stage"] == "executor"


# ---------------------------------------------------- Dask partial failure
class _StubAnalyzer:
    def __init__(self, fail_start):
        self.fail_start = fail_start

    def run(self, chunk, metadata, pipelines=None):
        if chunk.event_start == self.fail_start:
            raise ValueError(f"stub failure at {chunk.event_start}")
        root = ResultGroup("ROOT"); ds = ResultGroup(metadata["dataset_name"])
        s = ResultGroup(metadata["sample_name"], metadata=metadata)
        root.addResult(ds); ds.addResult(s)
        s.addResult(ResultProvenance("_provenance", chunk.toFileSet()))
        return root


def test_dask_partial_failure_is_reported(tmp_path):
    from distributed import Client, LocalCluster
    from analyzer.core.executors import dask_exec

    good = FileInfo("f.root", 40, "Events")
    bad = FileInfo(str(tmp_path / "gone.root"), None, "Events")
    task = ExecutionTask(FileSet(files={"f.root": good, bad.file_path: bad}),
                         {"dataset_name": "d", "sample_name": "s", "n_events": 40}, [], "d__s")
    rep = RunReport(strict=True)
    rep.registerTasks([task])
    with LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None) as cl, Client(cl) as client:
        out = list(dask_exec.run(client, 10, 2, _StubAnalyzer(fail_start=20), [task], timeout=None, report=rep))
    assert len(out) == 1  # the partial result is still delivered
    for r in out:
        rep.recordWritten(r.output_name, r.result, "mem")
    s = rep.summary()
    stages = sorted((f["stage"], f["event_start"]) for f in s["failures"])
    assert stages == [("chunk", 20), ("preparation", None)]
    smp = s["samples"]["d__s"]
    assert smp["processed_events"] == 30 and smp["failed_events"] == 10 and rep.exitCode() == EXIT_INCOMPLETE
    assert smp["files_unknown_nevents"] == [bad.file_path]


# ----------------------------------------------------- bookkeeping fixes
def test_fileinfo_empty_and_fileset_isub():
    assert FileInfo("f", 10).empty is False  # unchunked
    assert FileInfo("f", 10, chunks=set()).empty is True
    assert FileInfo("f", 10, chunks={(0, 10)}).empty is False
    a = FileSet(files={"f": FileInfo("f", 20, chunks={(0, 10), (10, 20)}), "g": FileInfo("g", 5, chunks={(0, 5)})})
    b = FileSet(files={"f": FileInfo("f", 20, chunks={(0, 10)})})
    a -= b
    assert a.files["f"].chunks == {(10, 20)} and a.files["g"].chunks == {(0, 5)}
    c = FileSet(files={"f": FileInfo("f", 20)})  # unchunked on both sides: nothing left
    c -= FileSet(files={"f": FileInfo("f", 20)})
    assert c.files["f"].chunks == set()
    with pytest.raises(RuntimeError, match="chunked and unchunked"):  # whole file minus a range
        FileSet(files={"f": FileInfo("f", 20)}).__isub__(FileSet(files={"f": FileInfo("f", 20, chunks={(0, 10)})}))


def test_processing_failure_records_are_picklable():
    import pickle

    try:
        raise KeyError("x")
    except KeyError as e:
        f = ProcessingFailure.fromException("chunk", e, metadata={"dataset_name": "d", "sample_name": "s"},
                                            chunk=FileChunk("f", 0, 10))
    g = pickle.loads(pickle.dumps(f))
    assert g == f and "KeyError" in g.traceback and "entries [0, 10)" in g.describe()
    with pytest.raises(ValueError):
        ProcessingFailure.fromException("nonsense", RuntimeError())
