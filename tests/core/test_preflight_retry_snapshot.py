"""Smoke-chunk preflight, transient retries and expected-input snapshots
(F3, 2026-11-27; simplified in the reduction pass)."""

import json
import os
import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from analyzer.core.completeness import CompletenessError, CompletenessPolicy
from analyzer.core.era import EraRepo
from analyzer.core.retry import callWithRetry, classifyException
from analyzer.core.run_report import EXIT_INCOMPLETE, EXIT_OK
from analyzer.core.running import patchFromPath, runFromPath
from analyzer.core.snapshot import expectedFromSnapshots, loadSnapshot

REPO = Path(__file__).parents[2]
DATA = REPO / "tests" / "test_data" / "nano_dy.root"
MODULES = REPO / "tests" / "modules" / "reliability_test_modules.py"
N = 40
_R = EraRepo()
_R.addFromFile(REPO / "analyzer_resources/eras/2024.yaml")
ERA = _R["2024"]
JC = ERA["jet_corrections"]
needs_cvmfs = pytest.mark.skipif(not Path(JC["files"]["AK4"]).exists(), reason="needs /cvmfs")


# ------------------------------------------------------------- fixtures
@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch):
    import analyzer.core.retry as retry

    monkeypatch.setattr(retry, "RETRY_DELAY", 0.0)


def _setup(tmp_path, modules, files=(DATA,), name="analysis.yaml", n_events=N, executor=None,
           mc_normalization=None):
    (tmp_path / "eras").mkdir(exist_ok=True)
    (tmp_path / "datasets").mkdir(exist_ok=True)
    yaml.dump([{"name": "test_era", "luminosity": 1.0}], open(tmp_path / "eras" / "e.yaml", "w"))
    yaml.dump([{
        "name": "dy", "title": "DY", "era": "test_era", "sample_type": "MC",
        "samples": [{"name": "s", "n_events": n_events, "x_sec": 1.0, "source": {
            "type": "FileListCollection", "tree_name": "Events", "files": [str(f) for f in files]}}],
    }], open(tmp_path / "datasets" / "d.yaml", "w"))
    cfg = {
        "analyzer": {"default_run_builder": {"strategy_name": "NoSystematics"},
                     "nominal": list(modules) + [{"module_name": "CountEvents"}]},
        "event_collections": [{"dataset": "dy", "pipelines": ["nominal"],
                               **({"mc_normalization": mc_normalization} if mc_normalization else {})}],
        "extra_dataset_paths": [str(tmp_path / "datasets")],
        "extra_era_paths": [str(tmp_path / "eras")],
        "extra_module_paths": [str(MODULES)],
        "extra_executors": {"imm-10": {"executor_name": "ImmediateExecutor", "chunk_size": 10},
                            **({"dask-10": executor} if executor else {})},
    }
    path = tmp_path / name
    yaml.dump(cfg, open(path, "w"))
    return path


def _run(cfg, out, executor="imm-10", **kw):
    return runFromPath(str(cfg), str(out), executor, return_report=True, **kw)


def _summary(out, name="run_summary.json"):
    return json.loads((Path(out) / name).read_text())


def _results(out):
    return sorted(str(p) for p in Path(out).glob("*.result"))


def _flakyCalls(tag):
    """Attempts per chunk of the dynamically loaded ``FlakyIO`` module."""
    import sys

    mods = {id(m): m for m in list(sys.modules.values()) if isinstance(getattr(m, "FLAKY_CALLS", None), dict)}
    return sorted(v for m in mods.values() for (t, _), v in m.FLAKY_CALLS.items() if t == tag)


def _count(paths):
    from analyzer.core.results import loadResults

    s = loadResults(paths)["dy"]["s"]
    return s["pipelines"]["nominal"]["n_processed"].count, s["_provenance"].chunked_events


# ------------------------------------------------------ classification
def test_exception_classification():
    assert classifyException(OSError("XRootD error: [ERROR] Operation expired in file f")) == "transient"
    assert classifyException(OSError("File did not vector_read properly: [ERROR] Server responded with an "
                                     "error: [3005] I/O limit exceeded and wait")) == "transient"
    assert classifyException(ConnectionResetError("peer")) == "transient"
    assert classifyException(OSError("File did not open properly: [FATAL] Invalid address")) == "unknown"
    assert classifyException(TimeoutError()) == "unknown"  # the executor's chunk timeout
    # uproot.source.xrootd raises TimeoutError (an OSError subclass) for XRootD
    # status 206 (errOperationExpired), with the XRootD message: transient
    assert classifyException(TimeoutError(
        "XRootD error: [ERROR] Operation expired in file root://host//store/mc/f.root")) == "transient"
    assert classifyException(TimeoutError("[ERROR] Operation expired")) == "transient"  # fs.query path
    import concurrent.futures

    from fsspec.exceptions import FSTimeoutError

    assert classifyException(concurrent.futures.TimeoutError()) == "unknown"  # callTimeout(Cloud)
    assert classifyException(FSTimeoutError()) == "unknown"  # fsspec sync timeout, no XRootD status
    assert classifyException(FileNotFoundError("socket timeout.json")) == "deterministic"
    for e in (KeyError("Summer24_V9"), RuntimeError("fastsim mismatch"), ValueError("x"), TypeError("y")):
        assert classifyException(e) == "deterministic"
    from analyzer.core.exceptions import ResultIntegrityError

    assert classifyException(ResultIntegrityError("overlap")) == "deterministic"

    class Odd(Exception):
        pass

    assert classifyException(Odd("socket timeout")) == "unknown"  # never transient by default
    try:
        try:
            raise OSError("[ERROR] Socket timeout")
        except OSError as inner:
            raise RuntimeError("read failed") from inner
    except RuntimeError as e:
        assert classifyException(e) == "transient"  # a transient I/O cause


def test_callWithRetry_bounds_and_delays(monkeypatch):
    import analyzer.core.retry as retry

    monkeypatch.setattr(retry, "RETRY_DELAY", 5.0)
    calls, sleeps = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("[ERROR] Operation expired")
        return "ok"

    assert callWithRetry(flaky, 2, sleep=sleeps.append) == "ok" and len(calls) == 3 and sleeps == [5, 10]
    calls.clear()
    with pytest.raises(OSError) as exhausted:
        callWithRetry(flaky, 1, sleep=lambda s: None)
    assert exhausted.value.attempts == 2  # bounded: 1 retry
    with pytest.raises(KeyError) as det:
        callWithRetry(lambda: {}["x"], 5, sleep=lambda s: None)
    assert det.value.attempts == 1  # deterministic: never retried


# ------------------------------------------------------ retries end to end
def test_transient_failure_recovered_counts_once(tmp_path):
    cfg = _setup(tmp_path, [{"module_name": "FlakyIO", "kind": "transient", "times": 1, "tag": "rec"}])
    report = _run(cfg, tmp_path / "out", strict=True, retries=2)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_OK and s["status"] == "complete" and s["n_failures"] == 0
    assert _flakyCalls("rec") == [2] * 4  # each chunk retried once
    assert _count(_results(tmp_path / "out")) == (N, N)  # each chunk contributes exactly once


def test_persistent_transient_exhausts_and_is_reported(tmp_path):
    cfg = _setup(tmp_path, [{"module_name": "FlakyIO", "kind": "transient", "times": 99, "tag": "exh"}])
    report = _run(cfg, tmp_path / "out", strict=True, retries=2)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_INCOMPLETE and s["n_failures"] == 4
    assert {(f["classification"], f["attempts"]) for f in s["failures"]} == {("transient", 3)}
    assert s["processed_events"] == 0


@pytest.mark.parametrize("kind,cls", [("deterministic", "deterministic"), ("unknown", "unknown")])
def test_non_transient_failures_are_not_retried(tmp_path, kind, cls):
    cfg = _setup(tmp_path, [{"module_name": "FlakyIO", "kind": kind, "times": 1, "tag": f"nr-{kind}"}])
    report = _run(cfg, tmp_path / "out", strict=True, retries=2)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_INCOMPLETE
    assert {(f["classification"], f["attempts"]) for f in s["failures"]} == {(cls, 1)}  # not retried


def test_dask_retry_recovers_once(tmp_path):
    from distributed import Client, LocalCluster
    from analyzer.core.event_collection import FileInfo, FileSet
    from analyzer.core.executors import dask_exec
    from analyzer.core.executors.executor import ExecutionTask
    from analyzer.core.results import ResultGroup, ResultProvenance
    from analyzer.core.run_report import RunReport

    class Flaky:
        tries = {}

        def run(self, chunk, metadata, pipelines=None):
            n = Flaky.tries.get(chunk.event_start, 0) + 1
            Flaky.tries[chunk.event_start] = n
            if chunk.event_start == 20 and n == 1:
                raise OSError("[ERROR] Socket timeout")
            root = ResultGroup("ROOT"); ds = ResultGroup("d"); s = ResultGroup("s", metadata=metadata)
            root.addResult(ds); ds.addResult(s)
            s.addResult(ResultProvenance("_provenance", chunk.toFileSet()))
            return root

    task = ExecutionTask(FileSet(files={"f.root": FileInfo("f.root", 40, "Events")}),
                         {"dataset_name": "d", "sample_name": "s", "n_events": 40}, [], "d__s")
    rep = RunReport(strict=True)
    rep.registerTasks([task])
    with LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None) as cl, Client(cl) as c:
        out = list(dask_exec.run(c, 10, 2, Flaky(), [task], timeout=None, report=rep,
                                 retries=2))
    for r in out:
        rep.recordWritten(r.output_name, r.result, "mem")
    s = rep.summary()
    assert s["complete"] and s["processed_events"] == 40 and Flaky.tries[20] == 2  # recovered once



@pytest.mark.parametrize("executor", ["imm-10", "dask-10"])
def test_failure_after_partial_execution_contributes_once(tmp_path, monkeypatch, executor):
    """A transient failure *after* earlier modules built results (histogram,
    cutflow, count) and after the generator-weight sum and provenance were
    recorded: the failed attempt's partial results are discarded and the
    successful retry contributes exactly once."""
    from analyzer.core.results import loadResults

    _dask10(monkeypatch)
    modules = [{"module_name": "RecordResults"},
               {"module_name": "FlakyIO", "kind": "transient", "times": 1, "tag": f"partial-{executor}"}]
    cfg = _setup(tmp_path, modules, mc_normalization="genweight")
    (tmp_path / "ref").mkdir()
    ref_cfg = _setup(tmp_path / "ref", [{"module_name": "RecordResults"}], mc_normalization="genweight")
    report = _run(cfg, tmp_path / "out", executor=executor, strict=True, retries=2)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_OK, s["failures"]
    assert s["n_failures"] == 0  # every chunk failed once (FlakyIO times=1), so every chunk was retried
    if executor == "imm-10":  # (Dask pickles the dynamic module: its counter is not visible here)
        assert _flakyCalls(f"partial-{executor}") == [2] * 4
    _run(ref_cfg, tmp_path / "ref_out", strict=True)  # no fault: the reference

    def content(out):
        smp = loadResults(_results(out))["dy"]["s"]
        nom = smp["pipelines"]["nominal"]
        prov = smp["_provenance"].file_set
        gw = smp["_gen_weight_sum"]
        h = nom["h_partial"].histogram
        return dict(hist=(float(h.sum().value), float(h.sum().variance)),
                    cutflow=dict(nom["cutflow_partial"].cutflow), count=nom["n_partial"].count,
                    n_processed=nom["n_processed"].count,
                    gen=(gw.n_events, gw.sum_genweight, gw.sum_sign_genweight),
                    prov={p: sorted(f.chunks) for p, f in prov.files.items()})

    got, ref = content(tmp_path / "out"), content(tmp_path / "ref_out")
    assert got == ref
    assert got["hist"] == (N, N) and got["cutflow"] == {"all": N} and got["count"] == N == got["n_processed"]
    assert got["gen"][0] == N and got["prov"] == {str(DATA): [(0, 10), (10, 20), (20, 30), (30, 40)]}


# ------------------------------------------------------- smoke preflight
def _dask10(monkeypatch):
    import analyzer.core.running as running
    from analyzer.core.executors.dask_exec import LocalDaskExecutor

    premade = running.getPremadeExcutors
    monkeypatch.setattr(running, "getPremadeExcutors", lambda: {**premade(), "dask-10": LocalDaskExecutor(
        min_workers=1, max_workers=1, processes=False, chunk_size=10, timeout=None,
        dashboard_address=None, schedd_address=None)})


def test_smoke_missing_branch_stops_before_processing(tmp_path):
    from analyzer.cli.cli import cli

    cfg = _setup(tmp_path, [{"module_name": "NeedsColumn", "column": "Muon.no_such_branch"}])
    report = _run(cfg, tmp_path / "out", strict=True, smoke=True)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_INCOMPLETE and not _results(tmp_path / "out")
    assert s["failures"] and {f["stage"] for f in s["failures"]} == {"smoke"}
    assert s["smoke"][0]["ok"] is False and "no_such_branch" in " ".join(s["smoke"][0]["errors"])
    res = CliRunner().invoke(cli, ["run", str(cfg), str(tmp_path / "o2"), "-e", "imm-10", "--strict", "--preflight"])
    assert res.exit_code == EXIT_INCOMPLETE
    ok = _setup(tmp_path, [{"module_name": "NeedsColumn", "column": "Muon.pt"}], name="ok.yaml")
    assert _run(ok, tmp_path / "o3", strict=True, smoke=True).exitCode() == EXIT_OK


def test_smoke_inaccessible_representative(tmp_path):
    gone = tmp_path / "gone.root"
    cfg = _setup(tmp_path, [], files=[gone, DATA], n_events=N)
    _run(cfg, tmp_path / "out", smoke=True)
    s = _summary(tmp_path / "out")
    assert [(x["file"], x["ok"]) for x in s["smoke"]] == [(str(gone), False), (str(DATA), True)]  # next candidate
    # the inaccessible file stays intended work: a preparation failure, missing
    # in the summary, listed (count unknown) in the expected-input snapshot
    assert [(f["stage"], f["file_path"]) for f in s["failures"]] == [("preparation", str(gone))]
    assert s["status"] != "complete" and not s["full_dataset_complete"]
    snap = json.loads((tmp_path / "out" / "expected_inputs.json").read_text())
    assert {f["physical"]: f["nevents"] for f in snap["samples"]["dy/s"]["files"]} == {str(gone): None, str(DATA): N}
    (tmp_path / "b").mkdir()
    cfg2 = _setup(tmp_path / "b", [], files=[gone], n_events=N)
    report = _run(cfg2, tmp_path / "out2", strict=True, smoke=True)
    s2 = _summary(tmp_path / "out2")
    assert [f["stage"] for f in s2["failures"]] == ["smoke"] and report.exitCode() == EXIT_INCOMPLETE
    assert not _results(tmp_path / "out2") and s2["processed_events"] == 0  # nothing processed
    snap2 = json.loads((tmp_path / "out2" / "expected_inputs.json").read_text())
    assert [f["physical"] for f in snap2["samples"]["dy/s"]["files"]] == [str(gone)]  # still intended


@needs_cvmfs
def test_jer_smear_checksum_is_mandatory():
    from analyzer.modules.common.jet_calibration import load_smear

    assert load_smear(JC)["JERSmear"] is not None
    with pytest.raises(RuntimeError, match="smear_md5"):
        load_smear({k: v for k, v in JC.items() if k != "smear_md5"})
    with pytest.raises(RuntimeError, match="md5"):
        load_smear({**JC, "smear_md5": "0" * 32})  # a cached set never bypasses the pin


@needs_cvmfs
def test_production_configs_pass_lint():
    from analyzer.core.analysis import loadAnalysis
    from analyzer.core.linting import LintLevel, runLint

    for f in ("backgrounds_corrected", "split_signals", "1LCR_data"):
        msgs = runLint(loadAnalysis(str(REPO / f"configurations/production/hadronic_susy/{f}.yaml")))
        assert not [m for m in msgs if m.level == LintLevel.ERROR], f


def test_smoke_chunk_does_not_contribute(tmp_path):
    cfg = _setup(tmp_path, [])
    report = _run(cfg, tmp_path / "out", strict=True, smoke=True)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_OK and s["smoke"][0]["ok"] is True
    assert _count(_results(tmp_path / "out")) == (N, N)  # smoke events not counted


def test_smoke_failure_stops_before_processing(tmp_path):
    cfg = _setup(tmp_path, [{"module_name": "FailOnChunkStart", "fail_starts": [0]}])
    report = _run(cfg, tmp_path / "out", strict=True, smoke=True)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_INCOMPLETE and not _results(tmp_path / "out")
    assert [f["stage"] for f in s["failures"]] == ["smoke"]  # deterministic: no other candidate tried


def test_local_dask_smoke_and_retries(tmp_path, monkeypatch):
    _dask10(monkeypatch)
    cfg = _setup(tmp_path, [{"module_name": "FlakyIO", "kind": "transient", "times": 1, "tag": "dask"}])
    report = _run(cfg, tmp_path / "out", executor="dask-10", strict=True, smoke=True, retries=2)
    s = _summary(tmp_path / "out")
    assert report.exitCode() == EXIT_OK, s["failures"]
    assert s["smoke"][0]["ok"] and _count(_results(tmp_path / "out")) == (N, N)
    bad = _setup(tmp_path, [{"module_name": "FailOnChunkStart", "fail_starts": [0]}], name="bad.yaml")
    report = _run(bad, tmp_path / "out_bad", executor="dask-10", strict=True, smoke=True)
    assert [f["stage"] for f in _summary(tmp_path / "out_bad")["failures"]] == ["smoke"]
    assert not _results(tmp_path / "out_bad")


# -------------------------------------------------------------- snapshots
def test_snapshot_written_and_immutable(tmp_path):
    cfg = _setup(tmp_path, [])
    _run(cfg, tmp_path / "out", strict=True)
    snap = tmp_path / "out" / "expected_inputs.json"
    data = loadSnapshot(snap)
    smp = data["samples"]["dy/s"]
    assert smp["n_events"] == N
    assert smp["files"][0]["nevents"] == N and smp["files"][0]["logical"] == os.path.normpath(str(DATA))
    prov = data["provenance"]
    assert prov["config_sha256"] and prov["command"] == "run" and "git" in prov and "filter_sample" in prov
    assert not os.access(snap, os.W_OK)
    _run(cfg, tmp_path / "out", strict=True)  # a second run never overwrites it
    assert (tmp_path / "out" / "expected_inputs_1.json").exists() and loadSnapshot(snap) == data


def _check(paths, snapshots=None, configs=None, require=None):
    return CompletenessPolicy(mode="strict", expected_snapshots=list(snapshots or []),
                              analysis_configs=list(configs or []), require=require).evaluatePaths(paths)


def test_snapshot_based_completeness(tmp_path, monkeypatch):
    bad = _setup(tmp_path, [{"module_name": "FailOnChunkStart", "fail_starts": [10]}], name="bad.yaml")
    good = _setup(tmp_path, [], name="good.yaml")
    _run(bad, tmp_path / "main")
    snap = str(tmp_path / "main" / "expected_inputs.json")
    main = _results(tmp_path / "main")
    assert loadSnapshot(snap)["samples"]["dy/s"]["files"]  # the intended inputs, despite the failed chunk
    rep = _check(main, [snap])
    assert not rep.complete and rep.get("dy", "s").incomplete_files  # main alone incomplete
    patchFromPath(str(good), main, str(tmp_path / "patch"), "imm-10", strict=True)
    both = main + _results(tmp_path / "patch")
    assert _check(both, [snap]).complete  # main + patch against the ORIGINAL expectation
    assert not (tmp_path / "patch" / "expected_inputs.json").exists()  # a patch never defines it
    # removing a result file is detected although the run summary of the patch said complete
    assert _summary(tmp_path / "patch")["complete"]
    assert not _check(main[1:] + _results(tmp_path / "patch"), [snap]).complete
    # duplicates are rejected
    dup = tmp_path / "dup"
    dup.mkdir()
    shutil.copy(_results(tmp_path / "patch")[0], dup / "copy.result")
    assert _check(both + _results(dup), [snap]).get("dy", "s").status == "overlapping"
    # no live dataset query: the configuration repositories are never consulted
    import analyzer.core.completeness as comp

    monkeypatch.setattr(comp, "expectedFromAnalyses", lambda *a, **k: (_ for _ in ()).throw(AssertionError("live")))
    assert _check(both, [snap]).complete
    # live dataset definitions change after production: the snapshot expectation does not
    d = yaml.safe_load(open(tmp_path / "datasets" / "d.yaml"))
    d[0]["samples"][0]["n_events"] = N + 5
    d[0]["samples"][0]["source"]["files"].append(str(tmp_path / "added_later.root"))
    yaml.dump(d, open(tmp_path / "datasets" / "d.yaml", "w"))
    assert _check(both, [snap]).complete
    monkeypatch.undo()
    assert not _check(both, configs=[str(good)]).complete  # the live definitions now disagree
    with pytest.raises(ValueError, match="not both"):
        CompletenessPolicy(mode="strict", expected_snapshots=[snap], analysis_configs=[str(good)])


def test_event_limited_and_invalid_snapshots_are_refused(tmp_path):
    cfg = _setup(tmp_path, [])
    _run(cfg, tmp_path / "lim", max_sample_events=10)
    assert not (tmp_path / "lim" / "expected_inputs.json").exists()  # event-limited: no snapshot
    _run(cfg, tmp_path / "full")
    good = json.loads((tmp_path / "full" / "expected_inputs.json").read_text())

    def write(name, data):
        p = tmp_path / name
        p.write_text(json.dumps(data))
        return str(p)

    with pytest.raises(CompletenessError, match="kind/version"):  # e.g. an F3 v1 (possibly limited) snapshot
        loadSnapshot(write("v1.json", {**good, "snapshot_version": 1}))

    tampered = json.loads(json.dumps(good))
    tampered["samples"]["dy/s"]["n_events"] = N + 1  # file counts no longer sum to n_events
    with pytest.raises(CompletenessError, match="sum to"):
        loadSnapshot(write("t.json", tampered))
    dup = json.loads(json.dumps(good))
    dup["samples"]["dy/s"]["files"] *= 2
    with pytest.raises(CompletenessError, match="duplicate"):
        loadSnapshot(write("d.json", dup))
    other = json.loads(json.dumps(good))
    other["samples"]["dy/s"]["files"][0]["logical"] = "/store/other.root"
    with pytest.raises(CompletenessError, match="conflicting"):
        expectedFromSnapshots([str(tmp_path / "full" / "expected_inputs.json"), write("o.json", other)])
    # two independent snapshots (e.g. backgrounds and signals) combine
    two = json.loads(json.dumps(good))
    two["samples"]["dy2/s"] = {**two["samples"].pop("dy/s"), "dataset_name": "dy2"}
    exp = expectedFromSnapshots([str(tmp_path / "full" / "expected_inputs.json"), write("two.json", two)])
    assert set(exp.samples) == {("dy", "s"), ("dy2", "s")}
    # unknown expected counts stay unknown and are taken from the processed file itself
    unk = json.loads(json.dumps(good))
    unk["samples"]["dy/s"]["files"][0]["nevents"] = None
    assert _check(_results(tmp_path / "full"), [write("u.json", unk)]).complete


def test_osca_check_with_snapshot(tmp_path):
    from analyzer.cli.cli import cli

    cfg = _setup(tmp_path, [])
    _run(cfg, tmp_path / "out")
    snap = str(tmp_path / "out" / "expected_inputs.json")
    r = CliRunner()
    assert r.invoke(cli, ["check", *_results(tmp_path / "out"), "--snapshot", snap, "--strict"]).exit_code == 0
    res = r.invoke(cli, ["check", *_results(tmp_path / "out"), "--snapshot", snap, "-c", str(cfg)])
    assert res.exit_code != 0 and "either" in res.output


def test_normalization_uses_result_metadata_and_refuses_drifted_patches(tmp_path):
    """Snapshot-based normalization takes x_sec, era luminosity and the MC
    normalization convention from the result metadata written at production
    time; changing the live definitions afterwards does not change the
    yields, and a patch written with changed definitions is refused instead
    of silently using whichever file is merged first."""
    from analyzer.core.exceptions import ResultIntegrityError
    from analyzer.core.results import loadResults, mergeAndScale

    def era(lumi):
        yaml.dump([{"name": "test_era", "lumi": lumi}], open(tmp_path / "eras" / "e.yaml", "w"))

    def live(x_sec):
        d = yaml.safe_load(open(tmp_path / "datasets" / "d.yaml"))
        d[0]["samples"][0]["x_sec"] = x_sec
        yaml.dump(d, open(tmp_path / "datasets" / "d.yaml", "w"))

    def yield_(paths):
        out = mergeAndScale(loadResults(paths), completeness=CompletenessPolicy(mode="strict",
                                                                                 expected_snapshots=[snap]))
        return out["dy"]["pipelines"]["nominal"]["n_processed"].count

    cfg = _setup(tmp_path, [{"module_name": "FailOnChunkStart", "fail_starts": [10]}], name="bad.yaml")
    era(2.0)
    _run(cfg, tmp_path / "main")
    snap = str(tmp_path / "main" / "expected_inputs.json")
    main = _results(tmp_path / "main")
    good = _setup(tmp_path, [], name="good.yaml")  # rewrites the same definitions (x_sec 1)
    era(2.0)
    patchFromPath(str(good), main, str(tmp_path / "patch"), "imm-10", strict=True)
    both = main + _results(tmp_path / "patch")
    ref = yield_(both)
    assert ref == pytest.approx(2.0 * 1.0)  # lumi * x_sec / N * N (unit normalization)
    live(5.0)
    era(7.0)
    assert yield_(both) == ref  # live definitions are not read by normalization
    patchFromPath(str(good), main, str(tmp_path / "patch_drift"), "imm-10", strict=True)
    drift = _results(tmp_path / "patch_drift")
    for paths in (main + drift, drift + main):
        with pytest.raises(ResultIntegrityError, match="different x_sec"):
            loadResults(paths)
    live(1.0)
    patchFromPath(str(good), main, str(tmp_path / "patch_lumi"), "imm-10", strict=True)
    with pytest.raises(ResultIntegrityError, match="different era luminosity"):
        loadResults(main + _results(tmp_path / "patch_lumi"))


def test_filtered_snapshot_is_authoritative_only_for_its_samples(tmp_path):
    """An unlimited --filter-sample run is authoritative for the samples it
    lists; a dataset-level requirement (datacard backgrounds) needs every
    sample of the dataset at production time, a missing dataset fails, and
    snapshots from campaigns with different sample lists are not combined."""
    cfg = _setup(tmp_path, [])
    d = yaml.safe_load(open(tmp_path / "datasets" / "d.yaml"))
    d[0]["samples"].append({**d[0]["samples"][0], "name": "s2"})
    yaml.dump(d, open(tmp_path / "datasets" / "d.yaml", "w"))
    runFromPath(str(cfg), str(tmp_path / "only_s"), "imm-10", filter_sample="s", strict=True)
    snap_s = str(tmp_path / "only_s" / "expected_inputs.json")
    data = loadSnapshot(snap_s)
    assert list(data["samples"]) == ["dy/s"]
    assert data["provenance"]["filter_sample"] == "s" and data["provenance"]["dataset_samples"] == {"dy": ["s", "s2"]}
    res_s = _results(tmp_path / "only_s")
    assert _check(res_s, [snap_s], require=["dy/s"]).complete  # sample-level: fine
    with pytest.raises(CompletenessError, match=r"only partially covered.*\['s2'\]"):
        _check(res_s, [snap_s], require=["dy"])  # the whole dataset was required
    with pytest.raises(CompletenessError, match="match no sample"):
        _check(res_s, [snap_s], require=["dy/s", "other_bkg"])  # a missing dataset
    runFromPath(str(cfg), str(tmp_path / "only_s2"), "imm-10", filter_sample="s2", strict=True)
    snap_s2 = str(tmp_path / "only_s2" / "expected_inputs.json")
    both = res_s + _results(tmp_path / "only_s2")
    assert _check(both, [snap_s, snap_s2], require=["dy"]).complete  # together: the whole dataset
    # a later campaign with a different sample list cannot be combined silently
    d[0]["samples"].append({**d[0]["samples"][0], "name": "s3"})
    yaml.dump(d, open(tmp_path / "datasets" / "d.yaml", "w"))
    runFromPath(str(cfg), str(tmp_path / "later_s2"), "imm-10", filter_sample="s2", strict=True)
    with pytest.raises(CompletenessError, match="different sample lists"):
        _check(both, [snap_s, str(tmp_path / "later_s2" / "expected_inputs.json")], require=["dy"])
