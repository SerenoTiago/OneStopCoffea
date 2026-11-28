"""Result-level completeness, normalization policies and downstream
safeguards (F2, 2026-11-27)."""

import json
from pathlib import Path

import hist
import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from analyzer.core.completeness import (
    CompletenessError,
    CompletenessPolicy,
    evaluateCompleteness,
    expectedFromAnalyses,
    logicalFileId,
    observePaths,
    observeResults,
)
from analyzer.core.event_collection import FileInfo, FileSet
from analyzer.core.exceptions import ResultIntegrityError
from analyzer.core.results import (
    GEN_WEIGHT_SUM_NAME,
    GenWeightSum,
    Histogram,
    ResultGroup,
    ResultProvenance,
    loadResults,
    mergeAndScale,
)

LUMI = 100.0
F_MC = ["root://site-a//store/mc/x/f1.root", "root://site-a//store/mc/x/f2.root"]
F_DATA = ["/local/data/d1.root", "/local/data/d2.root"]
NEV = {F_MC[0]: 30, F_MC[1]: 20, F_DATA[0]: 40, F_DATA[1]: 10}


# ------------------------------------------------------------- fixtures
def _config(tmp_path, name="analysis.yaml", data_files=F_DATA):
    d = tmp_path / "cfg"
    (d / "datasets").mkdir(parents=True, exist_ok=True)
    (d / "eras").mkdir(exist_ok=True)
    yaml.dump([{"name": "e", "luminosity": LUMI}], open(d / "eras" / "e.yaml", "w"))
    yaml.dump([
        {"name": "mc_lo", "title": "LO", "era": "e", "sample_type": "MC", "samples": [
            {"name": "s", "n_events": 50, "x_sec": 2.0, "source": {"type": "FileListCollection", "files": F_MC}}]},
        {"name": "mc_nlo", "title": "NLO", "era": "e", "sample_type": "MC", "samples": [
            {"name": "s", "n_events": 50, "x_sec": 3.0, "source": {"type": "FileListCollection", "files": F_MC}}]},
        {"name": "data", "title": "Data", "era": "e", "sample_type": "Data", "samples": [
            {"name": "s", "n_events": 50, "source": {"type": "FileListCollection", "files": list(data_files)}}]},
    ], open(d / "datasets" / "d.yaml", "w"))
    cfg = {"analyzer": {"p": []},
           "event_collections": [{"dataset": "mc_lo", "pipelines": ["p"]},
                                 {"dataset": "mc_nlo", "pipelines": ["p"], "mc_normalization": "sign_genweight"},
                                 {"dataset": "data", "pipelines": ["p"]}],
           "extra_dataset_paths": [str(d / "datasets")], "extra_era_paths": [str(d / "eras")]}
    path = d / name
    yaml.dump(cfg, open(path, "w"))
    return path


def _hist(values):
    h = hist.Hist(hist.axis.Regular(3, 0, 3), storage=hist.storage.Weight())
    v = np.asarray(values, dtype=float)
    h.view().value = v
    h.view().variance = v * 0.5
    return Histogram("h", axes=[], histogram=h)


def _sample(ds, sample_type, chunks, values=(1.0, 2.0, 3.0), norm="unit", gen=None, x_sec=1.0, n_events=50):
    """ROOT/ds/s with provenance ``chunks`` = {path: [(a, b), ...]}."""
    meta = dict(dataset_name=ds, sample_name="s", sample_type=sample_type, n_events=n_events,
                x_sec=x_sec, era={"name": "e", "lumi": LUMI}, mc_normalization=norm)
    root = ResultGroup("ROOT"); dsg = ResultGroup(ds); s = ResultGroup("s", metadata=meta)
    root.addResult(dsg); dsg.addResult(s)
    s.addResult(ResultProvenance("_provenance", FileSet(files={
        p: FileInfo(p, NEV.get(p, 30), "Events", chunks=set(c), target_chunk_size=10) for p, c in chunks.items()})))
    pipe = ResultGroup("pipelines"); p = ResultGroup("p"); pipe.addResult(p); s.addResult(pipe)
    p.addResult(_hist(values))
    if gen is not None:
        s.addResult(GenWeightSum(GEN_WEIGHT_SUM_NAME, sum_sign_genweight=gen[0], sum_genweight=gen[1], n_events=gen[2]))
    return root


def _full(path):
    return [(a, min(a + 10, NEV[path])) for a in range(0, NEV[path], 10)]


def _write(result, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(result.toBytes())
    return str(path)


def _complete_set(tmp_path, sub="main"):
    d = tmp_path / sub
    return [
        _write(_sample("mc_lo", "MC", {f: _full(f) for f in F_MC}, x_sec=2.0), d / "mc_lo.result"),
        _write(_sample("mc_nlo", "MC", {f: _full(f) for f in F_MC}, norm="sign_genweight", gen=(40.0, 123.0, 50),
                       x_sec=3.0), d / "mc_nlo.result"),
        _write(_sample("data", "Data", {f: _full(f) for f in F_DATA}, values=(5.0, 6.0, 7.0)), d / "data.result"),
    ]


def _strict(cfg, require=None):
    return CompletenessPolicy(mode="strict", analysis_configs=[str(cfg)], require=require)


# ------------------------------------------------------- completeness
def test_logical_file_ids_merge_replicas():
    assert logicalFileId("root://a.ch//store/mc/x/f.root") == logicalFileId("root://b.it:1094//store/mc/x/f.root")
    assert logicalFileId("/eos/uscms/store/user/u/f.root") == "/store/user/u/f.root"
    assert logicalFileId("/local/./data/f.root") == "/local/data/f.root"


def test_complete_data_and_mc_pass_strict(tmp_path):
    cfg = _config(tmp_path)
    rep = _strict(cfg).evaluatePaths(_complete_set(tmp_path))
    assert rep.complete and {s.status for s in rep.samples.values()} == {"complete"}
    assert rep.get("data", "s").processed_events == 50 and rep.get("data", "s").expected_events == 50


def test_incomplete_data_and_mc_fail_with_details(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    _write(_sample("data", "Data", {F_DATA[0]: _full(F_DATA[0])}), tmp_path / "main" / "data.result")  # file 2 missing
    _write(_sample("mc_lo", "MC", {F_MC[0]: [(0, 10), (20, 30)], F_MC[1]: _full(F_MC[1])}), tmp_path / "main" / "mc_lo.result")
    rep = _strict(cfg).evaluatePaths(paths)
    d, m = rep.get("data", "s"), rep.get("mc_lo", "s")
    assert d.status == "incomplete" and d.missing_files == [F_DATA[1]] and d.processed_events == 40
    assert m.status == "incomplete" and m.incomplete_files == {"/store/mc/x/f1.root": [(10, 20)]}
    with pytest.raises(CompletenessError, match=r"mc_lo/s: incomplete; processed 40 / expected 50"):
        rep.raiseIfIncomplete()


def test_missing_sample_and_unknown_coverage(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)[:2]  # no data result at all
    rep = _strict(cfg).evaluatePaths(paths)
    assert rep.get("data", "s").status == "missing" and not rep.complete
    # without expected inputs nothing can be certified
    rep2 = evaluateCompleteness(observePaths(_complete_set(tmp_path)), None)
    assert {s.status for s in rep2.samples.values()} == {"unknown"} and not rep2.complete
    # expected file list that cannot be established -> unknown
    exp = expectedFromAnalyses([cfg])
    exp.samples[("data", "s")].files = None
    rep3 = evaluateCompleteness(observePaths(_complete_set(tmp_path)), exp)
    assert rep3.get("data", "s").status == "unknown"


def test_required_subset_and_unknown_pattern(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    rep = _strict(cfg, require=["mc_lo/s", "data"]).evaluatePaths(paths[0:1] + paths[2:3])
    assert rep.complete and set(rep.samples) == {("mc_lo", "s"), ("data", "s")}
    rep = _strict(cfg, require=["mc_lo"]).evaluatePaths(paths)  # consumed but not required
    assert rep.get("mc_nlo", "s").status == "unexpected" and not rep.complete
    with pytest.raises(CompletenessError, match="match no sample"):
        _strict(cfg, require=["typo_dataset"]).evaluatePaths(paths)


def test_event_limited_results_are_not_complete(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    _write(_sample("mc_lo", "MC", {F_MC[0]: [(0, 10)]}), tmp_path / "main" / "mc_lo.result")  # --max-sample-events 10
    s = _strict(cfg).evaluatePaths(paths).get("mc_lo", "s")
    assert s.status == "incomplete" and s.missing_files == ["/store/mc/x/f2.root"] and s.processed_events == 10


def test_main_plus_patches(tmp_path):
    cfg = _config(tmp_path)
    main = _complete_set(tmp_path)
    _write(_sample("data", "Data", {F_DATA[0]: [(0, 10), (20, 30)]}), tmp_path / "main" / "data.result")
    # partial patch: still incomplete
    p1 = _write(_sample("data", "Data", {F_DATA[0]: [(10, 20)]}), tmp_path / "patch1" / "data.result")
    assert not _strict(cfg).evaluatePaths(main + [p1]).complete
    # completing patch (other replica path for the second file is the same logical input)
    p2 = _write(_sample("data", "Data", {F_DATA[0]: [(30, 40)], F_DATA[1]: _full(F_DATA[1])}), tmp_path / "patch2" / "data.result")
    rep = _strict(cfg).evaluatePaths(main + [p1, p2])
    assert rep.complete and len(rep.get("data", "s").result_files) == 3
    # duplicate patch input and overlapping patch are rejected
    dup = _write(_sample("data", "Data", {F_DATA[0]: [(10, 20)]}), tmp_path / "patch1_copy" / "data.result")
    assert _strict(cfg).evaluatePaths(main + [p1, p2, dup]).get("data", "s").status == "overlapping"
    ov = _write(_sample("data", "Data", {F_DATA[0]: [(15, 25)]}), tmp_path / "patch_ov" / "data.result")
    rep = _strict(cfg).evaluatePaths(main + [p1, p2, ov])
    assert rep.get("data", "s").status == "overlapping" and rep.get("data", "s").overlaps
    with pytest.raises(ResultIntegrityError):
        loadResults(main + [p1, p2, dup])  # F1 merge protection unchanged


def test_overlap_across_replicas_of_one_logical_file(tmp_path):
    cfg = _config(tmp_path)
    main = _complete_set(tmp_path)
    other_replica = "root://site-b:1094//store/mc/x/f1.root"
    NEV[other_replica] = 30
    extra = _write(_sample("mc_lo", "MC", {other_replica: [(0, 10)]}, x_sec=2.0), tmp_path / "rerun" / "mc_lo.result")
    loadResults(main + [extra])  # physically distinct paths: the merge does not see it ...
    assert _strict(cfg).evaluatePaths(main + [extra]).get("mc_lo", "s").status == "overlapping"  # ... this does


def test_removed_file_and_stale_summary(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    (tmp_path / "main" / "run_summary.json").write_text(json.dumps({"complete": True, "full_dataset_complete": True}))
    Path(paths[2]).unlink()  # a result file disappears after a successful run
    rep = _strict(cfg).evaluatePaths([p for p in paths if Path(p).exists()])
    assert rep.get("data", "s").status == "missing"  # the stale summary is never consulted


def test_inconsistent_metadata_and_counts(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    _write(_sample("data", "Data", {f: _full(f) for f in F_DATA}, n_events=60), tmp_path / "main" / "data.result")
    assert _strict(cfg).evaluatePaths(paths).get("data", "s").status == "inconsistent"
    cfg2 = _config(tmp_path / "x", data_files=F_DATA + ["/local/data/d3.root"])
    s = _strict(cfg2).evaluatePaths(_complete_set(tmp_path / "x")).get("data", "s")
    assert s.status == "incomplete" and s.missing_files == ["/local/data/d3.root"]


def test_older_results_without_summaries(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    assert not list((tmp_path / "main").glob("run_summary*.json"))
    assert _strict(cfg).evaluatePaths(paths).complete


# -------------------------------------------------------- normalization
def _hists(res):
    return {ds: res[ds]["pipelines"]["p"]["h"].histogram for ds in ("mc_lo", "mc_nlo", "data")}


def test_complete_yields_identical_in_legacy_strict_and_diagnostic(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    legacy = _hists(mergeAndScale(loadResults(paths)))
    strict = _hists(mergeAndScale(loadResults(paths), completeness=_strict(cfg)))
    diag = _hists(mergeAndScale(loadResults(paths), completeness=CompletenessPolicy(
        mode="diagnostic", analysis_configs=[str(cfg)])))
    for ds in legacy:
        for other in (strict, diag):
            assert np.array_equal(legacy[ds].values(flow=True), other[ds].values(flow=True))
            assert np.array_equal(legacy[ds].variances(flow=True), other[ds].variances(flow=True))
    # LO: lumi*xs/N ; NLO: lumi*xs/sum(sign genweight) ; variances scale with the square
    lo = LUMI * 2.0 / 50
    assert np.allclose(legacy["mc_lo"].values()[:3], np.array([1, 2, 3]) * lo)
    assert np.allclose(legacy["mc_lo"].variances()[:3], np.array([1, 2, 3]) * 0.5 * lo ** 2)
    nlo = LUMI * 3.0 / 40.0
    assert np.allclose(legacy["mc_nlo"].values()[:3], np.array([1, 2, 3]) * nlo)
    assert np.allclose(legacy["mc_nlo"].variances()[:3], np.array([1, 2, 3]) * 0.5 * nlo ** 2)
    assert np.array_equal(legacy["data"].values()[:3], [5.0, 6.0, 7.0])


def test_strict_rejects_before_normalization(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    _write(_sample("data", "Data", {F_DATA[0]: _full(F_DATA[0])}), tmp_path / "main" / "data.result")
    res = loadResults(paths)
    before = res["mc_lo"]["s"]["pipelines"]["p"]["h"].histogram.values().copy()
    with pytest.raises(CompletenessError, match="data/s: incomplete"):
        mergeAndScale(res, completeness=_strict(cfg))
    assert np.array_equal(res["mc_lo"]["s"]["pipelines"]["p"]["h"].histogram.values(), before)  # nothing scaled


def test_data_policies_for_incomplete_data(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    _write(_sample("data", "Data", {F_DATA[0]: _full(F_DATA[0])}, values=(5.0, 6.0, 7.0)),
           tmp_path / "main" / "data.result")  # 40 of 50
    legacy = mergeAndScale(loadResults(paths))["data"]["pipelines"]["p"]["h"].histogram.values()[:3]
    assert np.allclose(legacy, np.array([5, 6, 7]) * 50 / 40)  # legacy: extrapolated
    diag = mergeAndScale(loadResults(paths), completeness=_diag(cfg))
    assert np.array_equal(diag["data"]["pipelines"]["p"]["h"].histogram.values()[:3], [5, 6, 7])  # observed
    c = diag["data"].metadata["completeness"]
    assert c == dict(policy="diagnostic", status="incomplete", incomplete_samples=["s"])


def test_incomplete_mc_diagnostic_uses_processed_subset(tmp_path, caplog):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    # LO: 30 of 50 events processed ; NLO: sign-genweight sum 24 over 30 processed events
    _write(_sample("mc_lo", "MC", {F_MC[0]: _full(F_MC[0])}, x_sec=2.0), tmp_path / "main" / "mc_lo.result")
    _write(_sample("mc_nlo", "MC", {F_MC[0]: _full(F_MC[0])}, norm="sign_genweight", gen=(24.0, 70.0, 30), x_sec=3.0),
           tmp_path / "main" / "mc_nlo.result")
    with caplog.at_level("WARNING"):
        r = mergeAndScale(loadResults(paths), completeness=_diag(cfg))
    sub = {ds: r[ds]["pipelines"]["p"]["h"].histogram.values()[:3] for ds in ("mc_lo", "mc_nlo")}
    assert np.allclose(sub["mc_lo"], np.array([1, 2, 3]) * LUMI * 2.0 / 30)  # extrapolated subset
    assert np.allclose(sub["mc_nlo"], np.array([1, 2, 3]) * LUMI * 3.0 / 24.0)
    assert "DIAGNOSTIC: sample mc_lo--s is incomplete" in caplog.text and "extrapolated" in caplog.text
    assert r["mc_lo"].metadata["completeness"]["incomplete_samples"] == ["s"]


def test_invalid_denominators(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    _write(_sample("mc_nlo", "MC", {f: _full(f) for f in F_MC}, norm="sign_genweight", gen=(-2.0, 1.0, 50), x_sec=3.0),
           tmp_path / "main" / "mc_nlo.result")
    with pytest.raises(ResultIntegrityError, match="non-positive"):
        mergeAndScale(loadResults(paths), completeness=_strict(cfg))
    _write(_sample("mc_nlo", "MC", {f: _full(f) for f in F_MC}, norm="sign_genweight", gen=(40.0, 123.0, 49), x_sec=3.0),
           tmp_path / "main" / "mc_nlo.result")
    with pytest.raises(ResultIntegrityError, match="cover 49 events"):
        mergeAndScale(loadResults(paths), completeness=_strict(cfg))


def test_combined_main_and_patch_yields_equal_complete_run(tmp_path):
    cfg = _config(tmp_path)
    full = _complete_set(tmp_path, "full")
    main = _complete_set(tmp_path, "main")
    _write(_sample("data", "Data", {F_DATA[0]: _full(F_DATA[0])}, values=(4.0, 5.0, 6.0)), tmp_path / "main" / "data.result")
    patch = _write(_sample("data", "Data", {F_DATA[1]: _full(F_DATA[1])}, values=(1.0, 1.0, 1.0)), tmp_path / "patch" / "data.result")
    a = _hists(mergeAndScale(loadResults(full), completeness=_strict(cfg)))
    b = _hists(mergeAndScale(loadResults(main + [patch]), completeness=_strict(cfg)))
    for ds in a:
        assert np.array_equal(a[ds].values(flow=True), b[ds].values(flow=True))


# ------------------------------------------------------ downstream / CLI
def test_osca_check_cli(tmp_path):
    from analyzer.cli.cli import cli

    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    r = CliRunner()
    out = tmp_path / "c.json"
    res = r.invoke(cli, ["check", *paths, "-c", str(cfg), "--strict", "--json", str(out)])
    assert res.exit_code == 0, res.output
    assert json.loads(out.read_text())["complete"] is True
    res = r.invoke(cli, ["check", *paths[:2], "-c", str(cfg), "--strict"])
    assert res.exit_code == 3 and "missing" in res.output
    assert r.invoke(cli, ["check", *paths[:2], "-c", str(cfg)]).exit_code == 0  # report only


def test_postprocess_strict_rejects_incomplete_before_processing(tmp_path, monkeypatch):
    from analyzer.postprocessing import running as pp

    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    _write(_sample("data", "Data", {F_DATA[0]: _full(F_DATA[0])}), tmp_path / "main" / "data.result")
    ran = []

    class Proc:
        def run(self, results, prefix):
            ran.append(sorted(results.results))
            return []

    class Post:
        processors = [Proc()]
        do_merge_and_scale = True
        drop_sample_pattern = None
        luminosity_override = None
        completeness = _strict(cfg)

        def keepPatterns(self):
            return None

    monkeypatch.setattr(pp, "loadPostprocessor", lambda path: Post())
    with pytest.raises(CompletenessError):
        pp.runPostprocessors("unused.yaml", paths)
    assert ran == []  # nothing produced
    _complete_set(tmp_path)  # restore complete inputs
    pp.runPostprocessors("unused.yaml", paths)
    assert ran == [["data", "mc_lo", "mc_nlo"]]
    Post.completeness = _diag(cfg)
    _write(_sample("data", "Data", {F_DATA[0]: _full(F_DATA[0])}), tmp_path / "main" / "data.result")
    pp.runPostprocessors("unused.yaml", paths)  # explicitly permissive diagnostics remain usable
    assert len(ran) == 2


def test_postprocessor_config_parses_completeness_block(tmp_path):
    from analyzer.postprocessing.running import loadPostprocessor

    p = tmp_path / "pp.yaml"
    p.write_text("Postprocessing:\n  completeness:\n    mode: strict\n    analysis_configs: [a.yaml]\n"
                 "    require: [d/s]\n  processors: []\n")
    pc = loadPostprocessor(str(p))
    assert pc.completeness.mode == "strict" and pc.completeness.require == ["d/s"]
    q = tmp_path / "legacy.yaml"
    q.write_text("Postprocessing:\n  processors: []\n")
    assert loadPostprocessor(str(q)).completeness is None
    bad = tmp_path / "bad.yaml"
    bad.write_text("Postprocessing:\n  completeness:\n    mode: lenient\n  processors: []\n")
    with pytest.raises(ValueError, match=r"completeness"):  # unknown mode
        loadPostprocessor(str(bad))


def test_datacard_configs_require_strict_completeness():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mksd", Path(__file__).parents[2] / "scripts/combine/make_split_signal_datacards.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    text = m.yaml_for_signal(signal={"mstop": 1200, "mlsp": 100}, output_dir=Path("/x"), channel="c",
                             backgrounds=["tt_semileptonic_2024", "wjets_2024"],
                             completeness_configs=["bkg.yaml", "sig.yaml"])
    block = yaml.safe_load(text)["Postprocessing"]["completeness"]
    assert block["mode"] == "strict" and block["analysis_configs"] == ["bkg.yaml", "sig.yaml"]
    assert block["require"] == ["2stop_1200_2024_splitLSP/signal_T2tt_1200_100", "tt_semileptonic_2024", "wjets_2024"]
    diag = yaml.safe_load(m.yaml_for_signal(signal={"mstop": 1200, "mlsp": 100}, output_dir=Path("/x"), channel="c",
                                            backgrounds=["b"], completeness_configs=["a.yaml"],
                                            diagnostic=True))["Postprocessing"]["completeness"]
    assert diag["mode"] == "diagnostic" and "mc_policy" not in diag


# ------------------------------------------------- diagnostic integrity
def _diag(cfg=None):
    return CompletenessPolicy(mode="diagnostic", analysis_configs=[str(cfg)] if cfg else [])


def test_diagnostic_allows_incomplete_and_limited_but_not_corrupted(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    # incomplete / event-limited: allowed (labelled)
    _write(_sample("mc_lo", "MC", {F_MC[0]: [(0, 10)]}, x_sec=2.0), tmp_path / "main" / "mc_lo.result")
    r = mergeAndScale(loadResults(paths), completeness=_diag(cfg))
    assert r["mc_lo"].metadata["completeness"]["status"] == "incomplete"
    # unverified expected coverage (no configs): allowed
    mergeAndScale(loadResults(paths), completeness=_diag())
    # out-of-range provenance: refused
    _write(_sample("mc_lo", "MC", {F_MC[0]: [(0, 10), (30, 40)]}, x_sec=2.0), tmp_path / "main" / "mc_lo.result")
    for policy in (_diag(cfg), _diag()):
        with pytest.raises(CompletenessError, match=r"(?s)Integrity check failed.*mc_lo/s: inconsistent; entry ranges beyond"):
            mergeAndScale(loadResults(paths), completeness=policy)
    # contradictory metadata (result n_events vs dataset definition): refused
    _write(_sample("mc_lo", "MC", {f: _full(f) for f in F_MC}, x_sec=2.0, n_events=51), tmp_path / "main" / "mc_lo.result")
    with pytest.raises(CompletenessError, match="mc_lo/s: inconsistent"):
        mergeAndScale(loadResults(paths), completeness=_diag(cfg))


def test_diagnostic_rejects_overlap_across_replicas_in_mergeAndScale(tmp_path):
    cfg = _config(tmp_path)
    main = _complete_set(tmp_path)
    other = "root://site-c:1094//store/mc/x/f2.root"
    NEV[other] = 20
    extra = _write(_sample("mc_lo", "MC", {other: [(0, 10)]}, x_sec=2.0), tmp_path / "rerun" / "mc_lo.result")
    merged = loadResults(main + [extra])  # physical paths differ: the F1 merge accepts it
    for policy in (_diag(cfg), _diag()):  # with and without expected inputs
        with pytest.raises(CompletenessError, match="mc_lo/s: overlapping"):
            mergeAndScale(loadResults(main + [extra]), completeness=policy)
    with pytest.raises(CompletenessError, match="overlapping"):
        mergeAndScale(merged, completeness=_strict(cfg))


def test_diagnostic_postprocess_rejects_duplicates(tmp_path, monkeypatch):
    from analyzer.postprocessing import running as pp

    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    dup = _write(_sample("data", "Data", {F_DATA[0]: _full(F_DATA[0])}), tmp_path / "copy" / "data.result")

    class Post:
        processors = []
        do_merge_and_scale = True
        drop_sample_pattern = None
        luminosity_override = None
        completeness = _diag(cfg)

        def keepPatterns(self):
            return None

    monkeypatch.setattr(pp, "loadPostprocessor", lambda path: Post())
    with pytest.raises(CompletenessError, match="data/s: overlapping"):
        pp.runPostprocessors("unused.yaml", paths + [dup])


# ---------------------------------------- datacards from several directories
def _mksd():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mksd2", Path(__file__).parents[2] / "scripts/combine/make_split_signal_datacards.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_datacard_inputs_from_several_directories(tmp_path):
    m = _mksd()
    main, patch = tmp_path / "main", tmp_path / "patch"
    for d, names in ((main, ["2stop_1200_2024_splitLSP__signal_T2tt_1200_100.result", "tt_semileptonic_2024__A.result"]),
                     (patch, ["2stop_1200_2024_splitLSP__signal_T2tt_1200_100_1.result", "tt_semileptonic_2024__A_1.result"])):
        d.mkdir()
        for n in names:
            (d / n).write_bytes(b"x")
    # single directory: unchanged behaviour
    assert [p.name for p in m.collect_paths(main, "*.result")] == sorted(x.name for x in main.iterdir())
    both = m.collect_paths([main, patch, main], "*.result")  # a repeated directory adds nothing
    assert len(both) == 4
    (sig,) = m.discover_signals([main, patch], "2stop_*_splitLSP__signal_T2tt_*.result")
    assert sorted(p.parent.name for p in sig["paths"]) == ["main", "patch"]
    inputs = m.input_paths_for_signal(signal=sig, all_inputs=both, backgrounds=["tt_semileptonic_2024"])
    assert sorted((p.parent.name, p.name) for p in inputs) == sorted((p.parent.name, p.name) for p in both)
    import sys
    old = sys.argv
    try:
        sys.argv = ["x", str(main), str(patch)]
        assert m.parse_args().results_dirs == [main, patch]
        sys.argv = ["x", str(main)]
        assert m.parse_args().results_dirs == [main]
    finally:
        sys.argv = old


# --------------------------------------------------------- review fixes
def test_evaluator_paths_like_loadResults(tmp_path, monkeypatch):
    """Globs are expanded and a path given twice is read once (like
    loadResults); a distinct copy of a result is still an overlap."""
    import shutil

    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert _strict(cfg).evaluatePaths(["main/*.result"]).complete
    assert _strict(cfg).evaluatePaths(paths + [paths[0]]).complete
    shutil.copy(paths[0], tmp_path / "copy.result")
    assert not _strict(cfg).evaluatePaths(paths + [str(tmp_path / "copy.result")]).complete


def test_precomputed_evaluation_must_cover_consumed_samples(tmp_path):
    cfg = _config(tmp_path)
    paths = _complete_set(tmp_path)
    data_only = [p for p in paths if p.endswith("data.result")]
    partial = _strict(cfg, require=["data"]).evaluatePaths(data_only)  # complete, but only "data"
    assert partial.complete
    for policy in (_strict(cfg), CompletenessPolicy(mode="diagnostic", analysis_configs=[str(cfg)])):
        with pytest.raises(CompletenessError, match="not covered"):
            mergeAndScale(loadResults(paths), completeness=policy, evaluation=partial)


def _datacard_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mksd", Path(__file__).parents[2] / "scripts/combine/make_split_signal_datacards.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_datacard_options_cannot_omit_required_backgrounds(tmp_path, monkeypatch):
    m = _datacard_script()
    (tmp_path / "res").mkdir()
    monkeypatch.setattr("sys.argv", ["mksd", str(tmp_path / "res"), "--allow-missing-backgrounds"])
    assert m.main() == 2  # strict datacards: the flag is refused before anything is generated
    # default expected-input configurations do not depend on the working directory
    monkeypatch.chdir(tmp_path)
    assert all(Path(c).is_absolute() and Path(c).exists() for c in m.DEFAULT_COMPLETENESS_CONFIGS)
