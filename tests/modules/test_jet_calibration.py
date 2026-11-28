"""Nominal JEC/JER (NominalJetCalibration) against the pinned Summer24
payloads (2026-11-27).  Needs /cvmfs."""

import runpy
from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from analyzer.core.columns import Column
from analyzer.core.era import EraRepo
from analyzer.modules.common.jet_calibration import (
    NominalJetCalibration,
    jec_keys,
    load_corrections,
    match_gen_jets,
    sanitize_jer,
)
from analyzer.utils.structure_tools import flatten
from analyzer.utils.yamlload import loadTemplateYaml

REPO = Path(__file__).parents[2]
_R = EraRepo()
_R.addFromFile(REPO / "analyzer_resources/eras/2024.yaml")
ERA = _R["2024"]
JC = ERA["jet_corrections"]
pytestmark = pytest.mark.skipif(not Path(JC["files"]["AK4"]).exists(), reason="needs /cvmfs")

MC = {"era": ERA, "sample_type": "MC"}
DATA = {"era": ERA, "sample_type": "Data"}
CS = load_corrections(JC["files"]["AK4"])
SMEAR = load_corrections(JC["files"]["smear"], JC["smear_md5"])["JERSmear"]
K_MC, K_DATA = jec_keys(MC, False), jec_keys(DATA, True)
JET = dict(pt=60.0, eta=0.5, phi=0.3, mass=8.0, rawFactor=0.1, area=0.5, jetId=6)


def _jets(rows, **extra_fields):
    counts = np.array([len(e) for e in rows], dtype=np.int64)
    flat = [{**JET, **j} for e in rows for j in e]
    fields = list(JET) + list(extra_fields)
    return ak.zip({f: ak.unflatten(np.array([j.get(f, extra_fields.get(f)) for j in flat],
                                            dtype=np.int32 if f == "jetId" else np.float32), counts)
                   for f in fields})


def _gen(rows):
    counts = np.array([len(e) for e in rows], dtype=np.int64)
    flat = [g for e in rows for g in e]
    return ak.zip({f: ak.unflatten(np.array([g[f] for g in flat], dtype=np.float32), counts)
                   for f in ("pt", "eta", "phi")})


def _calib(jets, gen=None, data=False, rho=20.0, event=12345, run=383323):
    n = len(jets)
    m = NominalJetCalibration(enabled=True)
    return m.calibrate(
        DATA if data else MC, jets, ak.Array(np.full(n, rho, np.float32)),
        ak.Array(np.full(n, event, np.uint64)),
        ak.Array(np.full(n, run, np.uint32)) if data else None,
        None if data else (gen if gen is not None else _gen([[]] * n)), data,
    )


def _ev(corr, **kw):
    return float(corr.evaluate(*(kw[i.name] for i in corr.inputs)))


def f32(x):
    return float(np.float32(x))


def _expect(src, data=False, rho=20.0, event=12345, run=383323, gen_pt=-1.0):
    """Independent reference for one jet (direct correctionlib calls): raw
    recovery, compound JEC at the raw pT, MC resolution / SF at the JEC pT,
    JERSmear (non-positive factors reset to 1), final pt and mass."""
    src = {**JET, **src}
    pt_raw = f32(src["pt"]) * (1 - f32(src["rawFactor"]))
    mass_raw = f32(src["mass"]) * (1 - f32(src["rawFactor"]))
    eta = f32(src["eta"])
    f = _ev(CS.compound[(K_DATA if data else K_MC)["compound"]], JetA=f32(src["area"]), JetEta=eta,
            JetPt=pt_raw, Rho=rho, JetPhi=f32(src["phi"]), run=float(run))
    out = dict(pt_raw=pt_raw, f=f, pt_jec=pt_raw * f, jer=1.0)
    if not data:
        out["res"] = _ev(CS[K_MC["res"]], JetEta=eta, JetPt=out["pt_jec"], Rho=rho)
        out["sf"] = _ev(CS[K_MC["sf"]], JetEta=eta, JetPt=out["pt_jec"])
        jer = _ev(SMEAR, JetPt=out["pt_jec"], JetEta=eta, GenPt=gen_pt, Rho=rho, EventID=event,
                  JER=out["res"], JERSF=out["sf"])
        out["jer"] = 1.0 if jer <= 0 else jer
    out["pt"], out["mass"] = out["pt_jec"] * out["jer"], mass_raw * f * out["jer"]
    return out


# ------------------------------------------------------------- payloads
def test_pinned_payloads_and_signatures():
    assert "/2026-07-16/" in JC["files"]["AK4"]
    assert K_MC["compound"] == "Summer24Prompt24_V5_MC_L1L2L3Res_AK4PFPuppi"
    assert K_DATA["compound"] == "Summer24Prompt24_V5_DATA_L1L2L3Res_AK4PFPuppi"
    assert [i.name for i in CS.compound[K_DATA["compound"]].inputs] == ["JetA", "JetEta", "JetPt", "Rho", "JetPhi", "run"]
    assert [i.name for i in CS[K_MC["res"]].inputs] == ["JetEta", "JetPt", "Rho"]
    assert [i.name for i in CS[K_MC["sf"]].inputs] == ["JetEta", "JetPt"]
    assert [i.name for i in SMEAR.inputs] == ["JetPt", "JetEta", "GenPt", "Rho", "EventID", "JER", "JERSF"]
    assert SMEAR.version == 1


def test_load_errors_are_explicit(tmp_path):
    with pytest.raises(Exception):
        load_corrections("/nonexistent/jet_jerc.json.gz")
    with pytest.raises(RuntimeError, match="md5"):
        _md5_mismatch(tmp_path)
    with pytest.raises(Exception):
        CS["Summer24Prompt24_V2_MC_L2Relative_AK4PFPuppi"]


def _md5_mismatch(tmp_path):
    import shutil
    p = tmp_path / "jer_smear.json.gz"
    shutil.copy(JC["files"]["smear"], p)
    load_corrections(str(p), "0" * 32)


# ------------------------------------------------------------------ JEC
def test_raw_recovery_and_direct_correctionlib_mc():
    srcs = [dict(), dict(pt=25.0, eta=-2.8, phi=-2.0, mass=3.0, rawFactor=-0.05, area=0.48)]
    out = _calib(_jets([srcs]))
    for j, src in zip(ak.to_list(out[0]), srcs):
        e = _expect(src)
        assert j["pt_raw"] == pytest.approx(e["pt_raw"], rel=1e-12)
        assert j["pt"] == pytest.approx(e["pt"], rel=1e-12) and j["mass"] == pytest.approx(e["mass"], rel=1e-12)
        # fields preserved
        assert j["jetId"] == 6 and np.isclose(j["eta"], f32({**JET, **src}["eta"]))


def test_compound_equals_sequential_and_l1_is_unity():
    for keys, run in ((K_MC, None), (K_DATA, 383323.0)):
        tag = keys["compound"].replace("L1L2L3Res", "{}")
        for pt_raw, eta, phi in [(30.0, 0.5, 0.3), (200.0, -2.7, 3.0), (15.0, 4.0, -1.0)]:
            kw = dict(JetA=0.5, JetEta=eta, JetPt=pt_raw, Rho=25.0, JetPhi=phi, run=run)
            pt = pt_raw
            for lvl in ("L1FastJet", "L2Relative", "L3Absolute", "L2L3Residual"):
                f = _ev(CS[tag.format(lvl)], **{**kw, "JetPt": pt})
                if lvl in ("L1FastJet", "L3Absolute"):
                    assert f == 1.0  # PUPPI: unity in these payloads
                if lvl == "L2L3Residual" and run is None:
                    assert f == 1.0  # MC chain has no residual effect
                pt *= f
            assert np.isclose(pt / pt_raw, _ev(CS.compound[keys["compound"]], **kw), rtol=1e-12)


def test_data_residual_is_run_dependent_with_interval_boundaries():
    edges = [378971, 380253, 380948, 381944, 382298, 383247, 383780, 384933, 385814, 386409, 387122]
    res = CS["Summer24Prompt24_V5_DATA_L2L3Residual_AK4PFPuppi"]
    vals = [_ev(res, run=float(r), JetEta=2.0, JetPt=40.0) for r in edges[:-1]]
    assert len(set(np.round(vals, 10))) > 1  # residuals differ between intervals
    for lo, hi in zip(edges[1:-1], edges[2:]):
        a = _ev(res, run=float(lo - 1), JetEta=2.0, JetPt=40.0)
        b = _ev(res, run=float(lo), JetEta=2.0, JetPt=40.0)
        assert b == _ev(res, run=float(hi - 1), JetEta=2.0, JetPt=40.0)  # constant within
        assert a == _ev(res, run=float(lo - 2), JetEta=2.0, JetPt=40.0)
    jets = _jets([[dict()]])
    o1 = ak.to_list(_calib(jets, data=True, run=380252)[0])[0]
    o2 = ak.to_list(_calib(jets, data=True, run=380253)[0])[0]
    assert o1["pt"] != o2["pt"]
    assert o2["pt"] == pytest.approx(_expect({}, data=True, run=380253)["pt"], rel=1e-12)
    with pytest.raises(Exception):
        _calib(jets, data=True, run=387122)  # outside the residual intervals: error
    with pytest.raises(Exception):
        _calib(jets, data=True, run=378970)


def test_data_is_not_smeared():
    srcs = [dict(), dict(pt=300.0)]
    out = ak.to_list(_calib(_jets([srcs]), data=True)[0])
    for j, src in zip(out, srcs):
        e = _expect(src, data=True)
        assert j["pt"] == pytest.approx(e["pt_jec"], rel=1e-12)  # JEC only
        assert j["mass"] == pytest.approx(e["mass"], rel=1e-12)


def test_phi_rounding_is_clamped_and_malformed_inputs_are_nan():
    out = ak.to_list(_calib(_jets([[dict(phi=3.1416016), dict(phi=3.14159),
                                    dict(eta=5.3), dict(eta=np.nan), dict(rawFactor=1.0)]]))[0])
    edge = _ev(CS.compound[K_MC["compound"]], JetA=f32(0.5), JetEta=f32(0.5), JetPt=f32(60.0) * (1 - f32(0.1)),
               Rho=20.0, JetPhi=np.nextafter(3.1416, -np.inf))
    data = ak.to_list(_calib(_jets([[dict(phi=3.1416016), dict(phi=3.14159)]]), data=True)[0])
    assert np.isclose(data[0]["pt"] / data[0]["pt_raw"], data[1]["pt"] / data[1]["pt_raw"])
    assert edge != 1.0 and np.isfinite(out[0]["pt"]) and np.isfinite(out[1]["pt"])  # clamped into the edge bin
    for j in out[2:]:
        assert np.isnan(j["pt"])  # rejected later by the bad-jet veto safeguard


def test_empty_collections():
    out = _calib(_jets([[], []]))
    assert ak.to_list(ak.num(out.pt)) == [0, 0]
    assert "pt_raw" in out.fields
    out = _calib(_jets([[], []]), data=True)
    assert ak.to_list(ak.num(out.pt)) == [0, 0]


# ------------------------------------------------------------------ JER
def test_resolution_and_sf_evaluated_at_jec_pt_and_mass_scaled_consistently():
    src = dict(pt=80.0, eta=1.2)
    j = ak.to_list(_calib(_jets([[src]]))[0])[0]
    e = _expect(src)  # resolution and SF at pt_jec, unmatched JERSmear
    assert e["jer"] != 1.0
    assert j["pt"] == pytest.approx(e["pt"], rel=1e-12) and j["mass"] == pytest.approx(e["mass"], rel=1e-12)
    assert np.isclose(j["mass"] / j["pt"], f32(8.0) / f32(80.0), rtol=1e-6)


def _match(gen, src=None):
    e = _expect(src or {})
    jets = ak.zip({"pt": [[e["pt_jec"]]] * len(gen), "eta": [[f32(0.5)]] * len(gen), "phi": [[f32(0.3)]] * len(gen)})
    return ak.to_list(match_gen_jets(jets, gen, ak.Array([[e["res"]]] * len(gen))))


def test_generator_matching_conditions():
    e = _expect({})
    pt_jec, tol = e["pt_jec"], 3 * e["res"] * e["pt_jec"]
    gen = _gen([
        [dict(pt=pt_jec, eta=0.5, phi=0.3 + 0.19)],                     # dR 0.19: match
        [dict(pt=pt_jec, eta=0.5, phi=0.3 + 0.21)],                     # dR 0.21: no
        [dict(pt=pt_jec + 1.01 * tol, eta=0.5, phi=0.3)],               # dpt too large: no
        [dict(pt=pt_jec, eta=0.5, phi=0.4), dict(pt=pt_jec, eta=0.5, phi=0.35)],  # closest dR
        [],                                                             # no gen jets
    ])
    assert [o[0] for o in _match(gen)] == [0, -1, -1, 1, -1]
    # end to end: the matched gen pT enters JERSmear, unmatched jets use GenPt = -1
    out = ak.to_list(_calib(_jets([[dict()]] * 5), gen))
    gpt = [float(np.float32(pt_jec)), None, None, float(np.float32(pt_jec)), None]
    for o, g in zip(out, gpt):
        assert o[0]["pt"] == pytest.approx(_expect({}, gen_pt=-1.0 if g is None else g)["pt"], rel=1e-9)


def test_stale_genjetidx_is_not_used():
    # Jet_genJetIdx (PAT match, dR < 0.4) pointing at a gen jet that fails the
    # JERC conditions does not create a match; -1 never selects the last jet.
    jets = _jets([[dict(genJetIdx=0)], [dict(genJetIdx=-1)]], genJetIdx=0)
    gen = _gen([[dict(pt=60.0, eta=0.5, phi=0.65)], [dict(pt=10.0, eta=3.0, phi=0.3)]])
    assert [o[0] for o in _match(gen)] == [-1, -1]
    for o in ak.to_list(_calib(jets, gen)):
        assert o[0]["pt"] == pytest.approx(_expect({})["pt"], rel=1e-12)  # unmatched smearing


def test_matched_and_unmatched_smearing_against_direct_evaluation():
    jets = _jets([[dict()], [dict()]])
    base = _expect({}, event=777)
    gen_pt = float(np.float32(base["pt_jec"] * 0.97))
    gen = _gen([[dict(pt=gen_pt, eta=0.5, phi=0.3)], []])
    out = ak.to_list(_calib(jets, gen, event=777))
    m, u = out[0][0], out[1][0]
    hybrid = 1 + (base["sf"] - 1) * (base["pt_jec"] - gen_pt) / base["pt_jec"]
    assert m["pt"] == pytest.approx(base["pt_jec"] * hybrid, rel=1e-9)  # matched: scaling
    assert u["pt"] == pytest.approx(base["pt"], rel=1e-12)  # unmatched: stochastic, GenPt = -1


def test_sf_below_unity_and_nonpositive_factors():
    # Unmatched with SF < 1: sqrt(max(SF^2 - 1, 0)) = 0 -> factor 1.
    assert _ev(SMEAR, JetPt=50.0, JetEta=0.1, GenPt=-1.0, Rho=10.0, EventID=1, JER=0.1, JERSF=0.95) == 1.0
    f, n_reset, n_bad = sanitize_jer(np.array([-0.4, 0.0, 0.8, np.nan, np.inf]))
    assert list(f[:3]) == [1.0, 1.0, 0.8] and np.isnan(f[3]) and np.isinf(f[4])
    assert (n_reset, n_bad) == (2, 2)
    # Large stochastic downward fluctuations can give non-positive factors.
    vals = [_ev(SMEAR, JetPt=20.0, JetEta=0.1, GenPt=-1.0, Rho=10.0, EventID=e, JER=0.6, JERSF=2.5)
            for e in range(2000)]
    assert min(vals) <= 0  # the case the safeguard exists for


def test_reproducible_across_chunks_and_order():
    rng = np.random.default_rng(3)
    rows = [[dict(pt=float(rng.uniform(20, 300)), eta=float(rng.uniform(-4.5, 4.5)),
                  phi=float(rng.uniform(-3, 3)))] for _ in range(40)]
    events = np.arange(1000, 1040, dtype=np.uint64)

    def run(rs, evs):
        jets = _jets(rs)
        m = NominalJetCalibration(enabled=True)
        return ak.to_list(m.calibrate(MC, jets, ak.Array(np.full(len(rs), 30.0, np.float32)),
                                      ak.Array(evs), None, _gen([[]] * len(rs)), False).pt)

    whole = run(rows, events)
    chunks = run(rows[:13], events[:13]) + run(rows[13:], events[13:])
    rev = run(rows[::-1], events[::-1])[::-1]
    assert whole == chunks == rev
    assert run(rows, events + 1) != whole  # EventID is a real entropy input


# ------------------------------------------------------ module behaviour
class _Cols(dict):
    def __init__(self, data, metadata):
        super().__init__(data)
        self.metadata = metadata


def test_disabled_is_a_no_op_and_fastsim_is_unchanged():
    jets = _jets([[dict(), dict(pt=20.0)]])
    m = NominalJetCalibration(enabled=False)
    cols = _Cols({Column("Jet"): jets}, MC)
    out, _ = m.run(cols, None)
    assert out[Column("Jet")] is jets
    assert m.inputs(MC) == [Column("Jet")]
    fs = ak.with_field(jets, jets.pt * 1.1, "pt_unrefined")
    cols = _Cols({Column("Jet"): fs}, MC)
    out, _ = NominalJetCalibration(enabled=True, fastsim=True).run(cols, None)
    assert out[Column("Jet")] is fs
    with pytest.raises(RuntimeError, match="fastsim=False"):
        NominalJetCalibration(enabled=True).run(_Cols({Column("Jet"): fs}, MC), None)
    with pytest.raises(RuntimeError, match="fastsim=True"):
        NominalJetCalibration(enabled=True, fastsim=True).run(_Cols({Column("Jet"): jets}, MC), None)


def test_threshold_migration_and_ordering_use_calibrated_pt():
    from analyzer.modules.common.hadronic_susy import leading_jet

    # Two jets whose calibrated order differs from the stored order is possible;
    # consumers sort by the (calibrated) pt and the array order is unchanged.
    jets = _jets([[dict(pt=31.0, rawFactor=0.3, eta=0.1), dict(pt=30.5, rawFactor=-0.05, eta=2.0)]])
    out = _calib(jets)
    assert ak.to_list(out.pt_raw)[0] == pytest.approx([f32(31.0) * (1 - f32(0.3)), f32(30.5) * (1 - f32(-0.05))])
    lead = leading_jet(out)
    assert lead.pt[0] == max(ak.to_list(out.pt)[0])
    assert ak.to_list(out.jetId)[0] == [6, 6]


def test_production_calibration_is_enabled_everywhere():
    found = 0
    for path in sorted((REPO / "configurations/production/hadronic_susy").glob("*.yaml")):
        for name, pipe in loadTemplateYaml(path).get("analyzer", {}).items():
            if name == "default_run_builder":
                continue
            items = [x for x in flatten(pipe) if isinstance(x, dict)]
            (cal,) = [x for x in items if x.get("module_name") == "NominalJetCalibration"]
            assert cal["enabled"] is True, path.name  # with Type-1 MET (2026-11-27)
            assert cal.get("fastsim", False) is (path.name == "split_signals.yaml")
            mods = [x.get("module_name") for x in items]
            assert mods.index("NominalJetCalibration") < mods.index("JetID")
            found += 1
    assert found == 7
    diag = runpy.run_path(str(REPO / "configurations/diagnostics/run3_2024_cr_diagnostics.py"))
    for name, pipe in diag["ANALYSIS"]["analyzer"].items():
        if name != "default_run_builder":
            (cal,) = [x for x in flatten(pipe) if isinstance(x, dict) and x.get("module_name") == "NominalJetCalibration"]
            assert cal["enabled"] is True
