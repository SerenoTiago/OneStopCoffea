"""Nominal Type-1 PUPPI MET (Type1PuppiMET) with the Summer24 V5 JEC and its
integration with NominalJetCalibration (2026-11-27).  Needs /cvmfs."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import awkward as ak
import numpy as np
import pytest

from analyzer.core.columns import Column
from analyzer.core.era import EraRepo
from analyzer.modules.common.hadronic_susy import MuonJetFilter, PFCaloMETRatioFilter, TransverseMass
from analyzer.modules.common.iso_tracks import IsoTrackMaker
from analyzer.modules.common.jet_calibration import (
    NominalJetCalibration,
    jec_keys,
    load_corrections,
    smear_event_id,
)
from analyzer.modules.common.type1_met import (
    FiniteMETFilter,
    Type1PuppiMET,
    type1_jet_terms,
    type1_met,
    wrap_phi,
)
from analyzer.utils.structure_tools import flatten
from analyzer.utils.yamlload import loadTemplateYaml

REPO = Path(__file__).parents[2]
PRODUCTION = REPO / "configurations/production/hadronic_susy"
_R = EraRepo()
_R.addFromFile(REPO / "analyzer_resources/eras/2024.yaml")
ERA = _R["2024"]
JC = ERA["jet_corrections"]
pytestmark = pytest.mark.skipif(not Path(JC["files"]["AK4"]).exists(), reason="needs /cvmfs")

MC = {"era": ERA, "sample_type": "MC"}
DATA = {"era": ERA, "sample_type": "Data"}
CS = load_corrections(JC["files"]["AK4"])
K_MC, K_DATA = jec_keys(MC, False), jec_keys(DATA, True)
RHO = 20.0

JET = dict(pt=60.0, eta=0.5, phi=0.3, mass=8.0, rawFactor=0.1, area=0.5, jetId=6, chEmEF=0.1,
           neEmEF=0.2, muEF=0.0, muonSubtrFactor=0.0, muonSubtrDeltaEta=0.0, muonSubtrDeltaPhi=0.0)
LOWPT = dict(rawPt=12.0, rawMass=2.0, eta=1.0, phi=-1.0, area=0.5, EmEF=0.2, muonSubtrFactor=0.0,
             muonSubtrDeltaEta=0.0, muonSubtrDeltaPhi=0.0)


def _coll(rows, base, dtype=np.float32):
    counts = np.array([len(e) for e in rows], dtype=np.int64)
    flat = [{**base, **j} for e in rows for j in e]
    return ak.zip({f: ak.unflatten(np.array([j[f] for j in flat],
                                            dtype=np.int32 if f == "jetId" else dtype), counts)
                   for f in base})


def _record(pt, phi, **extra):
    """MET record with coffea's NanoAOD MissingET behaviour (as in NanoEvents)."""
    from coffea.nanoevents.methods import nanoaod

    return ak.zip({"pt": np.asarray(pt, np.float32), "phi": np.asarray(phi, np.float32),
                   **{k: np.asarray(v, np.float32) for k, v in extra.items()}},
                  with_name="MissingET", behavior=nanoaod.behavior)


class _Cols(dict):
    """Minimal TrackedColumns stand-in resolving nested columns."""

    def __init__(self, data, metadata):
        super().__init__(data)
        self.metadata = metadata
        self.pipeline_data = {}

    def __getitem__(self, column):
        column = Column(column)
        if dict.__contains__(self, column):
            return dict.__getitem__(self, column)
        for k in list(self.keys()):
            if column.fields[: len(k.fields)] == k.fields:
                return Column(column.fields[len(k.fields):]).extract(dict.__getitem__(self, k))
        raise KeyError(column)


def _cols(jets, low, raw=(50.0, 0.0), met=(55.0, 0.1), data=False, run=383323, event=12345, gen=None):
    n = len(jets)
    raw_pt, raw_phi = np.broadcast_to(np.asarray(raw[0], np.float32), (n,)), np.broadcast_to(np.asarray(raw[1], np.float32), (n,))
    d = {
        Column("Jet"): jets,
        Column("CorrT1METJet"): low,
        Column("RawPuppiMET"): _record(raw_pt, raw_phi),
        Column("PuppiMET"): _record(np.full(n, met[0]), np.full(n, met[1]), sumEt=np.full(n, 500.0)),
        Column("PFMET"): _record(np.full(n, 60.0), np.full(n, 0.2)),
        Column("CaloMET"): _record(np.full(n, 58.0), np.full(n, 0.25)),
        Column(JC["rho_col"]): ak.Array(np.full(n, RHO, np.float32)),
        Column("event"): ak.Array(np.full(n, event, np.uint64)),
    }
    if data:
        d[Column("run")] = ak.Array(np.full(n, run, np.uint32))
    else:
        d[Column("GenJet")] = gen if gen is not None else _coll([[]] * n, dict(pt=0.0, eta=0.0, phi=0.0))
    return _Cols(d, DATA if data else MC)


def _run(cols, e1=True, fastsim=False):
    NominalJetCalibration(enabled=e1, fastsim=fastsim).run(cols, None)
    Type1PuppiMET().run(cols, None)
    return cols


def _terms(**kw):
    """Per-jet Type-1 terms (scalars) of one jet from ``type1_jet_terms``."""
    base = dict(pt_raw=[30.0], eta=[0.5], phi=[0.3], area=[0.5], rho=[RHO], em_fraction=[0.3],
                muon_subtr_factor=[0.0], muon_subtr_dphi=[0.0])
    base.update({k: [v] for k, v in kw.items()})
    t, bad = type1_jet_terms(CS, K_MC, **{k: np.array(v, np.float64) for k, v in base.items()})
    return {k: v[0] for k, v in t.items()}, bad[0]


def _ev(corr, **kw):
    return float(corr.evaluate(*(kw[i.name] for i in corr.inputs)))


def f32(x):
    return float(np.float32(x))


def _expect(pt_raw, eta, phi, area, f, dphi, em, data=False, run=383323.0, evaluate_at=None):
    """Independent per-jet Type-1 term with direct correctionlib calls."""
    keys = K_DATA if data else K_MC
    pt_nomu = pt_raw * (1 - f)
    kw = dict(JetA=area, JetEta=eta, JetPt=pt_nomu if evaluate_at is None else evaluate_at,
              Rho=RHO, JetPhi=float(np.clip(phi, -3.1416, np.nextafter(3.1416, -np.inf))), run=run)
    c, c1 = _ev(CS.compound[keys["compound"]], **kw), _ev(CS[keys["L1"]], **kw)
    pc = c * pt_nomu
    passed = pc > 15 and abs(eta) < 5.2 and em <= 0.9
    return (pc - c1 * pt_nomu) if passed else 0.0, float(wrap_phi(phi + dphi)), pc


def _met_xy(cols):
    m = cols[Column("PuppiMET")]
    pt, phi = np.asarray(m.pt, np.float64), np.asarray(m.phi, np.float64)
    return pt * np.cos(phi), pt * np.sin(phi)


# ---------------------------------------------------------- Type-1 inputs
def test_raw_recovery_uses_the_original_nanoaod_jet_not_the_calibrated_pt():
    jets = _coll([[dict(pt=80.0, rawFactor=0.2)]], JET)
    cols = _run(_cols(jets, _coll([[]], LOWPT), raw=(50.0, 0.0)))
    j = ak.to_list(cols[Column("Jet")])[0][0]
    pt_raw = f32(80.0) * (1 - f32(0.2))
    assert j["pt_raw"] == pytest.approx(pt_raw, rel=1e-12)
    d, phi, pc = _expect(pt_raw, f32(0.5), f32(0.3), f32(0.5), 0.0, 0.0, f32(0.1) + f32(0.2))
    assert j["pt"] != pytest.approx(pc)  # JER-smeared ordinary jet (MC) ...
    x, y = _met_xy(cols)  # ... but the Type-1 term is JEC only
    assert x[0] == pytest.approx(f32(50.0) - d * np.cos(phi), abs=1e-9)
    assert y[0] == pytest.approx(-d * np.sin(phi), abs=1e-9)


def test_corrt1metjet_uses_its_stored_raw_pt_and_both_collections_are_summed():
    jets = _coll([[dict()]], JET)
    low = _coll([[dict(rawPt=14.0, eta=2.5, phi=-2.0, EmEF=0.1)]], LOWPT)
    cols = _run(_cols(jets, low, raw=(40.0, 1.0)))
    d_low, phi_low, pc_low = _expect(f32(14.0), f32(2.5), f32(-2.0), f32(0.5), 0.0, 0.0, f32(0.1))
    assert pc_low > 15 and d_low != 0  # migrates above the Type-1 threshold after JEC
    d_jet, phi_jet, _ = _expect(f32(60.0) * (1 - f32(0.1)), f32(0.5), f32(0.3), f32(0.5), 0.0, 0.0, f32(0.1) + f32(0.2))
    mx = f32(40.0) * np.cos(f32(1.0)) - d_jet * np.cos(phi_jet) - d_low * np.cos(phi_low)
    my = f32(40.0) * np.sin(f32(1.0)) - d_jet * np.sin(phi_jet) - d_low * np.sin(phi_low)
    x, y = _met_xy(cols)
    assert x[0] == pytest.approx(mx, abs=1e-9) and y[0] == pytest.approx(my, abs=1e-9)
    # each object enters exactly once: removing the low-pT jet removes only its term
    cols2 = _run(_cols(_coll([[dict()]], JET), _coll([[]], LOWPT), raw=(40.0, 1.0)))
    x2, y2 = _met_xy(cols2)
    assert x2[0] - x[0] == pytest.approx(d_low * np.cos(phi_low), abs=1e-9)
    assert y2[0] - y[0] == pytest.approx(d_low * np.sin(phi_low), abs=1e-9)


def test_muon_subtraction_uses_the_full_jet_factor():
    cols = _cols(_coll([[dict(pt=40.0, rawFactor=0.1, muonSubtrFactor=0.4, eta=2.8)]], JET), _coll([[]], LOWPT),
                 raw=(50.0, 0.0))
    pt_raw = f32(40.0) * (1 - f32(0.1))
    pt_nomu = pt_raw * (1 - f32(0.4))
    kw = dict(JetA=f32(0.5), JetEta=f32(2.8), Rho=RHO, JetPhi=f32(0.3))
    c_nomu = _ev(CS.compound[K_MC["compound"]], JetPt=pt_nomu, **kw)
    c_full = _ev(CS.compound[K_MC["compound"]], JetPt=pt_raw, **kw)
    assert c_nomu != pytest.approx(c_full, rel=1e-4)  # the evaluation point matters
    # CMSSW production convention: the full jet's factors on the mu-sub raw pT
    t, _ = _terms(pt_raw=pt_raw, eta=f32(2.8), muon_subtr_factor=f32(0.4))
    assert t["type1PtRawNoMu"] == pytest.approx(pt_nomu, rel=1e-12)
    assert t["type1JecFactor"] == pytest.approx(c_full, rel=1e-12)
    assert t["type1PtCorr"] == pytest.approx(c_full * pt_nomu, rel=1e-12)
    d, phi, _ = _expect(pt_raw, f32(2.8), f32(0.3), f32(0.5), f32(0.4), 0.0, f32(0.1) + f32(0.2), evaluate_at=pt_raw)
    x, y = _met_xy(_run(cols))
    assert x[0] == pytest.approx(f32(50.0) - d * np.cos(phi), abs=1e-9)
    assert y[0] == pytest.approx(-d * np.sin(phi), abs=1e-9)


def test_muon_subtracted_azimuth_is_used_and_wrapped():
    t0, _ = _terms(pt_raw=54.0, phi=f32(3.0), muon_subtr_dphi=f32(0.5))
    t1, _ = _terms(pt_raw=54.0, phi=f32(-3.1), muon_subtr_dphi=f32(-6.2))
    assert t0["type1PhiNoMu"] == pytest.approx(f32(3.0) + f32(0.5) - 2 * np.pi, abs=1e-6)
    assert t1["type1PhiNoMu"] == pytest.approx(f32(-3.1) + f32(-6.2) + 2 * np.pi, abs=1e-6)
    assert all(-np.pi <= t["type1PhiNoMu"] <= np.pi for t in (t0, t1))
    # NanoAOD phi rounding beyond pi: valid, JEC from the edge bin (E1 clamp)
    t2, bad = _terms(pt_raw=f32(60.0) * (1 - f32(0.1)), phi=f32(3.1416016))
    edge = _ev(CS.compound[K_MC["compound"]], JetA=f32(0.5), JetEta=f32(0.5), JetPt=f32(60.0) * (1 - f32(0.1)),
               Rho=RHO, JetPhi=np.nextafter(3.1416, -np.inf))
    assert not bad and t2["type1JecFactor"] == pytest.approx(edge, rel=1e-12) and edge != 1.0
    # MET points opposite to the correction, along the muon-subtracted azimuth
    cols = _run(_cols(_coll([[dict(phi=3.0, muonSubtrDeltaPhi=0.5)]], JET), _coll([[]], LOWPT), raw=(0.0, 0.0)))
    d, phi_nomu, _ = _expect(f32(60.0) * (1 - f32(0.1)), f32(0.5), f32(3.0), f32(0.5), 0.0, f32(0.5), f32(0.3))
    pt, phi = (np.asarray(cols[Column("PuppiMET")][k]) for k in ("pt", "phi"))
    assert pt[0] == pytest.approx(d, rel=1e-9)
    assert phi[0] == pytest.approx(wrap_phi(phi_nomu + np.pi), abs=1e-9)


def test_data_residual_is_run_dependent_and_bounded():
    a = _run(_cols(_coll([[dict()]], JET), _coll([[]], LOWPT), data=True, run=380252))
    b = _run(_cols(_coll([[dict()]], JET), _coll([[]], LOWPT), data=True, run=380253))
    assert float(a[Column("PuppiMET")].pt[0]) != float(b[Column("PuppiMET")].pt[0])
    pt_raw = f32(60.0) * (1 - f32(0.1))
    d, phi, _ = _expect(pt_raw, f32(0.5), f32(0.3), f32(0.5), 0.0, 0.0, f32(0.3), data=True, run=380253.0)
    x, y = _met_xy(b)
    assert x[0] == pytest.approx(f32(50.0) - d * np.cos(phi), abs=1e-9)
    assert y[0] == pytest.approx(-d * np.sin(phi), abs=1e-9)
    c = _ev(CS.compound[K_DATA["compound"]], JetA=f32(0.5), JetEta=f32(0.5), JetPt=pt_raw, Rho=RHO,
            JetPhi=f32(0.3), run=380253.0)
    assert float(b[Column("Jet")].pt[0][0]) == pytest.approx(pt_raw * c, rel=1e-12)  # data: no JER
    with pytest.raises(Exception):
        _run(_cols(_coll([[dict()]], JET), _coll([[]], LOWPT), data=True, run=387122))


def test_selection_boundaries():
    terms = _terms
    # pT threshold on the corrected muon-subtracted pT, strict (scan across it)
    scan = [terms(pt_raw=x)[0] for x in np.linspace(8.0, 16.0, 801)]
    assert any(t["type1Pass"] for t in scan) and not all(t["type1Pass"] for t in scan)
    for t in scan:
        assert t["type1Pass"] == (t["type1PtCorr"] > 15)
        assert (t["type1DeltaPt"] == 0.0) == (not t["type1Pass"])
    t, _ = terms(muon_subtr_factor=0.6)  # 30 GeV raw jet, 12 GeV after muon subtraction
    assert not t["type1Pass"]
    # EM fraction: skipped only if > 0.9 (CMSSW)
    assert terms(em_fraction=0.9)[0]["type1Pass"] and not terms(em_fraction=0.9001)[0]["type1Pass"]
    # eta: payload range ends at 5.191 (factor 1 -> zero correction); |eta| < 5.2
    t, bad = terms(eta=5.195, pt_raw=40.0)
    assert not bad and t["type1JecFactor"] == 1.0 and t["type1DeltaPt"] == 0.0
    assert terms(eta=5.19, pt_raw=40.0)[0]["type1DeltaPt"] > 0
    assert not terms(eta=5.2, pt_raw=40.0)[0]["type1Pass"]
    assert not terms(eta=-6.0, pt_raw=40.0)[0]["type1Pass"]


def test_l1_offset_is_subtracted_generally():
    class Corr:
        def __init__(self, value):
            self.inputs, self.name, self.value = [SimpleNamespace(name="JetPt")], "fake", value

        def evaluate(self, pt):
            return np.full(len(pt), self.value)

    class Cset:
        compound = {"C": Corr(1.3)}

        def __getitem__(self, key):
            return Corr(0.9)

    t, _ = type1_jet_terms(Cset(), {"compound": "C", "L1": "L"}, pt_raw=np.array([40.0]), eta=np.array([0.0]),
                           phi=np.array([0.0]), area=np.array([0.5]), rho=np.array([RHO]),
                           em_fraction=np.array([0.0]), muon_subtr_factor=np.array([0.25]),
                           muon_subtr_dphi=np.array([0.0]))
    assert t["type1PtL1"][0] == pytest.approx(0.9 * 30.0)
    assert t["type1DeltaPt"][0] == pytest.approx((1.3 - 0.9) * 30.0)


def test_empty_zero_momentum_and_malformed_inputs():
    # empty collections: MET = raw MET (float64 of the stored float32 values)
    cols = _run(_cols(_coll([[]], JET), _coll([[]], LOWPT), raw=(42.0, -1.2)))
    m = cols[Column("PuppiMET")]
    assert float(m.pt[0]) == pytest.approx(f32(42.0), abs=1e-12) and float(m.phi[0]) == pytest.approx(f32(-1.2), abs=1e-12)
    # zero hadronic momentum (all muons): no contribution, no NaN
    cols = _run(_cols(_coll([[dict(muonSubtrFactor=1.0)]], JET), _coll([[dict(muonSubtrFactor=1.0, rawPt=20.0)]], LOWPT), raw=(42.0, -1.2)))
    assert float(cols[Column("PuppiMET")].pt[0]) == pytest.approx(f32(42.0), abs=1e-12)
    assert _terms(muon_subtr_factor=1.0)[0]["type1DeltaPt"] == 0.0
    # malformed: muonSubtrFactor > 1, NaN eta / dphi in the low-pT collection, inf raw MET
    for jets, low, raw in [
        ([[dict(muonSubtrFactor=1.5)]], [[]], (42.0, 0.0)),
        ([[]], [[dict(eta=np.nan)]], (42.0, 0.0)),
        ([[]], [[dict(muonSubtrDeltaPhi=np.inf)]], (42.0, 0.0)),
        ([[]], [[]], (np.inf, 0.0)),
    ]:
        cols = _run(_cols(_coll(jets, JET), _coll(low, LOWPT), raw=raw))
        assert np.isnan(float(cols[Column("PuppiMET")].pt[0]))
        FiniteMETFilter().run(cols, None)
        assert ak.to_list(cols[Column(("Selection", "finite_met"))]) == [False]
    # missing branch: explicit failure
    low = ak.without_field(_coll([[dict()]], LOWPT), "EmEF")
    with pytest.raises(Exception, match="EmEF"):
        _run(_cols(_coll([[dict()]], JET), low))


def test_finite_met_filter():
    met = _record([50.0, np.nan, np.inf, 30.0], [0.0, 0.0, 0.0, np.nan])
    cols = _Cols({Column("PuppiMET"): met}, MC)
    FiniteMETFilter(selection_name="finite_puppi_met").run(cols, None)
    assert ak.to_list(cols[Column(("Selection", "finite_puppi_met"))]) == [True, False, False, False]
    assert FiniteMETFilter().inputs(MC) == [Column("PuppiMET")]


# ------------------------------------------------------- MET vector math
def test_type1_met_vector_sign_sum_and_analytic_cases():
    # one correction of 10 GeV along +x on zero raw MET: MET = 10 GeV along -x
    pt, phi = type1_met([0.0], [0.0], [ak.Array([[10.0]])], [ak.Array([[0.0]])])
    assert pt[0] == pytest.approx(10.0) and abs(phi[0]) == pytest.approx(np.pi)
    # raw MET (30, 0) plus jet corrections 10 along +y and 5 along -x
    pt, phi = type1_met([30.0], [0.0], [ak.Array([[10.0]]), ak.Array([[5.0]])],
                        [ak.Array([[np.pi / 2]]), ak.Array([[np.pi]])])
    assert pt[0] == pytest.approx(np.hypot(35.0, -10.0)) and phi[0] == pytest.approx(np.arctan2(-10.0, 35.0))
    # zero corrections leave raw MET unchanged; finite outputs
    pt, phi = type1_met([25.0, 3.0], [1.0, -2.0], [ak.Array([[0.0, 0.0], []])], [ak.Array([[0.3, 2.0], []])])
    assert list(pt) == pytest.approx([25.0, 3.0]) and list(phi) == pytest.approx([1.0, -2.0])
    assert np.all(np.isfinite(pt)) and np.all(np.isfinite(phi))


def test_original_met_inputs_are_preserved():
    cols = _cols(_coll([[dict()]], JET), _coll([[dict()]], LOWPT), raw=(50.0, 0.0), met=(55.0, 0.1))
    raw_before, low_before = cols[Column("RawPuppiMET")], cols[Column("CorrT1METJet")]
    jet_fields = set(cols[Column("Jet")].fields)
    _run(cols)
    m = cols[Column("PuppiMET")]
    assert float(m.pt_nano[0]) == f32(55.0) and float(m.phi_nano[0]) == f32(0.1)
    assert ak.parameters(m)["__record__"] == "MissingET"  # behaviour restored
    assert float(m.px[0]) == pytest.approx(float(m.pt[0]) * np.cos(float(m.phi[0])))
    assert float(m.sumEt[0]) == f32(500.0)
    assert cols[Column("RawPuppiMET")] is raw_before
    assert float(cols[Column("PFMET")].pt[0]) == f32(60.0) and float(cols[Column("CaloMET")].pt[0]) == f32(58.0)
    # only the MET is written: no per-jet Type-1 fields on either collection
    assert cols[Column("CorrT1METJet")] is low_before
    assert set(cols[Column("Jet")].fields) == jet_fields | {"pt_raw"}
    for meta in (MC, DATA):
        assert Type1PuppiMET().outputs(meta) == [Column("PuppiMET")]


# ----------------------------------------------------- module consistency
def test_inconsistent_calibration_and_met_fail_explicitly():
    mk = lambda: _cols(_coll([[dict()]], JET), _coll([[]], LOWPT))  # noqa: E731
    cols = mk()
    NominalJetCalibration(enabled=True).run(cols, None)  # Type-1 module missing:
    with pytest.raises(Exception):
        cols[Column("PuppiMET.pt")]  # the stored Type-1 MET is no longer available
    cols = _run(mk())
    with pytest.raises(RuntimeError, match="applied twice"):
        Type1PuppiMET().run(cols, None)  # recalibrated jets, MET already recomputed
    cols = mk()
    Type1PuppiMET().run(cols, None)  # before the calibration: pass-through ...
    NominalJetCalibration(enabled=True).run(cols, None)
    with pytest.raises(Exception):
        cols[Column("PuppiMET.pt")]  # ... so the MET is left superseded, never stale
    cols = mk()
    cols[Column("PuppiMET")] = ak.zip({"pt_nano": cols[Column("PuppiMET")].pt})  # superseded, jets not recalibrated
    with pytest.raises(RuntimeError, match="out of order"):
        Type1PuppiMET().run(cols, None)


def test_disabled_reproduces_the_stored_inputs():
    cols = _cols(_coll([[dict()]], JET), _coll([[dict()]], LOWPT))
    before = {k: v for k, v in cols.items()}
    _run(cols, e1=False)
    assert all(cols[k] is before[k] for k in before)
    assert NominalJetCalibration().outputs(MC) == [Column("Jet")]
    # pass-through needs nothing beyond the jets and the stored MET
    only = _Cols({Column("Jet"): _coll([[dict()]], JET), Column("PuppiMET"): _record([55.0], [0.1])}, MC)
    _run(only, e1=False)
    assert float(only[Column("PuppiMET")].pt[0]) == f32(55.0)
    no_jec = {**MC, "era": {k: v for k, v in ERA.items() if k != "jet_corrections"}}
    assert Type1PuppiMET().inputs(no_jec) == [Column("Jet"), Column("PuppiMET")]


def test_fastsim_jets_and_met_bit_identical():
    jets = _coll([[dict(), dict(pt=20.0)]], JET)
    jets = ak.with_field(jets, jets.pt * 1.05, "pt_unrefined")
    cols = _cols(jets, _coll([[dict()]], LOWPT))
    before = {k: v for k, v in cols.items()}
    _run(cols, fastsim=True)
    assert all(cols[k] is before[k] for k in before)
    # the FastSim safeguards are E1's: a mislabelled sample cannot reach Type-1 MET
    with pytest.raises(RuntimeError, match="fastsim=False"):
        _run(_cols(jets, _coll([[]], LOWPT)))
    with pytest.raises(RuntimeError, match="fastsim=True"):
        _run(_cols(_coll([[dict()]], JET), _coll([[]], LOWPT)), fastsim=True)


def test_smear_event_id_is_a_32_bit_reduction():
    ev = np.array([5, 2**31 - 1, 2**31 + 5, 2**32 + 5, 489356208], dtype=np.uint64)
    assert smear_event_id(ev).dtype == np.int32
    assert list(smear_event_id(ev)) == [5, 2**31 - 1, -(2**31) + 5, 5, 489356208]


# ------------------------------------------------- downstream consumers
def test_recalculated_met_reaches_isotrack_and_lepton_mt():
    cols = _run(_cols(_coll([[dict(pt=200.0, phi=0.0)]], JET), _coll([[]], LOWPT), raw=(100.0, np.pi)))
    met = cols[Column("PuppiMET")]
    assert float(met.pt[0]) != pytest.approx(float(met.pt_nano[0]), rel=1e-3)
    cols[Column("Lepton")] = ak.zip({"pt": ak.Array([[30.0]]), "phi": ak.Array([[0.0]])})
    TransverseMass(input_col=Column("Lepton"), met_pt_col=Column("PuppiMET.pt"),
                   met_phi_col=Column("PuppiMET.phi"), output_col=Column("MT")).run(cols, None)
    expect = np.sqrt(2 * 30.0 * float(met.pt[0]) * (1 - np.cos(0.0 - float(met.phi[0]))))
    assert float(cols[Column("MT")][0]) == pytest.approx(expect, rel=1e-6)
    tr = ak.zip({"pt": [[20.0]], "eta": [[0.5]], "phi": [[0.0]], "mass": [[0.0]], "pdgId": [[211]],
                 "charge": [[1]], "pfRelIso03_chg": [[0.05]], "fromPV": [[3]], "dxy": [[0.0]],
                 "dz": [[0.0]], "isHighPurityTrack": [[True]], "isPFcand": [[True]], "isFromLostTrack": [[False]]})
    cols[Column("IsoTrack")] = tr
    iso = IsoTrackMaker(input_col=Column("IsoTrack"), output_col=Column("goodIsoTrack"),
                        htmiss_col=Column("PuppiMET.pt"), htmiss_phi_col=Column("PuppiMET.phi"),
                        max_mt=100, exclude_lost_tracks=True)
    iso.run(cols, None)
    mt_new = np.sqrt(2 * 20.0 * float(met.pt[0]) * (1 - np.cos(float(met.phi[0]))))
    assert (len(cols[Column("goodIsoTrack")][0]) == 1) == bool(mt_new < 100)
    # the same track with the stored MET would give a different mT
    mt_old = np.sqrt(2 * 20.0 * float(met.pt_nano[0]) * (1 - np.cos(float(met.phi_nano[0]))))
    assert mt_old != pytest.approx(mt_new, rel=1e-3)


def _pipelines():
    for path in sorted(PRODUCTION.glob("*.yaml")):
        for name, pipe in loadTemplateYaml(path).get("analyzer", {}).items():
            if name != "default_run_builder":
                yield path.name, name, [x for x in flatten(pipe) if isinstance(x, dict)]


def test_production_wiring_and_activation():
    found = 0
    for fname, name, items in _pipelines():
        mods = [x.get("module_name") for x in items]
        (cal,) = [x for x in items if x.get("module_name") == "NominalJetCalibration"]
        (t1,) = [x for x in items if x.get("module_name") == "Type1PuppiMET"]
        fastsim = fname == "split_signals.yaml"
        assert cal["enabled"] is True, (fname, name)
        assert cal.get("fastsim", False) is fastsim
        assert set(t1) == {"module_name"}, (fname, name)  # follows NominalJetCalibration
        i_cal, i_t1 = mods.index("NominalJetCalibration"), mods.index("Type1PuppiMET")
        assert i_t1 == i_cal + 1 and i_cal < mods.index("JetID")
        # every PUPPI MET consumer runs after the recalculation; PF/Calo MET untouched
        for x in items:
            for k, v in x.items():
                if isinstance(v, str) and v.startswith("PuppiMET"):
                    assert mods.index(x["module_name"]) > i_t1, (fname, x)
        iso = [i for i, m in enumerate(mods) if m == "IsoTrackMaker"]
        assert iso and all(mods.index("JetIDExemption") > i for i in iso)
        for x in items:
            if x.get("module_name") == "IsoTrackMaker":
                assert (x["htmiss_col"], x["htmiss_phi_col"]) == ("PuppiMET.pt", "PuppiMET.phi")
            if x.get("module_name") == "TransverseMass":
                assert (x["met_pt_col"], x["met_phi_col"]) == ("PuppiMET.pt", "PuppiMET.phi")
            if x.get("module_name") in ("MuonJetFilter", "PFCaloMETRatioFilter"):
                assert not any("met" in k for k in x), x
        sels = [x.get("selection_name") for x in items if "selection_name" in x]
        assert sels[sels.index("met_noise_filters") + 1] == "finite_puppi_met"
        found += 1
    assert found == 7
    assert MuonJetFilter().met_phi_col == Column("PFMET.phi")
    f = PFCaloMETRatioFilter()
    assert (f.pf_met_col, f.calo_met_col) == (Column("PFMET.pt"), Column("CaloMET.pt"))
    diag = runpy.run_path(str(REPO / "configurations/diagnostics/run3_2024_cr_diagnostics.py"))
    for name, pipe in diag["ANALYSIS"]["analyzer"].items():
        if name != "default_run_builder":
            items = [x for x in flatten(pipe) if isinstance(x, dict)]
            (cal,) = [x for x in items if x.get("module_name") == "NominalJetCalibration"]
            (t1,) = [x for x in items if x.get("module_name") == "Type1PuppiMET"]
            assert cal["enabled"] is True and set(t1) == {"module_name"}
