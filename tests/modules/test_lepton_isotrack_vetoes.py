"""Lepton vetoes, isolated tracks and transverse mass for the hadronic SUSY
selection (SUS-19-006 harmonization, 2026-11-27)."""

import runpy
from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from analyzer.core.columns import Column
from analyzer.modules.common.hadronic_susy import jet_id_or_exempt, transverse_mass
from analyzer.modules.common.iso_tracks import IsoTrackMaker
from analyzer.utils.structure_tools import flatten
from analyzer.utils.yamlload import loadTemplateYaml

REPO = Path(__file__).parents[2]
PRODUCTION = REPO / "configurations/production/hadronic_susy"

ISO_NOMINAL = dict(
    htmiss_col="PuppiMET.pt", htmiss_phi_col="PuppiMET.phi", max_abs_eta=2.4,
    max_mt=100, min_lepton_track_pt=5, min_hadron_track_pt=10,
    max_lepton_track_iso=0.2, max_hadron_track_iso=0.1, min_from_pv=2,
    max_abs_dxy=None, max_abs_dz=0.1, require_high_purity=False,
    require_pf_candidate=False, exclude_lost_tracks=True,
)
ELECTRON = dict(module_name="ElectronMaker", input_col="Electron", output_col="vetoElectron",
                working_point="veto", min_pt=10, max_abs_eta=2.5, max_mini_iso=0.1)
MUON = dict(module_name="MuonMaker", input_col="Muon", output_col="vetoMuon",
            id_working_point="mediumId", min_pt=10, max_abs_eta=2.4, max_mini_iso=0.2)

TRACK = dict(pt=20.0, eta=0.5, phi=0.0, mass=0.0, pdgId=211, charge=1, pfRelIso03_chg=0.05,
             fromPV=3, dxy=0.0, dz=0.0, isHighPurityTrack=True, isPFcand=True,
             isFromLostTrack=False)
DTYPES = dict(pdgId=np.int32, charge=np.int16, fromPV=np.int16, isHighPurityTrack=bool,
              isPFcand=bool, isFromLostTrack=bool)


def _tracks(events):
    counts = np.array([len(e) for e in events], dtype=np.int64)
    flat = [{**TRACK, **t} for e in events for t in e]
    return ak.zip({f: ak.unflatten(np.array([t[f] for t in flat], dtype=DTYPES.get(f, np.float64)),
                                   counts) for f in TRACK})


def _iso():
    return IsoTrackMaker(input_col=Column("IsoTrack"), output_col=Column("goodIsoTrack"),
                         **{k: (Column(v) if k.startswith("htmiss") else v) for k, v in ISO_NOMINAL.items()})


def _select(track, met=(50.0, np.pi)):
    tr = _tracks([[track]])
    return ak.to_list(_iso().mask(tr, ak.Array([met[0]]), ak.Array([met[1]])))[0][0]


# ----------------------------------------------------------- transverse mass
def test_transverse_mass_formula_and_wrapping():
    # back-to-back: mT = 2 sqrt(pt MET)
    assert np.isclose(transverse_mass(25.0, 0.0, 100.0, np.pi), 100.0)
    # collinear: 0
    assert np.isclose(transverse_mass(25.0, 1.0, 100.0, 1.0), 0.0)
    # wrapping: phi 3.0 vs -3.0 is dphi 0.283, same as 0 vs 0.283
    assert np.isclose(transverse_mass(30.0, 3.0, 80.0, -3.0),
                      transverse_mass(30.0, 0.0, 80.0, 2 * np.pi - 6.0))


# ----------------------------------------------------------- isolated tracks
@pytest.mark.parametrize(
    "track, selected",
    [
        (dict(), True),
        # categories and thresholds (strict inequalities)
        (dict(pt=10.0), False),                              # hadronic pT > 10
        (dict(pt=10.01), True),
        (dict(pfRelIso03_chg=0.1), False),                   # hadronic iso < 0.1
        (dict(pdgId=13, pt=5.0, pfRelIso03_chg=0.05), False),   # leptonic pT > 5
        (dict(pdgId=-11, pt=5.01, pfRelIso03_chg=0.15), True),  # leptonic iso < 0.2
        (dict(pdgId=13, pt=6.0, pfRelIso03_chg=0.2), False),
        (dict(pdgId=211, pt=6.0, pfRelIso03_chg=0.05), False),  # hadronic needs pT > 10
        (dict(eta=2.4), False),
        (dict(eta=-2.39), True),
        (dict(charge=0), False),
        # PV association
        (dict(fromPV=1), False),
        (dict(fromPV=2), True),
        (dict(dz=0.1), False),
        (dict(dz=-0.099), True),
        # dropped requirements: dxy and high purity are no longer applied
        (dict(dxy=0.5), True),
        (dict(isHighPurityTrack=False), True),
        # PF candidates only: lost tracks excluded even though isPFcand is True
        (dict(isFromLostTrack=True, isPFcand=True), False),
        (dict(isFromLostTrack=True, pdgId=13, pt=6.0, pfRelIso03_chg=0.05), False),
    ],
)
def test_isotrack_selection(track, selected):
    assert _select(track) is selected


def test_isotrack_mt_uses_given_met_and_threshold():
    # pT 25 back-to-back with MET 100: mT = 100 -> rejected (mT < 100)
    assert _select(dict(pt=25.0, phi=0.0), met=(100.0, np.pi)) is False
    # same track, slightly smaller MET: mT < 100 -> accepted
    assert _select(dict(pt=25.0, phi=0.0), met=(99.0, np.pi)) is True
    # collinear with large MET: mT ~ 0 -> accepted
    assert _select(dict(pt=25.0, phi=0.0), met=(1000.0, 0.0)) is True


def test_isotrack_empty_and_multiple_and_event_veto():
    tr = _tracks([[], [dict(pt=5.0)], [dict(), dict(pt=5.0)], [dict(), dict(phi=1.0)]])
    met = ak.Array([50.0] * 4)
    met_phi = ak.Array([np.pi] * 4)
    good = tr[_iso().mask(tr, met, met_phi)]
    assert ak.to_list(ak.num(good)) == [0, 0, 1, 2]
    assert ak.to_list(ak.num(good) == 0) == [True, True, False, False]  # zero_iso_track


def test_isotrack_previous_defaults_unchanged():
    old = IsoTrackMaker(input_col=Column("IsoTrack"), output_col=Column("x"))
    assert (old.max_abs_dxy, old.max_abs_dz, old.require_high_purity,
            old.require_pf_candidate, old.exclude_lost_tracks) == (0.2, 0.1, True, False, False)
    tr = _tracks([[dict(isFromLostTrack=True), dict(dxy=0.5), dict(isHighPurityTrack=False)]])
    assert ak.to_list(old.mask(tr, ak.Array([50.0]), ak.Array([np.pi]))) == [[True, False, False]]


def test_isotrack_feeds_jet_id_exemption():
    from coffea.nanoevents.methods import candidate

    tr = _tracks([[dict(eta=0.1, phi=0.0)], [dict(eta=0.1, phi=0.0, isFromLostTrack=True)]])
    tr = tr[_iso().mask(tr, ak.Array([50.0, 50.0]), ak.Array([np.pi, np.pi]))]
    tracks = ak.zip({k: tr[k] for k in ("pt", "eta", "phi", "mass")},
                    with_name="PtEtaPhiMLorentzVector", behavior=candidate.behavior)
    jets = ak.zip({"pt": [[80.0], [80.0]], "eta": [[0.0], [0.0]], "phi": [[0.0], [0.0]],
                   "mass": [[0.0], [0.0]], "jetId": [[0], [0]]},
                  with_name="PtEtaPhiMLorentzVector", behavior=candidate.behavior)
    assert ak.to_list(jet_id_or_exempt(jets, [tracks], max_dr=0.4)) == [[True], [False]]


def test_isotrack_missing_branch_fails_explicitly():
    tr = ak.zip({"pt": [[20.0]], "eta": [[0.0]], "phi": [[0.0]], "pdgId": [[211]], "charge": [[1]],
                 "pfRelIso03_chg": [[0.0]], "fromPV": [[3]], "dz": [[0.0]]})
    with pytest.raises(Exception):
        _iso().mask(tr, ak.Array([50.0]), ak.Array([np.pi]))   # no isFromLostTrack


# ----------------------------------------------------------- lepton vetoes
def _ele(rows):
    base = dict(pt=20.0, eta=0.5, phi=0.0, cutBased=1, miniPFRelIso_all=0.05)
    return ak.Array([[{**base, **r} for r in ev] for ev in rows])


def _mu(rows):
    base = dict(pt=20.0, eta=0.5, phi=0.0, mediumId=True, miniPFRelIso_all=0.1)
    return ak.Array([[{**base, **r} for r in ev] for ev in rows])


def test_electron_veto_definition():
    from analyzer.modules.common.electrons import ElectronMaker

    m = ElectronMaker(input_col=Column("Electron"), output_col=Column("vetoElectron"),
                      working_point="veto", min_pt=10, max_abs_eta=2.5, max_mini_iso=0.1)
    cases = [dict(), dict(pt=10.0), dict(pt=10.01), dict(eta=2.5), dict(eta=-2.49),
             dict(cutBased=0), dict(cutBased=4), dict(miniPFRelIso_all=0.1),
             dict(miniPFRelIso_all=0.099)]
    cols = {Column("Electron"): _ele([cases])}

    class _C(dict):
        pass

    c = _C(cols)
    out, _ = m.run(c, None)
    kept = ak.to_list(out[Column("vetoElectron")].pt)[0]
    assert len(kept) == 5  # nominal, 10.01, -2.49, tight, iso 0.099


def test_muon_veto_definition():
    from analyzer.modules.common.muons import MuonMaker

    m = MuonMaker(input_col=Column("Muon"), output_col=Column("vetoMuon"),
                  id_working_point="mediumId", min_pt=10, max_abs_eta=2.4, max_mini_iso=0.2)
    cases = [dict(), dict(pt=10.0), dict(eta=2.4), dict(mediumId=False),
             dict(miniPFRelIso_all=0.2), dict(miniPFRelIso_all=0.199)]

    class _C(dict):
        pass

    out, _ = m.run(_C({Column("Muon"): _mu([cases])}), None)
    assert len(ak.to_list(out[Column("vetoMuon")].pt)[0]) == 2  # nominal, iso 0.199


# ----------------------------------------------------------- configurations
def _pipelines():
    out = {}
    for path in sorted(PRODUCTION.glob("*.yaml")):
        for name, pipe in loadTemplateYaml(path).get("analyzer", {}).items():
            if name != "default_run_builder":
                out[f"{path.name}:{name}"] = flatten(pipe)
    diag = runpy.run_path(str(REPO / "configurations/diagnostics/run3_2024_cr_diagnostics.py"))
    for name, pipe in diag["ANALYSIS"]["analyzer"].items():
        if name != "default_run_builder":
            out[f"cr_diagnostics:{name}"] = flatten(pipe)
    return out


def test_every_pipeline_uses_the_same_lepton_and_isotrack_definitions():
    pipelines = _pipelines()
    assert len(pipelines) >= 9
    for name, pipe in pipelines.items():
        items = [x for x in pipe if isinstance(x, dict)]
        (iso,) = [x for x in items if x.get("module_name") == "IsoTrackMaker"]
        assert iso == {"module_name": "IsoTrackMaker", "input_col": "IsoTrack",
                       "output_col": "goodIsoTrack", **ISO_NOMINAL}, name
        (ele,) = [x for x in items if x.get("module_name") == "ElectronMaker"]
        (mu,) = [x for x in items if x.get("module_name") == "MuonMaker"]
        assert ele == ELECTRON, name
        assert mu == MUON, name
        (ex,) = [x for x in items if x.get("module_name") == "JetIDExemption"]
        assert {"vetoElectron", "vetoMuon", "goodIsoTrack"} <= set(ex["exempt_cols"]), name
        for tm in [x for x in items if x.get("module_name") == "TransverseMass"]:
            assert (tm["met_pt_col"], tm["met_phi_col"]) == ("PuppiMET.pt", "PuppiMET.phi"), name
        # the detector-cleaning filters keep their PFMET defaults (no override)
        for mod in ("MuonJetFilter", "PFCaloMETRatioFilter"):
            (f,) = [x for x in items if x.get("module_name") == mod]
            assert set(f) == {"module_name", "selection_name"}, name
