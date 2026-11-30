"""CR detector diagnostics: minDelta-phi definition and pipeline contract."""

import copy
import runpy
from pathlib import Path

import awkward as ak
import numpy as np

from analyzer.modules.common.hadronic_susy import leading_jet_delta_phi, leading_jets
from analyzer.modules.diagnostics.cr_detector_diagnostics import (
    MINDPHI_EDGES,
    min_delta_phi_jet,
)
from analyzer.utils.yamlload import loadTemplateYaml

REPO = Path(__file__).resolve().parents[2]
PRODUCTION = REPO / "configurations" / "production" / "hadronic_susy"
DIAG = runpy.run_path(str(REPO / "configurations/diagnostics/run3_2024_cr_diagnostics.py"))
DIAG_MODULES = {"JetVetoMapJetFlags", "CRDetectorDiagnostic"}


def test_leading_jets_sorts_by_pt_and_truncates():
    jets = ak.Array([{"pt": [10.0, 50.0, 30.0, 40.0, 20.0], "phi": [0.0, 1.0, 2.0, 3.0, -1.0]}])
    assert ak.to_list(leading_jets(jets, 4).pt) == [[50.0, 40.0, 30.0, 20.0]]


def test_min_dphi_jet_uses_calibrated_pt_order_not_collection_order():
    # Collection (NanoAOD, pre-JEC) order puts a soft jet first; it is not
    # among the four highest-pT jets.  The minimum comes from the 4th jet by
    # pT, which is 5th in collection order.
    jets = ak.Array([{"pt": [20.0, 100.0, 90.0, 80.0, 70.0],
                      "phi": [0.05, 2.0, 1.5, 1.0, 0.8],
                      "eta": [0.1, 0.2, 0.3, 0.4, 0.5]}])
    mindphi, jet = min_delta_phi_jet(jets, ak.Array([0.0]))
    assert np.isclose(mindphi[0], 0.8)
    assert float(jet.pt[0]) == 70.0 and np.isclose(float(jet.eta[0]), 0.5)


def test_min_dphi_jet_with_fewer_than_four_jets_and_no_jets():
    jets = ak.Array([
        {"pt": [100.0, 60.0], "phi": [2.5, -1.0], "eta": [0.0, 1.0]},
        {"pt": [], "phi": [], "eta": []},
    ])
    mindphi, jet = min_delta_phi_jet(jets, ak.Array([0.0, 0.0]))
    assert np.isclose(mindphi[0], 1.0) and float(jet.pt[0]) == 60.0
    assert np.isnan(mindphi[1]) and jet.pt[1] is None and jet.eta[1] is None


def test_min_dphi_is_bitwise_the_min_of_the_production_columns():
    rng = np.random.default_rng(7)
    counts = rng.integers(0, 8, 2000)
    n = int(counts.sum())
    jets = ak.unflatten(ak.zip({
        "pt": rng.uniform(30, 500, n).astype(np.float32),
        "phi": rng.uniform(-np.pi, np.pi, n).astype(np.float32),
        "eta": rng.uniform(-2.4, 2.4, n).astype(np.float32),
    }), counts)
    htmiss_phi = ak.Array(rng.uniform(-np.pi, np.pi, len(counts)).astype(np.float32))
    production = np.fmin.reduce(
        np.stack([ak.to_numpy(x).astype(float) for x in leading_jet_delta_phi(htmiss_phi, jets, 4)]),
        axis=0,
    )
    mindphi, _ = min_delta_phi_jet(jets, htmiss_phi)
    both_nan = np.isnan(mindphi) & np.isnan(production)
    assert np.all((mindphi == production) | both_nan)
    assert np.array_equal(np.isnan(mindphi), counts == 0)


def test_mindphi_edges_cover_the_physical_range():
    assert len(MINDPHI_EDGES) == 64 and MINDPHI_EDGES[0] == 0.0 and MINDPHI_EDGES[-1] == 3.15
    assert np.allclose(np.diff(MINDPHI_EDGES), 0.05) and MINDPHI_EDGES[-1] > np.pi
    assert 0.5 in MINDPHI_EDGES and 0.3 in MINDPHI_EDGES


# --------------------------------------------- pipeline contract -------
def _strip(pipeline):
    return [x for x in pipeline if x.get("module_name") not in DIAG_MODULES]


def _production(name, pipeline):
    data = loadTemplateYaml(PRODUCTION / name)
    return DIAG["flatten"](data["analyzer"][pipeline])


def test_1l_cr_is_the_production_pipeline_plus_diagnostics():
    diag = DIAG["ANALYSIS"]["analyzer"]["susy_1l_cr"]
    assert _strip(diag) == _production("1LCR_data.yaml", "susy_1l_cr")
    names = [x["module_name"] for x in diag]
    at = names.index("SelectOnColumns")
    assert names[at - 2: at] == ["JetVetoMapJetFlags", "CRDetectorDiagnostic"]


def test_qcd_cr_is_the_sr_pipeline_with_only_the_data_and_dphi_changes():
    diag = _strip(DIAG["ANALYSIS"]["analyzer"]["qcd_cr_ldp"])
    sr = copy.deepcopy(_production("backgrounds_corrected.yaml", "susy_full_validation"))
    sr = [x for x in sr if x["module_name"] != "GenWeight"]
    noise = [x["module_name"] for x in sr].index("NoiseFilter")
    sr.insert(noise, {"module_name": "GoldenLumi"})
    (at,) = [i for i, x in enumerate(sr) if x["module_name"] == "HTMissDeltaPhiSelection"]
    sr[at] = {**sr[at], "module_name": "InvertedHTMissDeltaPhiSelection",
              "selection_name": "htmiss_dphi_inverted"}
    assert diag == sr
    # PileupSF stays in the list; it runs on MC only.
    assert any(x["module_name"] == "PileupSF" for x in diag)
