"""SUS-19-006 analysis-specific event cleaning filters and the JME noise-filter
guard (Task B, 2026-11-27)."""

import runpy
from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from analyzer.core.era import EraRepo
from analyzer.modules.common.event_level_corrections import check_noise_filter_flags
from analyzer.modules.common.hadronic_susy import (
    ht5_ratio_mask,
    leading_jet_nef_filter_mask,
    muon_jet_filter_mask,
    pf_calo_met_ratio_mask,
)
from analyzer.utils.structure_tools import flatten
from analyzer.utils.yamlload import loadTemplateYaml

REPO = Path(__file__).parents[2]
PRODUCTION = REPO / "configurations/production/hadronic_susy"
EPS = 1e-6
DPHI_CUT = np.pi - 0.4


def _jets(events, fields=("pt", "phi", "muEF", "neEmEF")):
    """events: list of lists of dicts; typed float64 even for empty events."""
    counts = np.array([len(e) for e in events], dtype=np.int64)
    flat = [j for e in events for j in e]
    defaults = {"pt": 50.0, "phi": 0.0, "muEF": 0.0, "neEmEF": 0.2}
    return ak.zip(
        {
            f: ak.unflatten(
                np.array([{**defaults, **j}[f] for j in flat], dtype=np.float64), counts
            )
            for f in fields
        }
    )


# ------------------------------------------------------------ muon jet ----
def test_muon_jet_filter_thresholds_and_any_jet():
    met_phi = ak.Array(np.zeros(9))
    back = DPHI_CUT + 0.01
    jets = _jets([
        [dict(pt=250, muEF=0.6, phi=back)],                 # veto
        [dict(pt=200, muEF=0.6, phi=back)],                 # pT > 200 strict
        [dict(pt=200.01, muEF=0.6, phi=back)],              # veto
        [dict(pt=250, muEF=0.5, phi=back)],                 # muEF > 0.5 strict
        [dict(pt=250, muEF=0.6, phi=DPHI_CUT - 0.01)],      # dphi too small
        [dict(pt=40), dict(pt=250, muEF=0.9, phi=-back)],   # any jet; negative phi
        [],                                                 # no jets: pass
        [dict(pt=250, muEF=0.9, phi=1.6)],                  # dphi 1.6: pass
        [dict(pt=1000, muEF=0.0, phi=np.pi)],               # no muon content: pass
    ])
    assert muon_jet_filter_mask(jets, met_phi).tolist() == [
        False, True, False, True, True, False, True, True, True,
    ]


def test_muon_jet_filter_wraps_delta_phi():
    # jet phi 1.6, MET phi -1.6: raw difference 3.2 > pi, wrapped 2pi - 3.2 = 3.083
    jets = _jets([[dict(pt=300, muEF=0.7, phi=1.6)], [dict(pt=300, muEF=0.7, phi=3.0)]])
    met_phi = ak.Array([-1.6, -3.0])  # second: raw 6.0, wrapped 0.283 -> pass
    assert muon_jet_filter_mask(jets, met_phi).tolist() == [False, True]


def test_muon_jet_filter_invalid_inputs():
    jets = _jets([
        [dict(pt=300, muEF=np.nan)],        # undefined muEF above threshold: fail
        [dict(pt=50, muEF=np.nan)],         # below threshold: irrelevant
        [dict(pt=np.nan)],                  # non-finite pT: fail
        [dict(pt=300, muEF=0.1)],           # MET phi NaN with a pT > 200 jet: fail
        [dict(pt=50)],                      # MET phi NaN, no pT > 200 jet: pass
    ])
    met_phi = ak.Array([0.0, 0.0, 0.0, np.nan, np.nan])
    assert muon_jet_filter_mask(jets, met_phi).tolist() == [False, True, False, False, True]


# ------------------------------------------------------- PF / Calo MET ----
@pytest.mark.parametrize(
    "pf, calo, passes",
    [
        (100.0, 20.0, True),              # ratio 5: not > 5
        (100.0, 20.0 - 1e-6, False),      # ratio just above 5
        (10.0, 100.0, True),
        (50.0, 0.0, False),               # infinite ratio
        (0.0, 0.0, False),                # undefined
        (0.0, 10.0, True),
        (np.nan, 10.0, False),
        (10.0, np.inf, False),
        (-1.0, 10.0, False),
    ],
)
def test_pf_calo_met_ratio(pf, calo, passes):
    assert pf_calo_met_ratio_mask(ak.Array([pf]), ak.Array([calo])).tolist() == [passes]


# --------------------------------------------- leading-jet neutral EM ----
def test_leading_jet_nef_filter():
    back = DPHI_CUT + 0.01
    jets = _jets([
        [dict(pt=300, neEmEF=0.01, phi=back)],                      # veto
        [dict(pt=300, neEmEF=0.03, phi=back)],                      # NEF < 0.03 strict
        [dict(pt=300, neEmEF=0.01, phi=DPHI_CUT - 0.01)],           # dphi too small
        [dict(pt=100, neEmEF=0.5, phi=0.0), dict(pt=300, neEmEF=0.01, phi=back)],  # j1 by pT
        [dict(pt=300, neEmEF=0.5, phi=back), dict(pt=100, neEmEF=0.01, phi=back)], # only j1 counts
        [],                                                         # no jets: pass
        [dict(pt=300, neEmEF=np.nan, phi=0.0)],                     # undefined: fail
    ])
    htmiss_phi = ak.Array(np.zeros(7))
    assert leading_jet_nef_filter_mask(jets, htmiss_phi).tolist() == [
        False, True, True, False, True, True, False,
    ]


def test_leading_jet_nef_filter_wraps_delta_phi():
    # j1 phi 2.9, HTmiss phi -2.9: raw 5.8, wrapped 0.483 -> pass
    # j1 phi 1.5, HTmiss phi -1.5: raw 3.0 -> veto
    jets = _jets([[dict(pt=300, neEmEF=0.0, phi=2.9)], [dict(pt=300, neEmEF=0.0, phi=1.5)]])
    assert leading_jet_nef_filter_mask(jets, ak.Array([-2.9, -1.5])).tolist() == [True, False]


# ------------------------------------------------------- HT5 / HT ---------
def test_ht5_ratio_filter():
    r = 1.3
    boundary = 5.3 * r - 4.78  # 2.11
    cases = [
        # (HT, HT5, dphi_j1, passes)
        (500.0, 500.0, 0.1, True),               # R = 1 < 1.2
        (500.0, 599.0, np.nan, True),            # R < 1.2: dphi not needed
        (100.0, 120.0, 0.0, False),              # R = 1.2 not < 1.2; dphi 0 < 1.58
        (100.0, 120.0, 1.6, True),               # dphi >= 5.3*1.2-4.78 = 1.58
        (100.0, 130.0, boundary, True),          # equality passes (>=)
        (100.0, 130.0, boundary - EPS, False),
        (100.0, 150.0, np.pi, False),            # R = 1.5: threshold 3.17 > pi
        (0.0, 0.0, np.nan, True),                # no jets at all
        (0.0, 80.0, np.nan, False),              # only forward jets: R = inf
        (100.0, 130.0, np.nan, False),           # R >= 1.2 with undefined dphi
        (np.nan, 100.0, 1.0, False),
    ]
    ht, ht5, dphi, expected = (list(x) for x in zip(*cases))
    got = ht5_ratio_mask(ak.Array(ht), ak.Array(ht5), ak.Array(dphi))
    assert got.tolist() == expected


# ---------------------------------------------------- noise filter guard --
def _era_2024():
    repo = EraRepo()
    repo.addFromFile(REPO / "analyzer_resources/eras/2024.yaml")
    return repo["2024"]


def test_2024_noise_filter_list_matches_jmar():
    assert _era_2024()["noise_filters"] == [
        "goodVertices",
        "globalSuperTightHalo2016Filter",
        "EcalDeadCellTriggerPrimitiveFilter",
        "BadPFMuonFilter",
        "BadPFMuonDzFilter",
        "hfNoisyHitsFilter",
        "eeBadScFilter",
        "ecalBadCalibFilter",
    ]


def test_noise_filter_guard():
    flags = _era_2024()["noise_filters"]
    check_noise_filter_flags(flags, flags + ["METFilters"])  # extra branch is fine
    with pytest.raises(RuntimeError, match="hfNoisyHitsFilter"):
        check_noise_filter_flags(flags, [f for f in flags if f != "hfNoisyHitsFilter"])
    with pytest.raises(RuntimeError, match="empty"):
        check_noise_filter_flags([], flags)
    with pytest.raises(RuntimeError, match="METFilters"):
        check_noise_filter_flags(["METFilters"], ["METFilters"])


# ------------------------------------------------ config consistency -----
CLEANING = [
    ("MuonJetFilter", "muon_jet_filter"),
    ("LeadingJetNeutralEMFilter", "leading_jet_nef_filter"),
    ("PFCaloMETRatioFilter", "pfcalo_met_ratio"),
    ("ForwardJetHT5Filter", "forward_jet_ht5_filter"),
]


def _pipelines():
    out = {}
    for path in sorted(PRODUCTION.glob("*.yaml")):
        data = loadTemplateYaml(path)
        for name, pipe in data.get("analyzer", {}).items():
            if name != "default_run_builder":
                out[f"{path.name}:{name}"] = flatten(pipe)
    diag = runpy.run_path(str(REPO / "configurations/diagnostics/run3_2024_cr_diagnostics.py"))
    for name, pipe in diag["ANALYSIS"]["analyzer"].items():
        if name != "default_run_builder":
            out[f"cr_diagnostics:{name}"] = flatten(pipe)
    return out


def test_every_pipeline_has_identical_cleaning_after_bad_jet_veto():
    pipelines = _pipelines()
    assert "cr_diagnostics:qcd_cr_ldp" in pipelines
    assert len(pipelines) >= 9
    for name, pipe in pipelines.items():
        items = [x for x in pipe if isinstance(x, dict)]
        sels = [x.get("selection_name") for x in items if "selection_name" in x]
        at = sels.index("bad_jet_veto")
        assert sels[at + 1: at + 5] == [s for _, s in CLEANING], name
        for module, sel in CLEANING:
            (item,) = [x for x in items if x.get("module_name") == module]
            # Defaults only: thresholds, jet collections and MET defined once.
            assert item == {"module_name": module, "selection_name": sel}, name
        # Noise filters and JVM precede the cleaning in every region.
        assert sels.index("met_noise_filters") < sels.index("jet_veto_map") < at, name
