"""SUS-19-006 veto-photon definition (2026-11-27): pT > 100, Winter22 Loose
or better, ECAL EB/EE supercluster acceptance, no pixel seed."""

import runpy
from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from analyzer.core.columns import Column
from analyzer.modules.common.hadronic_susy import jet_id_or_exempt
from analyzer.modules.common.photons import PhotonMaker
from analyzer.utils.structure_tools import flatten
from analyzer.utils.yamlload import loadTemplateYaml

REPO = Path(__file__).parents[2]
PRODUCTION = REPO / "configurations/production/hadronic_susy"

NOMINAL = dict(
    working_point="loose", min_pt=100, max_abs_eta=None,
    require_ecal_fiducial=True, require_electron_veto=False,
    require_pixel_seed_veto=True,
)
GOOD = dict(pt=150.0, eta=0.5, phi=0.0, mass=0.0, cutBased=1,
            isScEtaEB=True, isScEtaEE=False, pixelSeed=False, electronVeto=True)
DTYPES = dict(cutBased=np.uint8, isScEtaEB=bool, isScEtaEE=bool,
              pixelSeed=bool, electronVeto=bool)


def _photons(events):
    counts = np.array([len(e) for e in events], dtype=np.int64)
    flat = [{**GOOD, **p} for e in events for p in e]
    return ak.zip(
        {f: ak.unflatten(np.array([p[f] for p in flat], dtype=DTYPES.get(f, np.float64)), counts)
         for f in GOOD}
    )


def _nominal():
    return PhotonMaker(input_col=Column("Photon"), output_col=Column("goodPhoton"), **NOMINAL)


@pytest.mark.parametrize(
    "photon, selected",
    [
        (dict(), True),
        (dict(pt=100.0), False),                   # pT > 100 strict
        (dict(pt=100.01), True),
        (dict(cutBased=0), False),                 # fails Loose
        (dict(cutBased=1), True),                  # Loose
        (dict(cutBased=2), True),                  # Medium
        (dict(cutBased=3), True),                  # Tight
        (dict(isScEtaEB=False, isScEtaEE=True, eta=2.0), True),    # endcap
        (dict(isScEtaEB=False, isScEtaEE=False, eta=1.5), False),  # EB-EE transition
        (dict(isScEtaEB=False, isScEtaEE=False, eta=2.6), False),  # beyond ECAL
        (dict(pixelSeed=True, electronVeto=True), False),          # pixel seed vetoed
        (dict(pixelSeed=False, electronVeto=False), True),         # electron veto no longer used
        # photon eta is not cut: acceptance is from the supercluster flags
        (dict(eta=2.55, isScEtaEB=False, isScEtaEE=True), True),
    ],
)
def test_nominal_photon_definition(photon, selected):
    assert ak.to_list(_nominal().mask(_photons([[photon]]))) == [[selected]]


def test_previous_definition_still_available():
    # Module defaults keep the previous behaviour for other users.
    old = PhotonMaker(input_col=Column("Photon"), output_col=Column("p"),
                      working_point="tight", min_pt=100, max_abs_eta=2.5,
                      require_electron_veto=True)
    p = _photons([[dict(cutBased=3), dict(cutBased=1), dict(cutBased=3, electronVeto=False),
                   dict(cutBased=3, isScEtaEB=False, isScEtaEE=False, eta=1.5)]])
    assert ak.to_list(old.mask(p)) == [[True, False, False, True]]


def test_empty_and_multiple_photons_and_event_veto():
    p = _photons([
        [],                                                     # no photons: keep
        [dict(pt=50.0), dict(cutBased=0)],                      # none qualify: keep
        [dict(pt=50.0), dict()],                                # one qualifies: veto
        [dict(), dict(isScEtaEE=True, isScEtaEB=False, eta=-2.1)],  # two qualify: veto
    ])
    good = p[_nominal().mask(p)]
    assert ak.to_list(ak.num(good)) == [0, 0, 1, 2]
    # zero_photon = NObjFilter(goodPhoton, max_count=0)
    assert ak.to_list(ak.num(good) == 0) == [True, True, False, False]


def test_good_photon_feeds_jet_id_exemption():
    from coffea.nanoevents.methods import candidate

    p = _photons([[dict(eta=0.1, phi=0.0)], [dict(eta=0.1, phi=0.0, pixelSeed=True)]])
    p = p[_nominal().mask(p)]
    photons = ak.zip({k: p[k] for k in ("pt", "eta", "phi", "mass")},
                     with_name="PtEtaPhiMLorentzVector", behavior=candidate.behavior)
    jets = ak.zip({"pt": [[80.0], [80.0]], "eta": [[0.0], [0.0]], "phi": [[0.0], [0.0]],
                   "mass": [[0.0], [0.0]], "jetId": [[0], [0]]},
                  with_name="PtEtaPhiMLorentzVector", behavior=candidate.behavior)
    # Jet failing ID is exempt only next to a qualifying (no pixel seed) photon.
    assert ak.to_list(jet_id_or_exempt(jets, [photons], max_dr=0.4)) == [[True], [False]]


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


def test_every_pipeline_uses_the_same_photon_definition():
    pipelines = _pipelines()
    assert len(pipelines) >= 9
    for name, pipe in pipelines.items():
        items = [x for x in pipe if isinstance(x, dict)]
        (pm,) = [x for x in items if x.get("module_name") == "PhotonMaker"]
        assert pm == {"module_name": "PhotonMaker", "input_col": "Photon",
                      "output_col": "goodPhoton", **NOMINAL}, name
        (ex,) = [x for x in items if x.get("module_name") == "JetIDExemption"]
        assert "goodPhoton" in ex["exempt_cols"], name
        sels = [x.get("selection_name") for x in items if "selection_name" in x]
        assert "zero_photon" in sels, name
