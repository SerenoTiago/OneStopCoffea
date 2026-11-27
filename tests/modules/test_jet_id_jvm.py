"""Official (correctionlib) Jet ID and Run-3 jet veto map helpers.

Uses the pinned Summer24 NanoAODv15 JME payloads from the 2024 era file, so
the tests need /cvmfs (skipped otherwise).
"""

from pathlib import Path

import awkward as ak
import numpy as np
import pytest

from analyzer.core.era import EraRepo

from analyzer.modules.common.jets import (
    JETID_INPUT_NAMES,
    JETID_TIGHT_BIT,
    JETID_TIGHT_LEP_VETO_BIT,
    JetID,
    jet_veto_map_candidates,
    jet_veto_map_hits,
    load_correction,
    official_jet_id_bitmap,
)
from analyzer.modules.common.hadronic_susy import (
    JET_ID_TIGHT_BIT,
    JET_ID_TIGHT_LEP_VETO_BIT,
    bad_jet_veto_mask,
    jet_id_or_exempt,
)

ERA_FILE = Path(__file__).parents[2] / "analyzer_resources/eras/2024.yaml"
_REPO = EraRepo()
_REPO.addFromFile(ERA_FILE)  # same loader as production
ERA = _REPO["2024"]
PINNED = "Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-07-16/"

pytestmark = pytest.mark.skipif(
    not Path(ERA["jet_id"]["file"]).exists(), reason="needs /cvmfs JME payloads"
)


def _tight():
    return load_correction(ERA["jet_id"]["file"], ERA["jet_id"]["tight"])


def _tlv():
    return load_correction(ERA["jet_id"]["file"], ERA["jet_id"]["tight_lep_veto"])


def _vmap():
    return load_correction(ERA["jet_veto_map"]["file"], ERA["jet_veto_map"]["name"])


# A jet that passes Tight and TightLepVeto in every eta region.
GOOD = dict(
    chHEF=0.5, neHEF=0.2, chEmEF=0.1, neEmEF=0.1, muEF=0.0,
    chMultiplicity=5, neMultiplicity=5,
)


def _typed(rows, fields, defaults, dtypes):  # noqa: D401
    """Jagged record array with typed fields (also for empty events), like
    NanoAOD.  rows: list of events, each a list of dicts over ``defaults``."""
    counts = np.array([len(ev) for ev in rows], dtype=np.int64)
    flat = [{**defaults, **j} for ev in rows for j in ev]
    return ak.zip(
        {
            f: ak.unflatten(
                np.array([j[f] for j in flat], dtype=dtypes.get(f, np.float32)), counts
            )
            for f in fields
        }
    )


def _jets(rows, real=np.float32):
    """Jet ID inputs; NanoAODv15 stores float32 and uint8 multiplicities.
    ``real=np.float64`` tests the payload's exact (double) bin edges: a
    float32 0.01 is 0.0099999998, i.e. below the edge."""
    defaults = {**GOOD, "eta": 0.0, "phi": 0.0, "pt": 50.0}
    dtypes = {f: real for f in ["eta", "phi", "pt", *GOOD]}
    dtypes.update(chMultiplicity=np.uint8, neMultiplicity=np.uint8)
    return _typed(rows, ["eta", "phi", "pt", *GOOD], defaults, dtypes)


def _direct(corr, jets):
    flat = {k: ak.to_numpy(ak.flatten(jets[k])) for k in ["eta", *GOOD]}
    flat["chMultiplicity"] = flat["chMultiplicity"].astype(np.int64)
    flat["neMultiplicity"] = flat["neMultiplicity"].astype(np.int64)
    flat["multiplicity"] = flat["chMultiplicity"] + flat["neMultiplicity"]
    return corr.evaluate(*(flat[i.name] for i in corr.inputs)) != 0


# ---------------------------------------------------------------- config ---
def test_era_payloads_are_pinned_and_keys_exist():
    assert PINNED in ERA["jet_id"]["file"]
    assert PINNED in ERA["jet_veto_map"]["file"]
    assert ERA["jet_veto_map"]["name"] == "Summer24Prompt24_RunBCDEFGHI_V1"
    for corr in (_tight(), _tlv()):
        assert sorted(i.name for i in corr.inputs) == sorted(JETID_INPUT_NAMES)
    assert [i.name for i in _vmap().inputs] == ["type", "eta", "phi"]


def test_bit_constants_shared():
    assert JET_ID_TIGHT_BIT == JETID_TIGHT_BIT == 0b010
    assert JET_ID_TIGHT_LEP_VETO_BIT == JETID_TIGHT_LEP_VETO_BIT == 0b100


# ---------------------------------------------------------------- Jet ID ---
def test_jet_id_agrees_with_direct_correctionlib_on_random_jets():
    rng = np.random.default_rng(1)
    n = 20000
    frac = lambda: np.round(rng.uniform(0, 1, n), 3)  # noqa: E731
    rows = [
        dict(
            eta=float(rng.uniform(-5.2, 5.2)), chHEF=a, neHEF=b, chEmEF=c,
            neEmEF=d, muEF=e, chMultiplicity=int(m1), neMultiplicity=int(m2),
        )
        for a, b, c, d, e, m1, m2 in zip(
            frac(), frac(), frac(), frac(), frac(),
            rng.integers(0, 4, n), rng.integers(0, 4, n),
        )
    ]
    # Jagged: events of 0, 1, 3, 7 ... jets.
    sizes = [0, 1, 3, 7, 0, 2]
    events, i = [], 0
    while i < n:
        k = sizes[len(events) % len(sizes)]
        events.append(rows[i:i + k])
        i += k
    jets = _jets(events)
    bitmap = official_jet_id_bitmap(jets, _tight(), _tlv())
    assert ak.to_list(ak.num(bitmap)) == ak.to_list(ak.num(jets.eta))
    flat = ak.to_numpy(ak.flatten(bitmap))
    assert np.array_equal((flat & JETID_TIGHT_BIT) != 0, _direct(_tight(), jets))
    assert np.array_equal((flat & JETID_TIGHT_LEP_VETO_BIT) != 0, _direct(_tlv(), jets))
    # TightLepVeto implies Tight: the bitmap is 0, 2 or 6 as before.
    assert set(np.unique(flat)) <= {0, 2, 6}


@pytest.mark.parametrize(
    "jet, tight, tlv",
    [
        (dict(eta=0.0), True, True),
        # chHEF >= 0.01 (old code required > 0.01)
        (dict(eta=0.0, chHEF=0.01), True, True),
        (dict(eta=0.0, chHEF=0.0099), False, False),
        (dict(eta=0.0, chHEF=1.0), True, True),
        (dict(eta=0.0, neHEF=0.99), False, False),
        (dict(eta=0.0, neEmEF=0.9), False, False),
        (dict(eta=0.0, chMultiplicity=0), False, False),
        (dict(eta=0.0, chMultiplicity=1, neMultiplicity=0), False, False),
        (dict(eta=0.0, chMultiplicity=1, neMultiplicity=1), True, True),
        # uint8 multiplicities summing past 255 must not wrap
        (dict(eta=0.0, chMultiplicity=200, neMultiplicity=56), True, True),
        (dict(eta=0.0, muEF=0.8), True, False),
        (dict(eta=0.0, chEmEF=0.8), True, False),
        # |eta| = 2.6 belongs to the 2.6-2.7 region (neHEF < 0.9, no chHEF cut)
        (dict(eta=2.6, chHEF=0.0, neHEF=0.95), False, False),
        (dict(eta=2.6, chHEF=0.0, neHEF=0.85, neEmEF=0.95), True, True),
        (dict(eta=-2.65, muEF=0.85), True, False),
        # |eta| = 2.7 belongs to 2.7-3.0 (neHEF < 0.99 only; no lepton veto)
        (dict(eta=2.7, chHEF=0.0, neHEF=0.95, neEmEF=0.99, muEF=0.9), True, True),
        # |eta| = 3.0 belongs to the forward region (neEmEF < 0.4, neMult >= 2)
        (dict(eta=3.0, neHEF=0.995, neEmEF=0.3, neMultiplicity=2), True, True),
        (dict(eta=-3.0, neEmEF=0.4, neMultiplicity=5), False, False),
        (dict(eta=4.0, neEmEF=0.1, neMultiplicity=1), False, False),
        # negative fractions are outside the payload's [0, x) ranges
        (dict(eta=0.0, neHEF=-0.001), False, False),
        # non-finite inputs fail (correctionlib alone would let NaN pass)
        (dict(eta=float("nan")), False, False),
        (dict(eta=0.0, chHEF=float("nan")), False, False),
    ],
)
def test_jet_id_boundaries(jet, tight, tlv):
    jets = _jets([[jet]], real=np.float64)
    bitmap = int(official_jet_id_bitmap(jets, _tight(), _tlv())[0][0])
    if all(np.isfinite(v) for v in jet.values()):  # same as direct correctionlib
        assert bool(_direct(_tight(), jets)[0]) == tight
        assert bool(_direct(_tlv(), jets)[0]) == tlv
    assert bool(bitmap & JETID_TIGHT_BIT) is tight
    assert bool(bitmap & JETID_TIGHT_LEP_VETO_BIT) is tlv


def test_float32_edge_values_follow_the_payload():
    # Stored float32 values at a nominal edge fall just below it.
    jets = _jets([[dict(eta=0.0, chHEF=0.01), dict(eta=0.0, neEmEF=0.9)]])
    flat = ak.to_list(official_jet_id_bitmap(jets, _tight(), _tlv())[0])
    assert flat == [0, 6]


def test_jet_id_empty_inputs():
    empty_events = _jets([[], []])
    assert ak.to_list(official_jet_id_bitmap(empty_events, _tight(), _tlv())) == [[], []]
    no_events = _jets([])
    assert len(official_jet_id_bitmap(no_events, _tight(), _tlv())) == 0


def test_jet_id_module_uses_payload_and_never_falls_back():
    meta = {"era": ERA}
    assert JetID.getOfficialCorrections(meta) is not None
    broken = {"era": {**ERA, "jet_id": {**ERA["jet_id"], "file": "/nonexistent/jetid.json.gz"}}}
    with pytest.raises(Exception):
        JetID.getOfficialCorrections(broken)
    bad_key = {"era": {**ERA, "jet_id": {**ERA["jet_id"], "tight": "AK4PUPPI_Nope"}}}
    with pytest.raises(Exception):
        JetID.getOfficialCorrections(bad_key)
    assert JetID.getOfficialCorrections({"era": {"name": "x"}}) is None


# ----------------------------------------------------------- veto map ------
def _vetoed_cell():
    """(eta, phi) centre of a vetoed cell in the last phi bin, and its eta."""
    import gzip
    import json

    with gzip.open(ERA["jet_veto_map"]["file"], "rt") as f:
        payload = json.load(f)
    (entry,) = [c for c in payload["corrections"] if c["name"] == ERA["jet_veto_map"]["name"]]
    (node,) = [x["value"] for x in entry["data"]["content"] if x["key"] == "jetvetomap"]
    ee, pe = (np.asarray(e) for e in node["edges"])
    content = np.asarray(node["content"]).reshape(len(ee) - 1, len(pe) - 1)
    i = int(np.flatnonzero(content[:, -1])[0])
    j_free = int(np.flatnonzero(content[i] == 0)[0])
    return (ee[i] + ee[i + 1]) / 2, (pe[-2] + pe[-1]) / 2, (pe[j_free] + pe[j_free + 1]) / 2


def _jvm_jets(rows):
    base = dict(pt=50.0, eta=0.0, phi=0.0, jetId=6, chEmEF=0.1, neEmEF=0.1)
    return _typed(rows, list(base), base, {"jetId": np.int64})


def test_jvm_candidate_thresholds():
    jets = _jvm_jets([[
        dict(),                                 # candidate
        dict(pt=15.0),                          # pT > 15 strict
        dict(pt=15.01),                         # candidate
        dict(jetId=2),                          # Tight only: not a candidate
        dict(jetId=4),                          # TightLepVeto bit alone suffices
        dict(chEmEF=0.5, neEmEF=0.4),           # EM fraction 0.9: not < 0.9
        dict(eta=4.7),                          # any |eta| (no extra cut)
    ]])
    assert ak.to_list(jet_veto_map_candidates(jets))[0] == [
        True, False, True, False, True, False, True,
    ]
    legacy = jet_veto_map_candidates(jets, max_abs_eta=2.4)
    assert ak.to_list(legacy)[0][-1] is False


def test_jvm_hits_and_event_semantics():
    eta_v, phi_v, phi_free = _vetoed_cell()
    jets = _jvm_jets([
        [dict(eta=eta_v, phi=phi_v)],                      # vetoed cell -> veto
        [dict(eta=eta_v, phi=phi_free)],                   # same eta, free cell
        [dict(eta=eta_v, phi=phi_v, pt=10.0)],             # not a candidate
        [dict(eta=eta_v, phi=phi_v, jetId=2)],             # Tight only -> not checked
        [dict(eta=eta_v, phi=3.1416016)],                  # NanoAOD rounding past pi
        [dict(eta=eta_v, phi=float(np.float32(np.pi)))],   # float32 pi
        [dict(eta=float("nan"), phi=0.0)],                 # malformed -> veto
        [dict(eta=0.0, phi=4.0)],                          # malformed -> veto
        [dict(eta=5.3, phi=0.0)],                          # outside map: default 0
        [],                                                # no jets -> keep
        [dict(eta=0.0, phi=phi_free), dict(eta=eta_v, phi=phi_v)],  # any jet vetoes
    ])
    cand = jet_veto_map_candidates(jets)
    hits = jet_veto_map_hits(_vmap(), "jetvetomap", jets, cand)
    assert ak.to_list(ak.num(hits)) == ak.to_list(ak.num(jets.eta))
    keep = ~ak.any(hits, axis=1)
    assert ak.to_list(keep) == [
        False, True, True, True, False, False, False, False, True, True, False,
    ]


def test_jvm_hits_empty_inputs():
    jets = _jvm_jets([[], []])
    hits = jet_veto_map_hits(_vmap(), "jetvetomap", jets, jet_veto_map_candidates(jets))
    assert ak.to_list(hits) == [[], []]


# ----------------------------------------- exemption / bad-jet veto -------
def test_exemption_does_not_apply_to_jvm_and_bad_jet_veto_uses_tight():
    from coffea.nanoevents.methods import candidate

    # Jet 0 fails Tight but is exempt (lepton at dR = 0.1): kept by
    # passIDOrExempt and not a bad jet, yet not a JVM candidate either (the
    # JVM uses the TightLepVeto bit itself, without the analysis exemption).
    def lv(fields, name):
        return ak.zip(
            {k: ak.Array(v) for k, v in fields.items()},
            with_name=name, behavior=candidate.behavior,
        )

    jets = lv(
        {"pt": [[50.0, 50.0]], "eta": [[0.0, 1.0]], "phi": [[0.0, 1.0]],
         "mass": [[0.0, 0.0]], "jetId": [[0, 2]],
         "chEmEF": [[0.1, 0.1]], "neEmEF": [[0.1, 0.1]]},
        "PtEtaPhiMLorentzVector",
    )
    leps = lv(
        {"pt": [[20.0]], "eta": [[0.1]], "phi": [[0.0]], "mass": [[0.0]],
         "charge": [[1]]},
        "PtEtaPhiMCandidate",
    )
    ok = jet_id_or_exempt(jets, [leps], max_dr=0.4)
    assert ak.to_list(ok) == [[True, True]]
    assert ak.to_list(bad_jet_veto_mask(ak.with_field(jets, ok, "p"), "p")) == [True]
    assert ak.to_list(jet_veto_map_candidates(jets)) == [[False, False]]
    # Without the lepton the failing jet is a bad jet: event rejected.
    ok = jet_id_or_exempt(jets, [])
    assert ak.to_list(bad_jet_veto_mask(ak.with_field(jets, ok, "p"), "p")) == [False]


def test_malformed_jets_cannot_bypass_bad_jet_veto_through_the_chain():
    """Regression (2026-11-27 chain-level check): a jet with non-finite
    eta/pT/phi fails Jet ID or the acceptance comparisons, so before the
    malformed-jet safeguard it dropped out of every veto.  Run the production
    chain: official Jet ID -> JetIDExemption -> BadJetVeto (and JVM)."""
    from coffea.nanoevents.methods import candidate

    nan, inf = float("nan"), float("inf")
    cases = [dict(), dict(eta=nan), dict(eta=inf), dict(pt=nan), dict(phi=nan), dict(neHEF=nan)]
    jets = _jets([[{"eta": 0.5, "phi": 1.0, "pt": 100.0, **c}] for c in cases])
    jets = ak.zip(
        {**{f: jets[f] for f in jets.fields}, "mass": ak.zeros_like(jets.pt)},
        with_name="PtEtaPhiMLorentzVector", behavior=candidate.behavior,
    )
    jets = ak.with_field(jets, official_jet_id_bitmap(jets, _tight(), _tlv()), "jetId")
    jets = ak.with_field(jets, jet_id_or_exempt(jets, []), "passIDOrExempt")
    keep_bjv = ak.to_list(bad_jet_veto_mask(jets, "passIDOrExempt", 30.0, 5.0))
    # valid jet kept; NaN/inf eta, NaN pT, NaN phi rejected by the safeguard;
    # NaN energy fraction rejected through Jet ID (unchanged behaviour).
    assert keep_bjv == [True, False, False, False, False, False]
    # The JVM decision itself is unchanged: malformed eta / pT jets are still
    # not JVM candidates (the bad-jet veto is what rejects them).
    cand = ak.to_list(jet_veto_map_candidates(jets))
    assert cand == [[True], [False], [False], [False], [True], [False]]
