import awkward as ak
import numpy as np

from analyzer.modules.common.hadronic_susy import (
    INVALID_SEARCH_BIN,
    allowed_search_bins,
    delta_phi,
    htmiss_pt_phi,
    leading_jet_delta_phi,
    njet_bin_index,
    search_bin_id,
)


def test_htmiss_pt_phi():
    jets = ak.Array(
        [
            {"pt": [100.0, 100.0], "phi": [0.0, np.pi / 2]},
            {"pt": [50.0, 50.0], "phi": [0.0, np.pi]},
        ]
    )

    htmiss, phi = htmiss_pt_phi(jets)

    assert np.allclose(ak.to_numpy(htmiss), [np.sqrt(20000.0), 0.0], atol=1e-10)
    assert np.isclose(float(phi[0]), -3 * np.pi / 4)


def test_delta_phi_wraps_to_pi():
    assert np.isclose(delta_phi(0.1, 2 * np.pi - 0.1), 0.2)
    assert np.isclose(delta_phi(-np.pi + 0.1, np.pi - 0.1), 0.2)


def test_leading_jet_delta_phi_pads_missing_jets():
    jets = ak.Array(
        [
            {"pt": [1.0, 1.0, 1.0], "phi": [0.1, 1.1, 2.1]},
            {"pt": [1.0], "phi": [0.5]},
        ]
    )

    dphis = leading_jet_delta_phi(ak.Array([0.0, 0.0]), jets, max_jets=4)

    assert len(dphis) == 4
    assert np.allclose(ak.to_numpy(dphis[0]), [0.1, 0.5])
    assert np.isnan(float(dphis[1][1]))
    assert np.isnan(float(dphis[3][0]))


def test_leading_jet_delta_phi_sorts_by_descending_pt():
    jets = ak.Array(
        [
            {
                "pt": [20.0, 100.0, 50.0],
                "phi": [0.2, 1.0, 2.0],
            }
        ]
    )

    dphis = leading_jet_delta_phi(ak.Array([0.0]), jets, max_jets=3)

    assert np.isclose(float(dphis[0][0]), 1.0)
    assert np.isclose(float(dphis[1][0]), 2.0)
    assert np.isclose(float(dphis[2][0]), 0.2)


def test_search_bin_mapping_has_174_allowed_bins():
    bins = allowed_search_bins()

    assert len(bins) == 174
    assert bins == list(range(1, 175))


def test_search_bin_assignment_boundaries_and_invalid_regions():
    bins = search_bin_id(
        njet=[2, 2, 4, 8, 8, 10, 1],
        nbjet=[0, 2, 3, 0, 0, 3, 0],
        ht=[400.0, 1300.0, 1800.0, 400.0, 901.0, 1800.0, 900.0],
        htmiss=[325.0, 325.0, 900.0, 325.0, 900.0, 900.0, 500.0],
    )

    assert bins[0] == 1
    assert bins[1] == 23
    assert bins[2] == 70
    assert bins[3] == INVALID_SEARCH_BIN
    assert bins[4] != INVALID_SEARCH_BIN
    assert bins[5] == 174
    assert bins[6] == INVALID_SEARCH_BIN


def test_search_bin_rejects_htmiss_greater_than_ht():
    bins = search_bin_id(
        njet=[4, 4],
        nbjet=[0, 0],
        ht=[500.0, 500.0],
        htmiss=[700.0, 500.0],
    )

    assert bins[0] == INVALID_SEARCH_BIN
    assert bins[1] == INVALID_SEARCH_BIN


def test_jet_categories_include_both_integer_endpoints():
    assert njet_bin_index(np.arange(0, 13)).tolist() == [
        -1, -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4
    ]
    # Published bin IDs for Nb=0, 350<=MHT<600 and 600<=HT<1200.
    assert search_bin_id(
        njet=list(range(2, 12)),
        nbjet=[0] * 10,
        ht=[800.0] * 10,
        htmiss=[400.0] * 10,
    ).tolist() == [5, 5, 35, 35, 75, 75, 113, 113, 145, 145]


def test_restored_odd_jet_counts_preserve_kinematic_exclusions():
    # The low-HT intervals at >=8 jets remain excluded for even and odd counts.
    assert search_bin_id(
        njet=[7, 8, 9, 10, 7, 8, 9, 10],
        nbjet=[0] * 8,
        ht=[400.0] * 4 + [500.0] * 4,
        htmiss=[325.0] * 4 + [400.0] * 4,
    ).tolist() == [71, -1, -1, -1, 74, -1, -1, -1]
    assert search_bin_id(
        njet=[3, 5, 7, 9],
        nbjet=[0] * 4,
        ht=[500.0, 500.0, 500.0, 500.0],
        htmiss=[500.0, 600.0, 500.0, 600.0],
    ).tolist() == [-1] * 4


def test_continuous_kinematic_edges_remain_half_open():
    assert search_bin_id(
        njet=[3] * 6,
        nbjet=[0] * 6,
        ht=[800.0, 800.0, 800.0, 800.0, 1000.0, 1700.0],
        htmiss=[299.0, 300.0, 350.0, 600.0, 850.0, 850.0],
    ).tolist() == [-1, 2, 5, 7, 9, 10]


def _jets(events):
    from coffea.nanoevents.methods import candidate

    fields = ("pt", "eta", "phi", "mass", "jetId")
    return ak.zip(
        {k: ak.Array([[j[i] for j in ev] for ev in events]) for i, k in enumerate(fields)},
        with_name="PtEtaPhiMLorentzVector",
        behavior=candidate.behavior,
    )


def _leptons(events):
    from coffea.nanoevents.methods import candidate

    fields = ("pt", "eta", "phi", "mass", "charge")
    return ak.zip(
        {k: ak.Array([[l[i] for l in ev] for ev in events], with_name=None) for i, k in enumerate(fields)},
        with_name="PtEtaPhiMCandidate",
        behavior=candidate.behavior,
    )


def test_jet_id_or_exempt_tight_and_lepveto_bits():
    from analyzer.modules.common.hadronic_susy import jet_id_or_exempt

    # jetId 6 = tight + lepveto, 2 = tight only, 0 = fails
    jets = _jets([[(50.0, 0.0, 0.0, 5.0, 6), (50.0, 1.0, 1.0, 5.0, 2), (50.0, 2.0, 2.0, 5.0, 0)]])
    assert ak.to_list(jet_id_or_exempt(jets, []))[0] == [True, True, False]
    assert ak.to_list(jet_id_or_exempt(jets, [], require_lep_veto=True))[0] == [True, False, False]


def test_jet_id_or_exempt_matches_within_dr():
    from analyzer.modules.common.hadronic_susy import jet_id_or_exempt

    jets = _jets(
        [
            [(50.0, 0.0, 0.0, 5.0, 0), (50.0, 1.0, 1.0, 5.0, 0)],
            [(50.0, 0.0, 0.0, 5.0, 0)],
        ]
    )
    # Event 0: lepton at dR = 0.3 of jet 0, far from jet 1.  Event 1: no lepton.
    leps = _leptons([[(20.0, 0.3, 0.0, 0.0, 1)], []])
    assert ak.to_list(jet_id_or_exempt(jets, [leps], max_dr=0.4)) == [[True, False], [False]]
    assert ak.to_list(jet_id_or_exempt(jets, [leps], max_dr=0.2)) == [[False, False], [False]]


def test_bad_jet_veto_mask_acceptance():
    from analyzer.modules.common.hadronic_susy import bad_jet_veto_mask

    jets = ak.Array(
        [
            {"pt": [50.0, 40.0], "eta": [0.0, 1.0], "phi": [0.0, 1.0], "ok": [True, True]},   # all good
            {"pt": [50.0, 40.0], "eta": [0.0, 4.5], "phi": [0.0, 1.0], "ok": [True, False]},  # bad forward jet -> veto
            {"pt": [50.0, 25.0], "eta": [0.0, 0.0], "phi": [0.0, 1.0], "ok": [True, False]},  # bad jet below pT -> keep
            {"pt": [50.0, 40.0], "eta": [0.0, 5.2], "phi": [0.0, 1.0], "ok": [True, False]},  # bad jet outside |eta|<5 -> keep
            {"pt": [], "eta": [], "phi": [], "ok": []},                               # no jets -> keep
        ]
    )
    assert ak.to_list(bad_jet_veto_mask(jets, "ok")) == [True, False, True, True, True]


def test_bad_jet_veto_rejects_malformed_jets():
    """Defensive check: any jet with non-finite pT/eta/phi rejects the event,
    whatever its acceptance or ID flag; valid events are unchanged."""
    from analyzer.modules.common.hadronic_susy import bad_jet_veto_mask

    nan, inf = float("nan"), float("inf")
    rows = [
        ([50.0, 40.0], [0.0, 1.0], [0.0, 1.0], [True, True]),    # valid: keep
        ([50.0, 40.0], [0.0, nan], [0.0, 1.0], [True, False]),   # NaN eta: fails ID and |eta|<5
        ([50.0, 40.0], [0.0, inf], [0.0, 1.0], [True, False]),   # inf eta
        ([50.0, 40.0], [0.0, -inf], [0.0, 1.0], [True, True]),   # -inf eta, ID flag True
        ([50.0, nan], [0.0, 1.0], [0.0, 1.0], [True, True]),     # NaN pT
        ([50.0, 10.0], [0.0, 1.0], [0.0, nan], [True, True]),    # NaN phi, below pT cut
        ([50.0, 40.0], [0.0, 5.2], [0.0, 1.0], [True, False]),   # valid, outside |eta|<5: keep
        ([50.0, 25.0], [0.0, 0.0], [0.0, 1.0], [True, False]),   # valid, below pT cut: keep
        ([50.0, 40.0], [0.0, 4.5], [0.0, 1.0], [True, False]),   # valid bad forward jet: veto
        ([], [], [], []),                                       # no jets: keep
    ]
    jets = ak.Array([{"pt": p, "eta": e, "phi": f, "ok": o} for p, e, f, o in rows])
    assert ak.to_list(bad_jet_veto_mask(jets, "ok")) == [
        True, False, False, False, False, False, True, True, False, True,
    ]
