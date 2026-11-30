"""Histogram identities of the minDelta-phi and kinematic-correlation
diagnostics (CRDetectorDiagnostic, 2026-11-29).

Shared by validate_cr_diagnostics_smoke.py (per smoke sample) and
verify_cr_campaign.py (per era and combined), so both apply exactly the same
checks.  ``check(name, ok, detail)`` is the caller's reporting function.
"""

from __future__ import annotations

import numpy as np

from analyzer.modules.diagnostics.cr_detector_diagnostics import (
    KIN_MET,
    MINDPHI_EDGES,
    MINDPHI_JETSETS,
    MINDPHI_STAGES,
)

NEW_HISTS = ["CRD_JetEtaPhiMinDPhi", "CRD_MinDPhi", "CRD_METvsHTMiss", "CRD_METvsHT", "CRD_HTMissVsHT"]

# minDelta-phi range implied by each CR's Delta-phi cut (production
# HTMissDeltaPhiSelection: dphi1, dphi2 > 0.5 and dphi3, dphi4 > 0.3).
# Nominal cut: minDelta-phi > 0.30.  Inverted cut: minDelta-phi <= 0.50, so
# the bin [0.50, 0.55) may hold events at exactly 0.50 and nothing above.
MINDPHI_RANGE = {
    "susy_1l_cr": (0.30, np.inf),
    "susy_1l_cr_noMT": (0.30, np.inf),
    "qcd_cr_ldp": (-np.inf, 0.50),
}
DPHI_JET_MAX_ABS_ETA = 2.4  # goodJet acceptance (minimum-Delta-phi jets)


def fold_phi_edges(values):
    """eta x phi values with flow bins -> in-range cells, with the phi
    under/overflow added to the first/last phi cell, and the eta flow sum.

    NanoAOD stores phi with reduced precision (up to +-3.1416016, beyond the
    veto map's +-pi edges).  The veto evaluation clamps such jets into the
    edge cell (jets.py, 2026-11-27), but the histograms are filled with the
    stored phi, so a correctly vetoing jet can sit in a phi flow bin.
    """
    cells = values[1:-1, 1:-1].copy()
    cells[:, 0] += values[1:-1, 0]
    cells[:, -1] += values[1:-1, -1]
    return cells, float(values[0].sum() + values[-1].sum())


def _flow(h):
    return h.values(flow=True)


def _rebin_like_nominal(ours, nominal):
    """``ours`` (25 GeV bins over [0, 1500) with flow) summed into the 50 GeV
    bins of a nominal [0, 3000) histogram with flow.  Returns the nominal
    histogram's values with flow as predicted by ``ours``: bins above 1500
    are not resolved by ``ours``, so they are compared as one sum."""
    pred = np.concatenate([[ours[0]], ours[1:-1].reshape(-1, 2).sum(axis=1)])
    n = len(pred)
    return pred, nominal[:n], float(ours[-1]), float(nominal[n:].sum())


def run_checks(check, label, get, n_stage, pipeline, nominal):
    """``get(name)`` returns the hist.Hist of a CRD histogram; ``n_stage`` the
    event count per stage (from CRD_JetN); ``nominal`` the central nominal
    1D histograms {"HTMiss", "JetHT", optionally "PFMET"}."""
    cons = get("CRD_Consistency")
    for name in ("bjv_flag_mismatch", "mindphi_mismatch", "mindphi_jet_mismatch"):
        check(f"{label}: {name} == 0", float(cons[name]) == 0, f"{float(cons[name]):.0f}")

    # ---- minDelta-phi ----------------------------------------------------
    md, jm = get("CRD_MinDPhi"), get("CRD_JetEtaPhiMinDPhi")
    check(f"{label}: minDelta-phi edges", np.array_equal(md.axes["mindphi"].edges, MINDPHI_EDGES)
          and np.array_equal(jm.axes["mindphi"].edges, MINDPHI_EDGES))
    lo, hi = MINDPHI_RANGE[pipeline]
    forbidden = (MINDPHI_EDGES[1:] <= lo) | (MINDPHI_EDGES[:-1] > hi)
    eta_edges = jm.axes["eta"].edges
    outside_dphi_acceptance = np.concatenate([
        [True], (eta_edges[:-1] >= DPHI_JET_MAX_ABS_ETA) | (eta_edges[1:] <= -DPHI_JET_MAX_ABS_ETA), [True]])
    inclusive = {
        "htmissJet": lambda st: _flow(get("CRD_JetEtaPhi")[st, "htmissJet", :, :]),
        "vetoCandidate": lambda st: _flow(get("CRD_JetEtaPhi")[st, "vetoCandidate", :, :]),
        "vetoHit": lambda st: _flow(get("CRD_JetEtaPhiVetoHit")[st, :, :]),
    }
    for st in MINDPHI_STAGES:
        ev = _flow(md[st, :])
        check(f"{label}: CRD_MinDPhi[{st}] == N({st})", ev.sum() == n_stage[st],
              f"{ev.sum():.0f} vs {n_stage[st]:.0f}")
        check(f"{label}: CRD_MinDPhi[{st}] no under/overflow (minDelta-phi defined, < 3.15)",
              ev[0] == 0 and ev[-1] == 0, f"{ev[0]:.0f}/{ev[-1]:.0f}")
        check(f"{label}: {st} minDelta-phi within the CR range {lo}..{hi}",
              ev[1:-1][forbidden].sum() == 0, f"{ev[1:-1][forbidden].sum():.0f} events outside")
        for jetset, ref in inclusive.items():
            summed = _flow(jm[st, jetset, :, :, :]).sum(axis=2)
            check(f"{label}: sum over minDelta-phi of {jetset}[{st}] == inclusive map",
                  np.array_equal(summed, ref(st)), f"{summed.sum():.0f} jets")
        one = _flow(jm[st, "minDPhiJet", :, :, :])
        check(f"{label}: one minimum-Delta-phi jet per event at {st}", one.sum() == n_stage[st],
              f"{one.sum():.0f} jets, {n_stage[st]:.0f} events")
        check(f"{label}: minimum-Delta-phi jets at {st} per minDelta-phi bin == events",
              np.array_equal(one.sum(axis=(0, 1)), ev))
        check(f"{label}: minimum-Delta-phi jets at {st} within |eta| < 2.4 cells",
              one.sum(axis=(1, 2))[outside_dphi_acceptance].sum() == 0)
    check(f"{label}: no veto-hit jets at nom", _flow(jm["nom", "vetoHit", :, :, :]).sum() == 0)
    check(f"{label}: CRD_MinDPhi jvmN1 == nom + jvmRemoved (bin by bin)",
          np.array_equal(_flow(md["jvmN1", :]), _flow(md["nom", :]) + _flow(md["jvmRemoved", :])))
    for jetset in MINDPHI_JETSETS:
        check(f"{label}: {jetset} jvmN1 == nom + jvmRemoved (bin by bin)",
              np.array_equal(_flow(jm["jvmN1", jetset, :, :, :]),
                             _flow(jm["nom", jetset, :, :, :]) + _flow(jm["jvmRemoved", jetset, :, :, :])))

    # ---- kinematic correlations (nominal) -------------------------------
    n = n_stage["nom"]
    mh, mt, hh = get("CRD_METvsHTMiss"), get("CRD_METvsHT"), get("CRD_HTMissVsHT")
    check(f"{label}: CRD_HTMissVsHT entries (incl. flow) == N(nom)", _flow(hh).sum() == n,
          f"{_flow(hh).sum():.0f} vs {n:.0f}")
    htmiss_proj = _flow(hh).sum(axis=0)
    ht_proj = _flow(hh).sum(axis=1)
    for met in KIN_MET:
        a, b = _flow(mh[met, :, :]), _flow(mt[met, :, :])
        check(f"{label}: {met}: CRD_METvsHTMiss and CRD_METvsHT entries == N(nom)",
              a.sum() == n and b.sum() == n, f"{a.sum():.0f}, {b.sum():.0f} vs {n:.0f}")
        check(f"{label}: {met}: projections consistent (MET, HTmiss, HT)",
              np.array_equal(a.sum(axis=0), b.sum(axis=0)) and np.array_equal(a.sum(axis=1), htmiss_proj)
              and np.array_equal(b.sum(axis=1), ht_proj))
    for name, ours in (("HTMiss", htmiss_proj), ("JetHT", ht_proj),
                       ("PFMET", _flow(mh["PFMET", :, :]).sum(axis=0))):
        if name not in nominal:
            continue
        pred, got, over_ours, over_nom = _rebin_like_nominal(ours, _flow(nominal[name]))
        check(f"{label}: correlation projection reproduces nominal {name} histogram",
              np.array_equal(pred, got) and over_ours == over_nom,
              f"above 1500 GeV: {over_ours:.0f} vs {over_nom:.0f}")
