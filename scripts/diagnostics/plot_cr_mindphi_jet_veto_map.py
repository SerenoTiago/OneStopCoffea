#!/usr/bin/env python3
"""Jet eta-phi maps in intervals of the event minDelta-phi (2026-11-29).

Reads <campaign>/plots/merged_histograms.pkl (verify_cr_campaign.py) and the
histograms ``CRD_JetEtaPhiMinDPhi`` / ``CRD_MinDPhi`` of CRDetectorDiagnostic.
minDelta-phi is the event minimum |Delta-phi(jet, HTmiss)| over the (up to)
four leading goodJets of the Delta-phi selection; every jet of an event is
shown in its event's interval.  Same conventions as plot_cr_jet_eta_phi.py:
native veto-map cells, colour = number of jets, one logarithmic colour scale
per figure, vetoed cells outlined in red, jet and event counts in the titles.

Families, per control region and minDelta-phi interval:

* regular/all_jets: htmissJet jets, before (jvmN1) vs after (nom) the veto;
* regular/min_dphi_jet: only the jet attaining minDelta-phi (|eta| < 2.4 by
  construction; shown on the full eta range);
* removed_vs_triggering: htmissJet jets of events removed by the veto map vs
  the veto-candidate jets that triggered it.

Output: <root>/jet_veto_map/<family>/<CR>/{png,pdf}/, <root> = <campaign>/plots
(2024C-I) or <campaign>/plots/per_era/2024<X> (--eras).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cr_diagnostics_common import (  # noqa: E402
    CR_DIR, PIPELINES, cms_label, era_root, load_merged, save_png_pdf, status_note, style,
)
from plot_cr_jet_eta_phi import draw, note, veto_outline  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

BIN = 0.05  # CRD minDelta-phi bin width; interval edges below are bin multiples
ETA_RANGE = (-5.2, 5.2)  # htmissJet plotting range of plot_cr_jet_eta_phi.py
MINDPHI = r"min$\Delta\phi$"


LAST_BIN = 62  # stored bin [3.10, 3.15): minDelta-phi <= pi
# 1L intervals over the whole accessible range (0.30, pi], selected with
# CRDIAG_1L_INTERVALS=wide; the last two are wider than 0.20 so that the final
# one is not too narrow.  Edges in radians, multiples of the 0.05 bins.
WIDE_1L_EDGES = (0.30, 0.50, 0.70, 0.90, 1.10, 1.30, 1.50, 1.70, 1.90, 2.10, 2.30, 2.50, 2.70, 2.95)


def intervals(pipeline):
    """[(first bin, last bin inclusive, label, file tag)] per control region.

    1L CR: minDelta-phi > 0.30 by its Delta-phi cut.  Default (fine): 0.05
    intervals up to 1.00 and one inclusive interval above.  With
    CRDIAG_1L_INTERVALS=wide: WIDE_1L_EDGES, the last interval up to pi.
    QCD CR: minDelta-phi <= 0.50 by the inverted cut; the last interval also
    takes the bin [0.50, 0.55), which can only hold events at exactly 0.50
    (verified by the campaign checks)."""
    def one(i):
        lo, hi = i * BIN, (i + 1) * BIN
        return (i, i, f"{lo:.2f} $\\leq$ {MINDPHI} < {hi:.2f}", f"{lo:.2f}_{hi:.2f}".replace(".", "p"))

    if pipeline == "susy_1l_cr" and os.environ.get("CRDIAG_1L_INTERVALS", "fine") == "wide":
        first = [round(e / BIN) for e in WIDE_1L_EDGES] + [LAST_BIN + 1]
        out = [(a, b - 1, f"{a * BIN:.2f} $\\leq$ {MINDPHI} < {b * BIN:.2f}",
                f"{a * BIN:.2f}_{b * BIN:.2f}".replace(".", "p")) for a, b in zip(first[:-2], first[1:-1])]
        lo = WIDE_1L_EDGES[-1]
        return out + [(first[-2], LAST_BIN, f"{lo:.2f} $\\leq$ {MINDPHI} $\\leq$ $\\pi$", f"{lo:.2f}_pi".replace(".", "p"))]
    if pipeline == "susy_1l_cr":
        return [one(i) for i in range(6, 20)] + [(20, LAST_BIN, f"{MINDPHI} $\\geq$ 1.00", "ge_1p00")]
    if pipeline == "qcd_cr_ldp":
        return [one(i) for i in range(0, 9)] + [(9, 10, f"0.45 $\\leq$ {MINDPHI} $\\leq$ 0.50", "0p45_0p50")]
    raise KeyError(pipeline)


def interval_maps(H, first, last):
    """Jet maps (eta x phi, in-range cells) and event counts summed over the
    minDelta-phi bins first..last."""
    jm, md = H["CRD_JetEtaPhiMinDPhi"], H["CRD_MinDPhi"]
    sl = slice(first, last + 1)
    maps = {(st, js): jm[st, js, :, :, :].values()[:, :, sl].sum(axis=2)
            for st in ("jvmN1", "nom", "jvmRemoved") for js in ("htmissJet", "minDPhiJet", "vetoHit")}
    events = {st: md[st, :].values()[sl].sum() for st in ("jvmN1", "nom", "jvmRemoved")}
    return maps, events


def figure(panels, eta, phi, segs, merged, era, suptitle, notes):
    """Two panels [(values, title, xlim)] on one logarithmic colour scale."""
    vmax = max(max(v.max() for v, _, _ in panels), 10)  # avoid a degenerate LogNorm(1, 1)
    norm = LogNorm(vmin=1, vmax=vmax)
    fig, axes = plt.subplots(1, 2, figsize=(19, 7.2), constrained_layout=True)
    for ax, (values, title, xlim) in zip(axes, panels):
        mesh = draw(ax, values, eta, phi, norm, segs, title, xlim)
    fig.colorbar(mesh, ax=axes, pad=0.01, fraction=0.03).set_label("Jet count")
    cms_label(axes[0], merged, era=era, fontsize=12)
    fig.suptitle(suptitle, fontsize=14, y=1.06)
    for ax, text in zip(axes, notes):
        note(ax, text)
    return fig


def make(merged, era, p, segs, vetoed, eta, phi):
    H = merged["hists"][era][p]
    root = era_root(era) / "jet_veto_map"
    cr = CR_DIR[p]
    tag = "2024C$-$I" if era == "all" else f"2024{era}"
    outline = "Red outline: cells vetoed by Summer24Prompt24_RunBCDEFGHI_V1 (jetvetomap). " + status_note(merged, era)
    full_eta = (eta[0], eta[-1])
    for first, last, label, ftag in intervals(p):
        m, n = interval_maps(H, first, last)
        head = f"{PIPELINES[p]}, {tag} | {label}"
        if m[("nom", "vetoHit")].sum() != 0:
            raise RuntimeError(f"{era} {p} {ftag}: veto-triggering jets after the veto")

        for family, js, desc in (
            ("all_jets", "htmissJet", "$H_T^{miss}$ jets ($p_T$>30 GeV, |$\\eta$|<5, ID or exempt)"),
            ("min_dphi_jet", "minDPhiJet", f"jet with the event {MINDPHI} (leading-4 goodJets, |$\\eta$|<2.4)"),
        ):
            before, after = m[("jvmN1", js)], m[("nom", js)]
            fig = figure(
                [(before, f"Before jet veto map (N$-$1): {before.sum():,.0f} jets in {n['jvmN1']:,.0f} events", ETA_RANGE),
                 (after, f"After jet veto map (nominal): {after.sum():,.0f} jets in {n['nom']:,.0f} events", ETA_RANGE)],
                eta, phi, segs, merged, era, f"{head} | {desc}",
                [outline, f"Jets in vetoed cells after the veto: {after[vetoed].sum():.0f} "
                          "(the veto uses $p_T$>15 GeV TightLepVeto jets)"],
            )
            save_png_pdf(fig, root / "regular" / family / cr, f"{cr}_{family}_before_after_jvm_mindphi_{ftag}")

        removed, hit = m[("jvmRemoved", "htmissJet")], m[("jvmRemoved", "vetoHit")]
        fig = figure(
            [(removed, f"Jets in events removed by the veto map: {removed.sum():,.0f} jets, "
                       f"{n['jvmRemoved']:,.0f} events", ETA_RANGE),
             (hit, f"Jets that triggered the veto: {hit.sum():,.0f} jets", full_eta)],
            eta, phi, segs, merged, era,
            f"{head} | left: $H_T^{{miss}}$ jets; right: veto-candidate jets in a vetoed cell",
            ["The veto map rejects whole events: left shows every $H_T^{miss}$ jet of the removed events. "
             + status_note(merged, era),
             "Triggering jets: veto-candidate jets lying in a vetoed cell (stage jvmRemoved)."],
        )
        save_png_pdf(fig, root / "removed_vs_triggering" / cr, f"{cr}_removed_vs_triggering_mindphi_{ftag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eras", nargs="+", default=["all"],
                    help="'all' (2024C-I, default) and/or single eras, e.g. C D")
    ap.add_argument("--pipelines", nargs="+", default=list(PIPELINES), choices=list(PIPELINES))
    args = ap.parse_args()
    merged = load_merged()
    style()
    vm = merged["veto_map"]
    vetoed, eta, phi = vm["vetoed"], vm["eta_edges"], vm["phi_edges"]
    segs = veto_outline(vetoed, eta, phi)
    for era in args.eras:
        for p in args.pipelines:
            make(merged, era, p, segs, vetoed, eta, phi)
    print("wrote", [str(era_root(e) / "jet_veto_map") for e in args.eras])


if __name__ == "__main__":
    main()
