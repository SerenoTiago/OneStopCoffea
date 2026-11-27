#!/usr/bin/env python3
"""Original (m_T < 100 GeV) vs inclusive-m_T 1L CR jet eta-phi occupancy.

Run with CRDIAG_CAMPAIGN=<1l_nomt campaign> CRDIAG_PIPELINE_SET=1l_nomt after
verify_cr_campaign.py.  Both selections come from the SAME campaign (two
pipelines on identical chunks), never from subtracting another campaign.

For each jet collection (veto-candidate jets, htmissJet) and stage (jvmN1 =
before the jet veto map, nom = after), combined 2024C-I and per era:

* three panels: original | inclusive | inclusive - original.  The first two
  share one logarithmic colour scale; the difference (>= 0 in every cell by
  construction, asserted) has its own logarithmic scale.  Red outline =
  vetoed cells.  Native 82 x 72 jet-veto-map cells.
* ratio inclusive / original, shown only in cells with at least MIN_REF jets
  in the original selection (other cells masked, grey): no infinities or
  ratios of a handful of jets.

Output: <campaign>/plots/jet_eta_phi/comparison/ (PNG + PDF).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm, Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cr_diagnostics_common import CAMPAIGN, ERAS, cms_label, load_merged, save, status_note, style  # noqa: E402
from plot_cr_jet_eta_phi import JETSETS, STAGE_TITLE, draw, note, veto_outline  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

REF, NOMT = "susy_1l_cr", "susy_1l_cr_noMT"
OUT = CAMPAIGN / "plots" / "jet_eta_phi" / "comparison"
MIN_REF = 10
LABEL = {REF: "Original ($m_T$ < 100 GeV)", NOMT: "Inclusive $m_T$"}


def make(merged, era, jetset, stage, segs, vetoed, eta, phi, outdir, summary):
    Hr, Hn = merged["hists"][era][REF], merged["hists"][era][NOMT]
    r = Hr["CRD_JetEtaPhi"][stage, jetset, :, :].values()
    n = Hn["CRD_JetEtaPhi"][stage, jetset, :, :].values()
    d = n - r
    if np.any(d < 0):
        raise RuntimeError(f"{era} {jetset} {stage}: inclusive < original in {int((d < 0).sum())} cells")
    if jetset == "vetoCandidate" and stage == "nom" and (r[vetoed].sum() or n[vetoed].sum()):
        raise RuntimeError(f"{era}: veto-candidate jets in vetoed cells after the veto")
    ev = {p: H["CRD_JetN"][stage, :].values(flow=True).sum() for p, H in ((REF, Hr), (NOMT, Hn))}
    xlim = (eta[0], eta[-1]) if jetset == "vetoCandidate" else (-5.2, 5.2)
    tag = "2024C$-$I" if era == "all" else f"2024{era}"

    # ---- three panels -----------------------------------------------------
    norm = LogNorm(vmin=1, vmax=max(r.max(), n.max(), 2))
    dnorm = LogNorm(vmin=1, vmax=max(d.max(), 2))
    fig, axes = plt.subplots(1, 3, figsize=(28, 7.4), constrained_layout=True)
    mesh = draw(axes[0], r, eta, phi, norm, segs, f"{LABEL[REF]}: {r.sum():,.0f} jets, {ev[REF]:,.0f} events", xlim)
    draw(axes[1], n, eta, phi, norm, segs, f"{LABEL[NOMT]}: {n.sum():,.0f} jets, {ev[NOMT]:,.0f} events", xlim)
    cb = fig.colorbar(mesh, ax=axes[:2], pad=0.01, fraction=0.025)
    cb.set_label("Jet count")
    dmesh = draw(axes[2], d, eta, phi, dnorm, segs,
                 f"Inclusive $-$ original: {d.sum():,.0f} jets, {ev[NOMT] - ev[REF]:,.0f} events", xlim)
    cb2 = fig.colorbar(dmesh, ax=axes[2], pad=0.01, fraction=0.05)
    cb2.set_label("Additional jets ($m_T \\geq$ 100 GeV)")
    cms_label(axes[0], merged, era=era, fontsize=12)
    fig.suptitle(f"1L CR, {tag}, {STAGE_TITLE[stage]} | {JETSETS[jetset]}", fontsize=15, y=1.07)
    note(axes[0], "Red outline: cells vetoed by Summer24Prompt24_RunBCDEFGHI_V1 (jetvetomap). " + status_note(merged, era))
    note(axes[1], "Same colour scale as the original selection.")
    note(axes[2], "Both selections from the same processing pass (identical events processed).")
    save(fig, outdir / f"1l_vs_1l_noMT_{jetset}_{stage}_three_panel")

    # ---- ratio ------------------------------------------------------------
    ok = r >= MIN_REF
    ratio = np.where(ok, n / np.where(ok, r, 1.0), np.nan)
    glob_ratio = n.sum() / r.sum() if r.sum() else np.nan
    finite = ratio[np.isfinite(ratio)]
    vmax = max(np.nanpercentile(finite, 99.5), glob_ratio * 1.2) if finite.size else 2.0
    fig, ax = plt.subplots(figsize=(11.5, 7.4), constrained_layout=True)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgrey")
    mesh = ax.pcolormesh(eta, phi, np.ma.masked_invalid(ratio).T, norm=Normalize(1.0, vmax), cmap=cmap, rasterized=True)
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(segs, colors="red", linewidths=0.7, alpha=0.9))
    ax.set_xlim(*xlim)
    ax.set_ylim(phi[0], phi[-1])
    ax.set_xlabel(r"Jet $\eta$")
    ax.set_ylabel(r"Jet $\phi$")
    ax.set_title(f"Inclusive / original, {STAGE_TITLE[stage]} (overall {glob_ratio:.3f})", fontsize=13, pad=30)
    cb = fig.colorbar(mesh, ax=ax, pad=0.01)
    cb.set_label("Jet count ratio inclusive / original")
    cms_label(ax, merged, era=era, fontsize=12)
    ax.text(0.01, -0.13, f"1L CR, {tag} | {JETSETS[jetset]} | grey: < {MIN_REF} jets in the original selection "
            f"({int((~ok).sum())} of {ok.size} cells)", transform=ax.transAxes, fontsize=9, va="top")
    save(fig, outdir / f"1l_vs_1l_noMT_{jetset}_{stage}_ratio")
    summary.append(f"{era:>3} {jetset:13s} {stage:5s} jets ref {r.sum():10.0f} noMT {n.sum():10.0f} "
                   f"diff {d.sum():9.0f} ratio {glob_ratio:.4f}; events ref {ev[REF]:.0f} noMT {ev[NOMT]:.0f}; "
                   f"ratio cells shown {int(ok.sum())}")


def main():
    merged = load_merged()
    style()
    vm = merged["veto_map"]
    vetoed, eta, phi = vm["vetoed"], vm["eta_edges"], vm["phi_edges"]
    segs = veto_outline(vetoed, eta, phi)
    summary = []
    for era in ["all"] + ERAS:
        outdir = OUT / ("2024C-I" if era == "all" else f"per_era/2024{era}")
        for jetset in JETSETS:
            for stage in ("jvmN1", "nom"):
                make(merged, era, jetset, stage, segs, vetoed, eta, phi, outdir, summary)
    (OUT / "comparison_summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
