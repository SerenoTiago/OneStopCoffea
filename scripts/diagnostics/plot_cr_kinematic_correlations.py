#!/usr/bin/env python3
"""Event-count correlations of MET, HTmiss and HT at the nominal selection of
each control region (2026-11-29).

Reads <campaign>/plots/merged_histograms.pkl (verify_cr_campaign.py) and the
CRDetectorDiagnostic histograms ``CRD_METvsHTMiss`` [met, htmiss, met_pt],
``CRD_METvsHT`` [met, ht, met_pt] and ``CRD_HTMissVsHT`` [ht, htmiss]: 25 GeV
bins over [0, 1500) GeV, unweighted event counts, logarithmic colour scale,
dashed y = x.  Events outside the plotted range (flow bins) are counted in
the annotation.  MET definitions: Type-1 PUPPI MET (analysis nominal), the
stored NanoAOD PUPPI MET, NanoAOD PF MET and NanoAOD Calo MET.

Output: <root>/kinematic_correlations/{met_vs_htmiss,met_vs_ht,htmiss_vs_ht}/
<CR>/{png,pdf}/, <root> = <campaign>/plots (2024C-I) or
<campaign>/plots/per_era/2024<X> (--eras).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cr_diagnostics_common import (  # noqa: E402
    CR_DIR, PIPELINES, cms_label, era_root, load_merged, save_png_pdf, status_note, style,
)

import matplotlib.pyplot as plt  # noqa: E402

MET_LABEL = {
    "PuppiMET_Type1": "Type-1 PUPPI $p_T^{miss}$ (nominal)",
    "PuppiMET_NanoAOD": "PUPPI $p_T^{miss}$ (NanoAOD)",
    "PFMET": "PF $p_T^{miss}$ (NanoAOD)",
    "CaloMET": "Calo $p_T^{miss}$ (NanoAOD)",
}
HTMISS, HT = r"$H_T^{miss}$ [GeV]", r"$H_T$ [GeV]"


def plot(h2, xlabel, ylabel, title, merged, era):
    """h2: 2D hist (x, y) with flow bins."""
    values = h2.values()
    total = h2.values(flow=True).sum()
    outside = total - values.sum()
    xe, ye = h2.axes[0].edges, h2.axes[1].edges
    fig, ax = plt.subplots(figsize=(10.5, 9), constrained_layout=True)
    masked = np.ma.masked_where(values <= 0, values)
    mesh = ax.pcolormesh(xe, ye, masked.T, norm=LogNorm(vmin=1, vmax=max(values.max(), 10)),
                         cmap="viridis", rasterized=True)
    lim = (xe[0], xe[-1])
    ax.plot(lim, lim, ls="--", color="black", lw=1.2, label="$y = x$")
    ax.set_xlim(*lim)
    ax.set_ylim(ye[0], ye[-1])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left", fontsize=12, frameon=False)
    fig.colorbar(mesh, ax=ax, pad=0.01).set_label("Events")
    cms_label(ax, merged, era=era, fontsize=12)
    ax.set_title(title, fontsize=13, pad=30)
    ax.text(0.0, -0.12, f"{status_note(merged, era)}; {total:,.0f} events, "
            f"{outside:,.0f} outside the plotted range (0$-$1500 GeV)",
            transform=ax.transAxes, fontsize=10, va="top")
    return fig


def make(merged, era, p):
    H = merged["hists"][era][p]
    root = era_root(era) / "kinematic_correlations"
    cr = CR_DIR[p]
    region = f"{PIPELINES[p]}, nominal selection"
    for met, label in MET_LABEL.items():
        fig = plot(H["CRD_METvsHTMiss"][met, :, :], HTMISS, f"{label} [GeV]",
                   f"{region} | {label} vs $H_T^{{miss}}$", merged, era)
        save_png_pdf(fig, root / "met_vs_htmiss" / cr, f"{cr}_{met}_vs_HTmiss")
        fig = plot(H["CRD_METvsHT"][met, :, :], HT, f"{label} [GeV]",
                   f"{region} | {label} vs $H_T$", merged, era)
        save_png_pdf(fig, root / "met_vs_ht" / cr, f"{cr}_{met}_vs_HT")
    fig = plot(H["CRD_HTMissVsHT"], HT, HTMISS, f"{region} | $H_T^{{miss}}$ vs $H_T$", merged, era)
    save_png_pdf(fig, root / "htmiss_vs_ht" / cr, f"{cr}_HTmiss_vs_HT")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eras", nargs="+", default=["all"],
                    help="'all' (2024C-I, default) and/or single eras, e.g. C D")
    args = ap.parse_args()
    merged = load_merged()
    style()
    for era in args.eras:
        for p in PIPELINES:
            make(merged, era, p)
    print("wrote", [str(era_root(e) / "kinematic_correlations") for e in args.eras])


if __name__ == "__main__":
    main()
