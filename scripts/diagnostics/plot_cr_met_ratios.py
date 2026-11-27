#!/usr/bin/env python3
"""PFMET/CaloMET and PuppiMET/CaloMET in 2024 data, QCD and 1L CRs.

Reads <campaign>/plots/merged_histograms.pkl.  The ratios were filled
directly as PFMET/CaloMET and PuppiMET/CaloMET (CRD_METRatio); no histogram
inversion is done here (cf. the old scripts/diagnostics/plot_pf_calo_ratio.py,
which inverted CaloMET/PFMET bins).

Normalisation convention (all 1D ratio plots): y = fraction of events per
unit ratio, i.e. N_bin / (N_total * bin width), where N_total is ALL events
of the stage: in-range bins + overflow (ratio > 50) + invalid denominators
(CaloMET <= 0, counted in CRD_METRatioInvalid).  The integral of the drawn
curve is therefore the fraction of events with 0 <= ratio <= 50.  Overflow
and invalid events are not drawn as bins; their fractions are printed.
Bin edges: 0.02 up to 2, 0.1 up to 5, 0.5 up to 10, 5 up to 50 (5 is an
edge, so the "> 5" fraction is exact).

Also: CRD_METMagnitude 2D (PF vs Calo, PUPPI vs Calo) with log colour.
Output: <campaign>/plots/met_ratios/.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cr_diagnostics_common import (  # noqa: E402
    CAMPAIGN, ERAS, PIPELINES, SHORT, STAGE_TEXT, cms_label, load_merged, save, status_note, style,
)

import matplotlib.pyplot as plt  # noqa: E402

OUT = CAMPAIGN / "plots" / "met_ratios"
RATIOS = {
    "PFMET_over_CaloMET": ("PF $p_T^{miss}$ / Calo $p_T^{miss}$", "PFMET"),
    "PuppiMET_over_CaloMET": ("PUPPI $p_T^{miss}$ / Calo $p_T^{miss}$", "PuppiMET"),
}
PAIRS = {"PFMET_vs_CaloMET": "PF $p_T^{miss}$ [GeV]", "PuppiMET_vs_CaloMET": "PUPPI $p_T^{miss}$ [GeV]"}
STAGE_STYLE = {"pre": dict(ls="--", lw=2.0), "nom": dict(ls="-", lw=2.2)}
COLOR = {"qcd_cr_ldp": "#2a5db0", "susy_1l_cr": "#c0392b"}


def ratio_info(H, ratio, stage):
    h = H["CRD_METRatio"][ratio, stage, :]
    vals = h.values(flow=True)
    edges = h.axes[0].edges
    if vals[0] != 0:
        raise RuntimeError(f"{ratio} {stage}: underflow {vals[0]} (ratio < 0 should be impossible)")
    invalid = float(H["CRD_METRatioInvalid"][ratio, stage])
    inrange, over = vals[1:-1], vals[-1]
    total = inrange.sum() + over + invalid
    n_events = H["CRD_JetN"][stage, :].values(flow=True).sum()
    if total != n_events:
        raise RuntimeError(f"{ratio} {stage}: ratio entries {total} != stage events {n_events}")
    above5 = inrange[edges[:-1] >= 5.0 - 1e-9].sum() + over
    above10 = inrange[edges[:-1] >= 10.0 - 1e-9].sum() + over
    return {
        "edges": edges, "inrange": inrange, "over": over, "invalid": invalid, "total": total,
        "density": inrange / total / np.diff(edges) if total else inrange * 0,
        "f_gt5": above5 / total if total else np.nan,
        "f_gt10": above10 / total if total else np.nan,
        "f_over50": over / total if total else np.nan,
        "f_invalid": invalid / total if total else np.nan,
        "f_lt0p5": inrange[edges[1:] <= 0.5 + 1e-9].sum() / total if total else np.nan,
    }


def pct(x):
    if not np.isfinite(x):
        return "n/a"
    if x == 0:
        return "0"
    return f"{100 * x:.3g}%"


def finish_ratio_axis(ax, xlabel, logx, xmax):
    ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
        ax.set_xlim(0.02, 50)
    else:
        ax.set_xlim(0, xmax)
    ax.axvline(1.0, color="0.5", ls=":", lw=1.2)
    ax.axvline(5.0, color="0.3", ls="-.", lw=1.2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction of events / unit ratio")
    lo, hi = ax.get_ylim()
    ax.set_ylim(max(lo, 1e-7), hi * 300)


def plot_region(merged, era, p, outdir, logx, rows):
    H = merged["hists"][era][p]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5), constrained_layout=True)
    for ax, (ratio, (xlabel, _)) in zip(axes, RATIOS.items()):
        texts = []
        for stage in ("pre", "nom"):
            info = ratio_info(H, ratio, stage)
            ax.stairs(info["density"], info["edges"], color=COLOR[p], label=f"{STAGE_TEXT[stage]} ({info['total']:,.0f} ev.)",
                      **STAGE_STYLE[stage])
            texts.append(f"{stage}: >5 {pct(info['f_gt5'])}, >50 (overflow) {pct(info['f_over50'])}, "
                         f"Calo$\\leq$0: {info['invalid']:.0f}")
            if not logx:
                rows.append([era, p, ratio, stage, int(info["total"]), info["f_gt5"], info["f_gt10"],
                             info["f_over50"], info["f_lt0p5"], int(info["invalid"])])
        finish_ratio_axis(ax, xlabel, logx, 10)
        ax.legend(frameon=False, fontsize=12, loc="upper right", title=PIPELINES[p], title_fontsize=13)
        ax.text(0.98, 0.80, "\n".join(texts), transform=ax.transAxes, ha="right", va="top", fontsize=10)
        if not logx:
            ax.text(0.98, 0.03, "ratio > 10 not shown (see log-x version)", transform=ax.transAxes,
                    ha="right", fontsize=9, color="0.4")
    cms_label(axes[0], merged, era=era, fontsize=13)
    axes[1].text(0.98, 0.66, status_note(merged, era) + "\nnormalised to all events of the stage "
                 "(incl. overflow and invalid);\ny = N$_{bin}$ / (N$_{total}$ $\\times$ bin width)",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=9)
    save(fig, outdir / f"{SHORT[p]}_met_ratios_pre_vs_nom{'_logx' if logx else ''}")


def plot_regions_compared(merged, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5), constrained_layout=True)
    for ax, (ratio, (xlabel, _)) in zip(axes, RATIOS.items()):
        lines = []
        for p in PIPELINES:
            info = ratio_info(merged["hists"]["all"][p], ratio, "nom")
            ax.stairs(info["density"], info["edges"], color=COLOR[p], lw=2.2, label=f"{PIPELINES[p]}")
            lines.append(f"{PIPELINES[p]}: >5 {pct(info['f_gt5'])}, >50 {pct(info['f_over50'])}")
        finish_ratio_axis(ax, xlabel, True, 50)
        ax.legend(frameon=False, fontsize=13, loc="upper right", title="nominal selection")
        ax.text(0.98, 0.80, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=10)
    cms_label(axes[0], merged, fontsize=13)
    axes[1].text(0.98, 0.65, status_note(merged), transform=axes[1].transAxes, ha="right", fontsize=9)
    save(fig, outdir / "qcd_vs_1l_met_ratios_nom_logx")


def plot_per_era(merged, p, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5), constrained_layout=True)
    cmap = plt.get_cmap("viridis", len(ERAS))
    for ax, (ratio, (xlabel, _)) in zip(axes, RATIOS.items()):
        for i, era in enumerate(ERAS):
            info = ratio_info(merged["hists"][era][p], ratio, "nom")
            ax.stairs(info["density"], info["edges"], color=cmap(i), lw=1.8,
                      label=f"2024{era}: >5 {pct(info['f_gt5'])}")
        finish_ratio_axis(ax, xlabel, True, 50)
        ax.legend(frameon=False, fontsize=11, loc="upper right", ncol=2, title=f"{PIPELINES[p]}, nominal")
    cms_label(axes[0], merged, fontsize=13)
    save(fig, outdir / f"{SHORT[p]}_met_ratios_nom_per_era_logx")


def plot_2d(merged, p, outdir):
    H = merged["hists"]["all"][p]["CRD_METMagnitude"]
    for pair, ylabel in PAIRS.items():
        fig, axes = plt.subplots(1, 2, figsize=(18, 7.8), constrained_layout=True)
        vmax = max(H[pair, st, :, :].values().max() for st in ("pre", "nom"))
        norm = LogNorm(vmin=1, vmax=max(vmax, 1))
        for ax, st in zip(axes, ("pre", "nom")):
            h = H[pair, st, :, :]
            v = h.values()
            x, y = h.axes[0].edges, h.axes[1].edges
            mesh = ax.pcolormesh(x, y, np.ma.masked_where(v <= 0, v).T, norm=norm, cmap="viridis", rasterized=True)
            ax.plot([0, 2000], [0, 2000], color="white", ls="--", lw=1.2, label="ratio = 1")
            ax.plot([0, 400], [0, 2000], color="red", ls=":", lw=1.4, label="ratio = 5")
            ax.set_xlim(0, 2000)
            ax.set_ylim(0, 2000)
            ax.set_xlabel("Calo $p_T^{miss}$ [GeV]")
            ax.set_ylabel(ylabel)
            flow = h.values(flow=True).sum() - v.sum()
            ax.set_title(f"{STAGE_TEXT[st]}: {h.values(flow=True).sum():,.0f} events "
                         f"({flow:,.0f} beyond 2 TeV)", fontsize=12, pad=30)
            ax.legend(frameon=False, loc="lower right", fontsize=11, labelcolor="black")
        cbar = fig.colorbar(mesh, ax=axes, pad=0.01, fraction=0.03)
        cbar.set_label("Events")
        cms_label(axes[0], merged, fontsize=12)
        fig.suptitle(f"{PIPELINES[p]}, 2024C$-$I", fontsize=14, y=1.06)
        axes[0].text(0.01, -0.13, status_note(merged), transform=axes[0].transAxes, fontsize=9, va="top")
        save(fig, outdir / f"{SHORT[p]}_{pair}_2d")


def main():
    merged = load_merged()
    style()
    rows = []
    for era in ["all"] + ERAS:
        outdir = OUT / ("2024C-I" if era == "all" else f"per_era/2024{era}")
        for p in PIPELINES:
            plot_region(merged, era, p, outdir, logx=False, rows=rows)
            if era == "all":
                plot_region(merged, era, p, outdir, logx=True, rows=rows)
    plot_regions_compared(merged, OUT / "2024C-I")
    for p in PIPELINES:
        plot_per_era(merged, p, OUT / "2024C-I")
        plot_2d(merged, p, OUT / "2024C-I")
    with open(OUT / "met_ratio_tail_fractions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["era", "region", "ratio", "stage", "events", "frac_gt5", "frac_gt10", "frac_gt50_overflow",
                    "frac_lt0p5", "n_invalid_calomet_le0"])
        w.writerows(rows)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
