#!/usr/bin/env python3
"""Jet veto map survival efficiency versus event minDelta-phi (2026-11-29).

Reads <campaign>/plots/merged_histograms.pkl (verify_cr_campaign.py) and
``CRD_MinDPhi`` [stage, mindphi] (event counts).  Per control region and per
minDelta-phi interval of the jet veto map heatmaps
(plot_cr_mindphi_jet_veto_map.intervals):

    efficiency = N(nom) / N(jvmN1),  rejection = N(jvmRemoved) / N(jvmN1)

with Clopper-Pearson 68.3% intervals (the nominal events are a subset of
the N-1 events).  Intervals outside the region a CR's Delta-phi cut allows
are shaded, not plotted; zero-denominator intervals get no point (empty
efficiency in the CSV).  With the default (fine) 1L intervals, the inclusive
interval minDelta-phi >= 1.00 is drawn in its own panel, not as a 0.05 bin;
with CRDIAG_1L_INTERVALS=wide the x axis covers the whole range up to pi.

Checks (exit 1 on failure): per CR, the interval sums of N-1 / nominal /
removed equal the CRD_MinDPhi stage totals and the campaign yields (the
SelectOnColumns N-1 count of jet_veto_map and the final cutflow count), and
removed = N-1 - nominal in every interval.

Output: <campaign>/plots/jet_veto_map/efficiency/{png,pdf}/ and
jvm_survival_efficiency.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import hist.intervals
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cr_diagnostics_common import CR_DIR, PIPELINES, cms_label, era_root, load_merged, save_png_pdf, style  # noqa: E402
from cr_mindphi_kinematic_checks import MINDPHI_RANGE  # noqa: E402
from plot_cr_mindphi_jet_veto_map import BIN, LAST_BIN, MINDPHI, intervals  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

OUT = era_root("all") / "jet_veto_map" / "efficiency"
COLOR = {"susy_1l_cr": "tab:blue", "qcd_cr_ldp": "tab:orange"}


def table(merged, p):
    """One row per heatmap interval of CR p."""
    md = merged["hists"]["all"][p]["CRD_MinDPhi"]
    n1, nom, rem = (md[st, :].values() for st in ("jvmN1", "nom", "jvmRemoved"))
    rows = []
    for first, last, label, tag in intervals(p):
        sl = slice(first, last + 1)
        a, k, r = n1[sl].sum(), nom[sl].sum(), rem[sl].sum()
        lo = first * BIN
        if last == LAST_BIN:  # 1L: the last stored bin [3.10, 3.15) ends at pi
            hi, high_inclusive = np.pi, True
        else:  # QCD last interval ends at the CR limit 0.50, inclusive
            hi = round(min((last + 1) * BIN, MINDPHI_RANGE[p][1]), 2)
            high_inclusive = hi == MINDPHI_RANGE[p][1]
        eff = k / a if a else np.nan
        err = hist.intervals.clopper_pearson_interval(np.array([k]), np.array([a]))[:, 0] if a else [np.nan, np.nan]
        rows.append({
            "control_region": CR_DIR[p], "interval": label.replace("$\\leq$", "<=").replace("$\\geq$", ">=")
            .replace(MINDPHI, "minDphi"), "tag": tag, "mindphi_low": round(lo, 2), "mindphi_high": hi,
            "high_inclusive": high_inclusive, "n_minus_1": int(a), "nominal": int(k), "removed": int(r),
            "efficiency": eff, "eff_low": err[0], "eff_high": err[1],
            "rejection_fraction": r / a if a else np.nan,
        })
    return rows


def validate(merged, p, rows):
    md = merged["hists"]["all"][p]["CRD_MinDPhi"]
    flow = merged["flows"]["all"][p]
    totals = {st: md[st, :].values(flow=True).sum() for st in ("jvmN1", "nom", "jvmRemoved")}
    yields = {"jvmN1": flow["n_minus_one"]["jet_veto_map"], "nom": flow["cutflow"][flow["cuts"][-1]]}
    sums = {"jvmN1": sum(r["n_minus_1"] for r in rows), "nom": sum(r["nominal"] for r in rows),
            "jvmRemoved": sum(r["removed"] for r in rows)}
    checks = {
        "interval sums == CRD_MinDPhi totals": all(sums[st] == totals[st] for st in sums),
        "N-1 sum == campaign jet_veto_map N-1 yield": sums["jvmN1"] == yields["jvmN1"],
        "nominal sum == campaign nominal yield": sums["nom"] == yields["nom"],
        "removed == N-1 - nominal in every interval": all(r["removed"] == r["n_minus_1"] - r["nominal"] for r in rows),
    }
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {CR_DIR[p]}: {name}  (N-1 {sums['jvmN1']}, nominal {sums['nom']}, "
              f"removed {sums['jvmRemoved']}; campaign N-1 {yields['jvmN1']}, nominal {yields['nom']})")
    return all(checks.values())


def draw(axes, rows, p, label=None, offset=0.0):
    """Points with horizontal bars spanning each interval; >= 1.00 in axes[1]."""
    ax_main, ax_incl = axes
    for r in rows:
        if not np.isfinite(r["efficiency"]):
            continue
        yerr = [[r["efficiency"] - r["eff_low"]], [r["eff_high"] - r["efficiency"]]]
        if r["tag"].startswith("ge_"):
            ax_incl.errorbar([0.5 + offset], [r["efficiency"]], yerr=yerr, fmt="o", color=COLOR[p], ms=5, capsize=3)
            continue
        x = 0.5 * (r["mindphi_low"] + r["mindphi_high"])
        ax_main.errorbar([x + offset], [r["efficiency"]], yerr=yerr, xerr=[[x - r["mindphi_low"]], [r["mindphi_high"] - x]],
                         fmt="o", color=COLOR[p], ms=5, capsize=2, label=label)
        label = None


def shade_inaccessible(ax, p, xmax):
    lo, hi = MINDPHI_RANGE[p]
    kw = dict(facecolor="0.9", hatch="//", edgecolor="0.6", lw=0.5, zorder=0)
    if lo > 0.0:
        ax.axvspan(0.0, lo, **kw, label="inaccessible ($\\Delta\\phi$ selection)")
    if hi < xmax:
        ax.axvspan(hi, xmax, **kw, label="inaccessible ($\\Delta\\phi$ selection)")


def figure(merged, pipelines, title, all_rows, ylim):
    # A separate panel only for the fine 1L binning's inclusive minDelta-phi >= 1.00
    # interval; with intervals up to pi, the x axis covers the whole range.
    plotted = [r for p in pipelines for r in all_rows[p]]
    with_incl = any(r["tag"].startswith("ge_") for r in plotted)
    xmax = np.pi if any(r["mindphi_high"] > 1.0 and not r["tag"].startswith("ge_") for r in plotted) else 1.0
    fig, axes = plt.subplots(1, 2 if with_incl else 1, figsize=(12 if with_incl else 10.5, 7.5),
                             gridspec_kw={"width_ratios": [6, 1]} if with_incl else None,
                             sharey=True, constrained_layout=True)
    axes = list(np.atleast_1d(axes)) + ([None] if not with_incl else [])
    for p in pipelines:
        if len(pipelines) == 1:
            shade_inaccessible(axes[0], p, xmax)
        draw(axes, all_rows[p], p, label=PIPELINES[p], offset=0.0)
    ax = axes[0]
    ax.set_xlim(0.0, xmax)
    ax.set_ylim(*ylim)
    ax.set_xlabel(f"Event {MINDPHI}")
    ax.set_ylabel("JVM survival efficiency  N(nom) / N(N$-$1)", fontsize=20)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=12, frameon=False)
    cms_label(ax, merged, fontsize=12)
    ax.set_title(title, fontsize=13, pad=28)
    lumi = merged["lumi"]["effective"]
    ax.text(0.01, -0.12, f"2024C$-$I JetMET data, $L_{{eff}}$ = {lumi:.3f} fb$^{{-1}}$; "
            "Clopper$-$Pearson 68.3% intervals; horizontal bars: interval width",
            transform=ax.transAxes, fontsize=10, va="top")
    if with_incl:
        axi = axes[1]
        axi.set_xlim(0, 1)
        axi.set_xticks([0.5], [f"{MINDPHI}\n$\\geq$ 1.00"])
        axi.tick_params(axis="x", labelsize=11)
        axi.grid(alpha=0.3)
        axi.set_title("1L inclusive", fontsize=11, pad=28)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pipelines", nargs="+", default=list(PIPELINES), choices=list(PIPELINES),
                    help="control regions of the standalone figures (the overlay and the CSV always have both)")
    args = ap.parse_args()
    merged = load_merged()
    if merged["lumi"] is None:
        sys.exit("no luminosity in merged_histograms.pkl")
    style()
    rows = {p: table(merged, p) for p in PIPELINES}
    ok = all(validate(merged, p, rows[p]) for p in PIPELINES)

    effs = [r[k] for rs in rows.values() for r in rs for k in ("eff_low", "eff_high") if np.isfinite(r[k])]
    ylim = (max(0.0, min(effs) - 0.05), min(1.02, max(effs) + 0.05))
    for p in args.pipelines:
        fig = figure(merged, [p], f"{PIPELINES[p]} | jet veto map survival vs event {MINDPHI}", rows, ylim)
        save_png_pdf(fig, OUT, f"{CR_DIR[p]}_jvm_survival_efficiency_vs_mindphi")
    fig = figure(merged, list(PIPELINES), f"1L CR and QCD CR | jet veto map survival vs event {MINDPHI}", rows, ylim)
    save_png_pdf(fig, OUT, "1L_CR_QCD_CR_jvm_survival_efficiency_vs_mindphi")

    fields = ["control_region", "interval", "mindphi_low", "mindphi_high", "high_inclusive", "n_minus_1",
              "nominal", "removed", "efficiency", "eff_low", "eff_high", "rejection_fraction"]
    with open(OUT / "jvm_survival_efficiency.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for p in PIPELINES:
            for r in rows[p]:
                w.writerow({k: (f"{v:.6f}" if isinstance(v, float) and np.isfinite(v) else
                                ("" if isinstance(v, float) else v)) for k, v in r.items()})
    print("wrote", OUT)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
