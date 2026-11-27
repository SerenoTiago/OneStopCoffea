#!/usr/bin/env python3
"""Bad-jet veto (BJV) N-1 rejection vs N_jets in 2024 data, QCD and 1L CRs.

Data counterpart of the MC plot made by
analysis_products/diagnostics/2026-11-11_run_3_jetvetomap_n-1yield_histograms/
scripts/plot_vetomap_nminus1_vs_njet.py (same N_jets axis -0.5..13.5 with
under/overflow folded into the first/last bin, last bin "13+").

Per N_jets bin:  rejected = 100 * N(bjvRemoved) / N(bjvN1)
                         = 100 * (N(bjvN1) - N(nom)) / N(bjvN1)
with integer event counts and 68% Clopper-Pearson intervals.  N_jets counts
goodJet (pT > 30, |eta| < 2.4, tight ID or exempt): the N-1 selection keeps
the jet-ID-dependent collections, so this is the incremental effect of the
event-level veto, not the effect of keeping vs dropping bad jets.

Also: offending (bad) jet pT, eta, Delta-phi(bad jet, HTmiss) and the number
of bad jets per event for events rejected by the BJV.
Output: <campaign>/plots/bad_jet_veto/.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from hist.intervals import clopper_pearson_interval

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cr_diagnostics_common import (  # noqa: E402
    CAMPAIGN, ERAS, PIPELINES, SHORT, cms_label, load_merged, save, status_note, style,
)

import matplotlib.pyplot as plt  # noqa: E402

OUT = CAMPAIGN / "plots" / "bad_jet_veto"
COLOR = {"qcd_cr_ldp": "#2a5db0", "susy_1l_cr": "#c0392b"}
LOW_STAT = 20  # N-1 events below which a point is drawn hollow
CL = 0.682689


def folded(a):
    a = np.array(a, dtype=float)
    a[1] += a[0]
    a[-2] += a[-1]
    return a[1:-1]


def njet_counts(H):
    jn = H["CRD_JetN"]
    n1 = folded(jn["bjvN1", :].values(flow=True))
    rem = folded(jn["bjvRemoved", :].values(flow=True))
    nom = folded(jn["nom", :].values(flow=True))
    if not np.array_equal(rem, n1 - nom):
        raise RuntimeError("N(bjvRemoved) != N(bjvN1) - N(nom) per N_jets bin")
    return n1, rem, jn.axes["njet"].centers, jn.axes["njet"].edges


def rejection(n1, rem):
    ok = n1 > 0
    r = np.full_like(n1, np.nan)
    lo = np.full_like(n1, np.nan)
    hi = np.full_like(n1, np.nan)
    r[ok] = rem[ok] / n1[ok]
    if ok.any():
        l, h = clopper_pearson_interval(rem[ok], n1[ok], coverage=CL)
        lo[ok], hi[ok] = l, h
    tot = rem.sum() / n1.sum()
    tl, th = clopper_pearson_interval(np.array([rem.sum()]), np.array([n1.sum()]), coverage=CL)
    return r, lo, hi, ok, tot, float(tl[0]), float(th[0])


def plot_njet(merged, era, p, outdir):
    H = merged["hists"][era][p]
    n1, rem, centers, edges = njet_counts(H)
    r, lo, hi, ok, tot, tlo, thi = rejection(n1, rem)
    fig, (ax, axl) = plt.subplots(2, 1, figsize=(9, 8.5), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.06})
    good = ok & (n1 >= LOW_STAT)
    low = ok & (n1 < LOW_STAT)
    c = COLOR[p]
    ax.errorbar(centers[good], 100 * r[good], yerr=[100 * (r - lo)[good], 100 * (hi - r)[good]], fmt="o", ms=7,
                color=c, elinewidth=1.8, capsize=0, label=f"Data, {PIPELINES[p]}")
    if low.any():
        ax.errorbar(centers[low], 100 * r[low], yerr=[100 * (r - lo)[low], 100 * (hi - r)[low]], fmt="o", ms=7,
                    mfc="white", color=c, elinewidth=1.2, capsize=0, label=f"N$-$1 < {LOW_STAT} events")
    ax.axhline(100 * tot, color="0.4", lw=1.3, ls="--",
               label=f"All $N_{{jets}}$: {100 * tot:.2f}$^{{+{100 * (thi - tot):.2f}}}_{{-{100 * (tot - tlo):.2f}}}$%")
    ax.set_ylabel("BJV rejection [%]", fontsize=18)
    # y range from well-populated bins only; low-stat points above the frame are
    # drawn as arrows at the top edge with their raw counts k/N.
    top = np.nanmax(np.where(good, 100 * hi, np.nan)) if good.any() else 10
    ymax = max(5, 1.8 * top)
    ax.set_ylim(0, ymax)
    for i in np.flatnonzero(low & (100 * r > ymax)):
        ax.annotate(f"{int(rem[i])}/{int(n1[i])}", xy=(centers[i], 0.97 * ymax), xytext=(centers[i], 0.84 * ymax),
                    ha="center", fontsize=10, color=c, arrowprops=dict(arrowstyle="->", color=c))
    ax.grid(axis="y", color="0.9")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=13)
    cms_label(ax, merged, era=era, fontsize=14)
    ax.text(0.40, 0.965, f"N$-$1: all cuts except bad-jet veto (jet veto map applied)\n{status_note(merged, era)}",
            transform=ax.transAxes, ha="left", va="top", fontsize=9)
    axl.bar(centers[ok], n1[ok], width=0.9, color="0.7", label="N$-$1 events")
    axl.bar(centers[ok], rem[ok], width=0.9, color=c, alpha=0.6, label="rejected")
    axl.set_yscale("log")
    axl.set_ylabel("Events", fontsize=16)
    axl.yaxis.set_label_coords(-0.09, 0.5)
    ax.yaxis.set_label_coords(-0.09, 0.5)
    axl.set_xlabel("$N_{jets}$ (goodJet: $p_T$>30 GeV, |$\\eta$|<2.4)")
    axl.legend(frameon=False, fontsize=10, loc="upper right", ncol=2)
    ticks = np.arange(int(edges[0] + 0.5), int(edges[-1] + 0.5))
    axl.set_xticks(ticks, [str(t) for t in ticks[:-1]] + [f"{ticks[-1]}+"])
    used = centers[ok]
    axl.set_xlim(used.min() - 0.7, used.max() + 0.7)
    save(fig, outdir / f"{SHORT[p]}_badjetveto_nminus1_rejection_vs_njet")
    rows = [[era, p, int(round(centers[i])), int(n1[i]), int(rem[i]),
             r[i] if ok[i] else "", lo[i] if ok[i] else "", hi[i] if ok[i] else ""] for i in range(len(centers))]
    rows.append([era, p, "all", int(n1.sum()), int(rem.sum()), tot, tlo, thi])
    return rows


def plot_regions_together(merged, outdir):
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for i, p in enumerate(PIPELINES):
        n1, rem, centers, edges = njet_counts(merged["hists"]["all"][p])
        r, lo, hi, ok, tot, _, _ = rejection(n1, rem)
        x = centers[ok] + (i - 0.5) * 0.12
        ax.errorbar(x, 100 * r[ok], yerr=[100 * (r - lo)[ok], 100 * (hi - r)[ok]], fmt="os"[i], ms=7,
                    color=COLOR[p], capsize=0, label=f"{PIPELINES[p]} (all: {100 * tot:.1f}%)")
        ax.axhline(100 * tot, color=COLOR[p], ls="--", lw=1)
    ticks = np.arange(int(edges[0] + 0.5), int(edges[-1] + 0.5))
    ax.set_xticks(ticks, [str(t) for t in ticks[:-1]] + [f"{ticks[-1]}+"])
    ax.set_xlim(1.3, 13.7)
    ax.set_ylim(bottom=0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.set_xlabel("$N_{jets}$")
    ax.set_ylabel("BJV rejection of N$-$1 events [%]", fontsize=18)
    ax.legend(frameon=False, loc="upper left", fontsize=13)
    ax.grid(axis="y", color="0.9")
    cms_label(ax, merged, fontsize=14)
    ax.text(0.98, 0.04, status_note(merged) + "; 68% CP intervals", transform=ax.transAxes, ha="right", fontsize=10)
    save(fig, outdir / "qcd_vs_1l_badjetveto_nminus1_rejection_vs_njet")


def plot_per_era(merged, p, outdir):
    fig, ax = plt.subplots(figsize=(10, 6.5))
    cmap = plt.get_cmap("viridis", len(ERAS))
    for i, era in enumerate(ERAS):
        n1, rem, centers, edges = njet_counts(merged["hists"][era][p])
        r, lo, hi, ok, tot, _, _ = rejection(n1, rem)
        sel = ok & (n1 >= LOW_STAT)
        x = centers[sel] + (i - 3) * 0.08
        ax.errorbar(x, 100 * r[sel], yerr=[100 * (r - lo)[sel], 100 * (hi - r)[sel]], fmt="o", ms=5,
                    color=cmap(i), capsize=0, label=f"2024{era} ({100 * tot:.1f}%)")
    ticks = np.arange(int(edges[0] + 0.5), int(edges[-1] + 0.5))
    ax.set_xticks(ticks, [str(t) for t in ticks[:-1]] + [f"{ticks[-1]}+"])
    ax.set_xlim(1.3, 13.7)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
    ax.set_xlabel("$N_{jets}$")
    ax.set_ylabel("BJV rejection of N$-$1 events [%]", fontsize=18)
    ax.legend(frameon=False, ncol=4, fontsize=11, loc="upper left")
    ax.grid(axis="y", color="0.9")
    cms_label(ax, merged, fontsize=14)
    ax.text(0.98, 0.04, f"{PIPELINES[p]}; bins with N$-$1 < {LOW_STAT} events not shown; 68% CP",
            transform=ax.transAxes, ha="right", fontsize=10)
    save(fig, outdir / f"{SHORT[p]}_badjetveto_rejection_vs_njet_per_era")


def plot_bad_jets(merged, outdir):
    specs = [("CRD_BadJetPt", "Offending jet $p_T$ [GeV]", True, True),
             ("CRD_BadJetEta", "Offending jet $\\eta$", False, False),
             ("CRD_BadJetDPhiHTMiss", "$\\Delta\\phi$(offending jet, $H_T^{miss}$)", False, False),
             ("CRD_NBadJets", "Number of offending jets per rejected event", False, False)]
    for name, xlabel, logx, logy_extra in specs:
        fig, (ax, axn) = plt.subplots(1, 2, figsize=(17, 6.5), constrained_layout=True)
        for p in PIPELINES:
            h = merged["hists"]["all"][p][name]
            vals = h["bjvRemoved", :].values(flow=True)
            # identity: bad jets only exist in BJV-rejected events at the bjvN1 stage
            if not np.array_equal(h["bjvN1", :].values(flow=True), vals) and name != "CRD_NBadJets":
                raise RuntimeError(f"{name}: bjvN1 bad jets != bjvRemoved bad jets")
            edges = h.axes[1].edges
            inrange = vals[1:-1]
            under, over = vals[0], vals[-1]
            total = vals.sum()
            unit = "events" if name == "CRD_NBadJets" else "jets"
            label = f"{PIPELINES[p]}: {total:,.0f} {unit}" + (f" (overflow {over:,.0f})" if over else "")
            ax.stairs(inrange, edges, color=COLOR[p], lw=2, label=label)
            axn.stairs(inrange / total / np.diff(edges) if name != "CRD_NBadJets" else inrange / total,
                       edges, color=COLOR[p], lw=2, label=PIPELINES[p])
            if under:
                raise RuntimeError(f"{name}: unexpected underflow {under}")
        for a in (ax, axn):
            a.set_xlabel(xlabel)
            a.set_yscale("log")
            if logx:
                a.set_xscale("log")
        if name == "CRD_NBadJets":
            ax.set_xlim(0.5, 6.5)
            axn.set_xlim(0.5, 6.5)
        ax.set_ylabel("Jets / bin" if name != "CRD_NBadJets" else "Events / bin")
        axn.set_ylabel("Fraction / unit of x" if name != "CRD_NBadJets" else "Fraction of rejected events")
        ax.legend(frameon=False, fontsize=12, loc="upper right")
        axn.legend(frameon=False, fontsize=12, loc="upper right")
        ax.set_ylim(top=ax.get_ylim()[1] * 20)
        axn.set_ylim(top=axn.get_ylim()[1] * 20)
        cms_label(ax, merged, fontsize=13)
        axn.text(0.02, 0.96, "Events rejected by the bad-jet veto (bjvRemoved)\noffending jet: $p_T$>30 GeV, |$\\eta$|<5,\n"
                 "fails tight ID and not within $\\Delta R$<0.4 of e/$\\mu$/$\\gamma$/iso. track",
                 transform=axn.transAxes, va="top", fontsize=10)
        ax.text(0.02, 0.03, status_note(merged), transform=ax.transAxes, fontsize=9)
        save(fig, outdir / f"offending_{name.replace('CRD_', '')}")


def main():
    merged = load_merged()
    style()
    table = []
    for era in ["all"] + ERAS:
        outdir = OUT / ("2024C-I" if era == "all" else f"per_era/2024{era}")
        for p in PIPELINES:
            table += plot_njet(merged, era, p, outdir)
    plot_regions_together(merged, OUT / "2024C-I")
    for p in PIPELINES:
        plot_per_era(merged, p, OUT / "2024C-I")
    plot_bad_jets(merged, OUT / "2024C-I")
    with open(OUT / "badjetveto_nminus1_rejection_vs_njet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["era", "region", "njet", "nminus1_events", "rejected_events", "frac_rejected",
                    "cp68_lo", "cp68_hi"])
        w.writerows(table)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
