#!/usr/bin/env python3
"""Selection-stage yield summary for the Run-3 2024 CR diagnostic campaign.

Reads <campaign>/plots/merged_histograms.pkl (verify_cr_campaign.py).  For
each control region, combined 2024 and per era: event counts at every stage,
jet-veto-map rejection N(jvmRemoved)/N(jvmN1), bad-jet-veto rejection
N(bjvRemoved)/N(bjvN1) with 68% Clopper-Pearson intervals, and yields per
fb^-1 of effective luminosity.  Stage identities are re-checked.

Outputs in <campaign>/plots/selection_summaries/: stage_summary.csv,
stage_summary.md and a per-era rejection / yield figure.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from hist.intervals import clopper_pearson_interval

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cr_diagnostics_common import (  # noqa: E402
    CAMPAIGN, ERAS, PIPELINES, STAGES, cms_label, load_merged, save, status_note, style,
)

import matplotlib.pyplot as plt  # noqa: E402

OUT = CAMPAIGN / "plots" / "selection_summaries"


def counts(merged, key, p):
    jn = merged["hists"][key][p]["CRD_JetN"]
    return {st: int(round(jn[st, :].values(flow=True).sum())) for st in STAGES}


def frac(k, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    lo, hi = clopper_pearson_interval(np.array([k]), np.array([n]), coverage=0.682689)
    return k / n, float(lo[0]), float(hi[0])


def main():
    merged = load_merged()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, problems = [], []
    for p in PIPELINES:
        for key in ["all"] + ERAS:
            n = counts(merged, key, p)
            if n["jvmRemoved"] != n["jvmN1"] - n["nom"]:
                problems.append(f"{key} {p}: jvmRemoved identity")
            if n["bjvRemoved"] != n["bjvN1"] - n["nom"]:
                problems.append(f"{key} {p}: bjvRemoved identity")
            lumi = merged["lumi"]["effective"] if key == "all" else merged["lumi"]["per_era"][key]
            done = merged["completeness"]["all"] if key == "all" else merged["completeness"]["per_era"][key]
            jvm = frac(n["jvmRemoved"], n["jvmN1"])
            bjv = frac(n["bjvRemoved"], n["bjvN1"])
            both = frac(n["pre"] - n["nom"], n["pre"])
            rows.append({
                "region": p, "era": "2024C-I" if key == "all" else f"2024{key}",
                "L_eff_fb": round(lumi, 3), "events_processed_frac": round(done, 6),
                **{f"N_{st}": n[st] for st in STAGES},
                "jvm_rejection": jvm[0], "jvm_rej_lo68": jvm[1], "jvm_rej_hi68": jvm[2],
                "bjv_rejection": bjv[0], "bjv_rej_lo68": bjv[1], "bjv_rej_hi68": bjv[2],
                "jvm_or_bjv_rejection_of_pre": both[0],
                "N_nom_per_fb": n["nom"] / lumi, "N_pre_per_fb": n["pre"] / lumi,
            })
    if problems:
        sys.exit("stage identity violated: " + "; ".join(problems))

    with open(OUT / "stage_summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    md = ["# Selection-stage summary (event counts, unweighted data)", "",
          f"Effective luminosity {merged['lumi']['effective']:.3f} fb^-1 "
          f"(certified 2024C-I {merged['lumi']['certified_C_to_I']:.3f} fb^-1); "
          f"{100 * merged['completeness']['all']:.4f}% of input events processed.", "",
          "Rejections: JVM = N(jvmRemoved)/N(jvmN1); BJV = N(bjvRemoved)/N(bjvN1); 68% Clopper-Pearson.", ""]
    for p, title in PIPELINES.items():
        md += [f"## {title.replace('$\\Delta\\phi$', 'Δφ')}", "",
               "| era | L_eff [fb^-1] | pre | jvmN1 | bjvN1 | nom | jvmRemoved | bjvRemoved | JVM rej. [%] | BJV rej. [%] | nom / fb^-1 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            if r["region"] != p:
                continue
            md.append(
                f"| {r['era']} | {r['L_eff_fb']:.2f} | {r['N_pre']} | {r['N_jvmN1']} | {r['N_bjvN1']} | {r['N_nom']} | "
                f"{r['N_jvmRemoved']} | {r['N_bjvRemoved']} | "
                f"{100 * r['jvm_rejection']:.2f} (+{100 * (r['jvm_rej_hi68'] - r['jvm_rejection']):.2f}/-{100 * (r['jvm_rejection'] - r['jvm_rej_lo68']):.2f}) | "
                f"{100 * r['bjv_rejection']:.2f} (+{100 * (r['bjv_rej_hi68'] - r['bjv_rejection']):.2f}/-{100 * (r['bjv_rejection'] - r['bjv_rej_lo68']):.2f}) | "
                f"{r['N_nom_per_fb']:.0f} |")
        md.append("")
    md.append("Identities checked for every row: N(jvmRemoved) = N(jvmN1) - N(nom); N(bjvRemoved) = N(bjvN1) - N(nom).")
    (OUT / "stage_summary.md").write_text("\n".join(md) + "\n")

    # ---- per-era figure ---------------------------------------------------
    style()
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True, gridspec_kw={"hspace": 0.08})
    x = np.arange(len(ERAS))
    colors = {"qcd_cr_ldp": "#1f77b4", "susy_1l_cr": "#d62728"}
    markers = {"qcd_cr_ldp": "o", "susy_1l_cr": "s"}
    for i, p in enumerate(PIPELINES):
        er = [r for r in rows if r["region"] == p and r["era"] != "2024C-I"]
        tot = next(r for r in rows if r["region"] == p and r["era"] == "2024C-I")
        off = (i - 0.5) * 0.15
        for ax, kind in ((axes[0], "jvm"), (axes[1], "bjv")):
            y = np.array([100 * r[f"{kind}_rejection"] for r in er])
            lo = y - np.array([100 * r[f"{kind}_rej_lo68"] for r in er])
            hi = np.array([100 * r[f"{kind}_rej_hi68"] for r in er]) - y
            ax.errorbar(x + off, y, yerr=[lo, hi], fmt=markers[p], color=colors[p], ms=7, capsize=0,
                        label=f"{PIPELINES[p]} (2024C$-$I: {100 * tot[f'{kind}_rejection']:.1f}%)")
            ax.axhline(100 * tot[f"{kind}_rejection"], color=colors[p], ls="--", lw=1)
        y = np.array([r["N_nom_per_fb"] for r in er])
        err = np.sqrt([r["N_nom"] for r in er]) / np.array([r["L_eff_fb"] for r in er])
        axes[2].errorbar(x + off, y, yerr=err, fmt=markers[p], color=colors[p], ms=7, capsize=0, label=PIPELINES[p])
        axes[2].axhline(tot["N_nom_per_fb"], color=colors[p], ls="--", lw=1)
    axes[0].set_ylabel("JVM rejection [%]", fontsize=17)
    axes[1].set_ylabel("BJV rejection [%]", fontsize=17)
    axes[2].set_ylabel("Nominal events / fb$^{-1}$", fontsize=17)
    axes[2].set_ylim(500, 4000)
    axes[2].set_yscale("log")
    axes[2].set_xticks(x, [f"2024{e}" for e in ERAS])
    for ax in axes:
        ax.legend(fontsize=11, loc="center right", frameon=False)
        ax.grid(axis="y", color="0.9")
    axes[1].legend(fontsize=11, loc="upper left", frameon=False)
    for ax in axes[:2]:
        ax.set_ylim(bottom=0)
        top = ax.get_ylim()[1]
        ax.set_ylim(0, top * 1.35)
    cms_label(axes[0], merged)
    axes[2].text(0.0, -0.22, status_note(merged) + "; rejection = N(removed)/N(N$-$1); errors: 68% CP (top two), Poisson (bottom)",
                 transform=axes[2].transAxes, fontsize=10)
    save(fig, OUT / "per_era_rejection_and_yield")
    print((OUT / "stage_summary.md").read_text())


if __name__ == "__main__":
    main()
