#!/usr/bin/env python3
"""Pulls of the independent (odd -> even) 174-search-bin lost-lepton MC closure.

Reads closure_search_bins.csv written by plot_lost_lepton_independent_mc_closure.py
(no reprocessing) and computes per search bin

    pull_i = (Pred_i - Exp_i) / sqrt(var(Pred_i) + var(Exp_i))

with var(Pred_i) = prediction_stat^2 (TF from odd events plus even 1l CR, full
first-order propagation) and var(Exp_i) = expectation_stat^2 (even 0L sumw2).
Prediction and expectation come from disjoint events, so they carry no
covariance; with one TF per search bin, different search bins share no input
either, so this is the diagonal of the closure covariance and the pulls are
mutually independent.

Bins with an undefined TF (N1l_odd <= 0) are omitted, as in the closure plot.
"Sparse" is the closure-plot definition: ratio undefined, ratio stat. >= 0.2,
or TF relative stat. >= 0.5.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import mplhep
import numpy as np

from plot_lost_lepton_independent_mc_closure import OUT, SPARSE_TF
from plot_lost_lepton_mc_closure import MEANINGFUL

from analyzer.postprocessing.hadronic_susy import _search_bin_boundaries
from analyzer.postprocessing.plots.common import PlotConfiguration
from analyzer.postprocessing.plots.utils import saveFigVariants

PULL_RANGE = 5.0
TITLE = "Lost lepton (W+jets, $t\\bar{t}$, single top)\nIndependent MC closure (odd TF $\\rightarrow$ even)"
PULL_TEXT = r"pull = (Pred $-$ Exp) / $\sqrt{\sigma^2_{\rm Pred} + \sigma^2_{\rm Exp}}$"
PULL_TEXT_LOWER = r"pull = (pred $-$ exp) / $\sqrt{\sigma^2_{\rm pred} + \sigma^2_{\rm exp}}$"  # main (unsplit) plots


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--closure-dir", type=Path, default=OUT)
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: --closure-dir")
    return parser.parse_args()


def load(path):
    rows = list(csv.DictReader(path.open()))
    col = {k: np.array([float(r[k]) for r in rows]) for k in ("bin", "N1L_odd", "TF_odd", "TF_odd_stat", "prediction", "prediction_stat",
                                                              "expectation", "expectation_stat", "ratio", "ratio_stat")}
    col["bin"] = col["bin"].astype(int)
    if not np.array_equal(col["bin"], np.arange(1, 175)):
        raise ValueError("closure CSV is not search bins 1..174")
    return rows, col


def save(fig, ax, out, lumi):
    meta = [{"sample_type": "MC", "era": {"name": "2024", "lumi": round(lumi, 2), "energy": 13.6}}]
    saveFigVariants(fig, ax, out, meta, plot_configuration=PlotConfiguration(cms_text="Preliminary", cms_text_pos=0, image_type=[".png", ".pdf"],
                                                                                lumi_text=f"2024, {lumi:.1f} fb$^{{-1}}$ (13.6 TeV)"),
                    metadata={"plot": out.name, "pull": PULL_TEXT}, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_vs_bin(c, pull, defined, sparse, out, lumi, split=True):
    plt.style.use(mplhep.style.CMS)
    fig, ax = plt.subplots(figsize=(20, 8))
    major, minor, njet_labels, b_labels = _search_bin_boundaries()
    for x in minor:
        ax.axvline(x, color="black", linestyle=":", linewidth=1.0, zorder=0)
    for x in major:
        ax.axvline(x, color="black", linestyle=(0, (4, 4)), linewidth=1.0, zorder=0)
    ax.axhspan(-2, 2, color="#fdd49e", alpha=0.5, zorder=0, linewidth=0)
    ax.axhspan(-1, 1, color="#a1d99b", alpha=0.6, zorder=0, linewidth=0)
    ax.axhline(0.0, color="black", linewidth=1.0)
    for y in (-3, 3):
        ax.axhline(y, color="0.5", linestyle="--", linewidth=0.8)
    x = c["bin"]
    clipped = np.clip(pull, -PULL_RANGE + 0.25, PULL_RANGE - 0.25)
    inside = np.abs(pull) <= PULL_RANGE - 0.25
    groups = ((defined & ~sparse, "black"), (defined & sparse, "white")) if split else ((defined, "black"),)
    for sel, face in groups:
        ax.plot(x[sel & inside], pull[sel & inside], "o", color="black", markerfacecolor=face, markersize=6, linestyle="none")
        for sign, marker in ((1, "^"), (-1, "v")):
            mark = sel & ~inside & (np.sign(pull) == sign)
            ax.plot(x[mark], clipped[mark], marker, color="black", markerfacecolor=face, markersize=9, linestyle="none")
    # TF undefined (N1l_odd <= 0) or pull undefined (Pred = Exp = 0 with zero uncertainty): omitted.
    for b in x[~defined]:
        ax.axvspan(b - 0.5, b + 0.5, facecolor="none", edgecolor="0.5", hatch="///", linewidth=0.0)
    ax.set_xlim(0.5, 174.5)
    ax.set_ylim(-PULL_RANGE, PULL_RANGE + 2.2)
    for xpos, text in njet_labels:
        ax.text(xpos, PULL_RANGE + 2.0, text, ha="center", va="top", fontsize=12)
    ax.text(4.0, PULL_RANGE + 1.2, r"$N_{\mathrm{b-jet}}$", ha="left", va="top", fontsize=10)
    for xpos, text in b_labels:
        ax.text(xpos, PULL_RANGE + 0.7, text, ha="center", va="top", fontsize=10)
    ax.set_xticks(np.arange(20, 180, 20))
    ax.set_xlabel("Search region bin number")
    ax.set_ylabel("Pull")
    if split:
        handles = [matplotlib.lines.Line2D([], [], marker="o", color="black", linestyle="none", label="Non-sparse bin"),
                   matplotlib.lines.Line2D([], [], marker="o", color="black", markerfacecolor="white", linestyle="none",
                                           label=f"Sparse (ratio unc. $\\geq$ {MEANINGFUL} or TF rel. unc. $\\geq$ {SPARSE_TF})")]
    else:
        handles = [matplotlib.lines.Line2D([], [], marker="o", color="black", linestyle="none", label="pull of search bin")]
    handles += [matplotlib.patches.Patch(facecolor="#a1d99b", alpha=0.6, label=r"$|$pull$|$ < 1"),
               matplotlib.patches.Patch(facecolor="#fdd49e", alpha=0.5, label=r"$|$pull$|$ < 2"),
               matplotlib.patches.Patch(facecolor="none", edgecolor="0.5", hatch="///", label="TF or pull undefined")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=14,
              title=TITLE + "\n" + (PULL_TEXT if split else PULL_TEXT_LOWER), title_fontsize=13)
    save(fig, ax, out, lumi)


def plot_distribution(pull, defined, sparse, out, lumi, stats, split=True):
    plt.style.use(mplhep.style.CMS)
    fig, ax = plt.subplots(figsize=(12, 10))
    edges = np.arange(-PULL_RANGE, PULL_RANGE + 1e-9, 0.5)
    width = edges[1] - edges[0]
    centers = 0.5 * (edges[1:] + edges[:-1])
    groups = [(defined, "All valid bins", "#2166ac", dict(histtype="step", linewidth=2.0))]
    if split:
        groups.append((defined & ~sparse, "Non-sparse bins", "#b2182b", dict(histtype="stepfilled", alpha=0.35)))
    for sel, label, color, kw in groups:
        values = np.clip(pull[sel], edges[0] + 1e-9, edges[-1] - 1e-9)  # outside the range folded into the edge bins
        s = stats[label]
        stat_text = (f"{label}: N = {s['n']}, mean = {s['mean']:+.2f}, STD = {s['std']:.2f}" if split
                     else f"{label}: N = {s['n']}\nMean = {s['mean']:+.2f}, STD = {s['std']:.2f}")
        ax.hist(values, bins=edges, color=color, label=stat_text, **kw)
        grid = np.linspace(edges[0], edges[-1], 400)
        ax.plot(grid, s["n"] * width * np.exp(-0.5 * grid ** 2) / np.sqrt(2 * np.pi), color=color, linestyle="--", linewidth=1.5,
                label=f"Standard normal (N = {s['n']})")
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.set_xlabel("Pull")
    if split:
        ax.set_ylabel(f"Search bins / {width:g}")
        ax.legend(loc="upper right", frameon=False, fontsize=13)
        ax.text(0.04, 0.95, TITLE + "\n" + PULL_TEXT + f"\nEntries beyond $\\pm${PULL_RANGE:g} in edge bins",
                transform=ax.transAxes, ha="left", va="top", fontsize=13, linespacing=1.4)
    else:
        # Legend top aligned with the top of the description text (both at 0.95 in axes coordinates).
        ax.set_ylabel("Search bins")
        ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.95), borderaxespad=0.0, borderpad=0.0, frameon=False, fontsize=13 * 1.2)
        ax.text(0.04, 0.95, TITLE + "\n" + PULL_TEXT_LOWER, transform=ax.transAxes, ha="left", va="top", fontsize=13 * 1.2, linespacing=1.4)
    save(fig, ax, out, lumi)


def describe(p):
    return {"n": int(len(p)), "mean": float(np.mean(p)), "std": float(np.std(p)), "rms_about_0": float(np.sqrt(np.mean(p ** 2))),
            **{f"frac_abs_lt_{k}": float(np.mean(np.abs(p) < k)) for k in (1, 2, 3)}}


def main():
    args = parse_args()
    d = args.closure_dir
    out = args.output_dir or d
    out.mkdir(parents=True, exist_ok=True)
    lumi = json.loads((d / "closure_prescription.json").read_text())["luminosity_fb"]
    rows, c = load(d / "closure_search_bins.csv")
    for name in ("pulls_search_bins", "pull_distribution", "pulls_search_bins_sparseVSnonsparse", "pull_distribution_sparseVSnonsparse", "pull_summary"):
        if any((out / f"{name}{ext}").exists() for ext in (".png", ".pdf", ".csv", ".txt")):
            raise FileExistsError(f"{out / name}.* already exists")

    tf_defined = c["N1L_odd"] > 0
    var_p, var_e = c["prediction_stat"] ** 2, c["expectation_stat"] ** 2
    denom = np.sqrt(var_p + var_e)
    defined = tf_defined & (denom > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pull = np.where(defined, (c["prediction"] - c["expectation"]) / denom, np.nan)
        tf_rel = np.where(c["TF_odd"] > 0, c["TF_odd_stat"] / c["TF_odd"], np.inf)
    # Same sparse definition as the closure plot (plot_lost_lepton_independent_mc_closure.py).
    sparse = tf_defined & (~np.isfinite(c["ratio"]) | (c["ratio_stat"] >= MEANINGFUL) | (tf_rel >= SPARSE_TF))
    stats = {"All valid bins": describe(pull[defined]), "Non-sparse bins": describe(pull[defined & ~sparse])}

    with (out / "pulls_search_bins.csv").open("w", newline="") as handle:
        fields = ["bin", "njet", "nb", "htmiss", "ht", "prediction", "prediction_stat", "expectation", "expectation_stat", "pull_denominator",
                  "pull", "status", "closure_flags"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(rows):
            status = "tf_undefined(omitted)" if not tf_defined[i] else "zero_uncertainty(omitted)" if not defined[i] else "sparse" if sparse[i] else "non_sparse"
            writer.writerow({**{k: r[k] for k in ("bin", "njet", "nb", "htmiss", "ht", "prediction", "prediction_stat", "expectation", "expectation_stat")},
                             "pull_denominator": repr(float(denom[i])), "pull": repr(float(pull[i])), "status": status, "closure_flags": r["flags"]})

    # Main plots: all valid bins alike; *_sparseVSnonsparse: sparse bins marked and the non-sparse subset overlaid.
    for split, suffix in ((False, ""), (True, "_sparseVSnonsparse")):
        plot_vs_bin(c, pull, defined, sparse, out / f"pulls_search_bins{suffix}", lumi, split=split)
        plot_distribution(pull, defined, sparse, out / f"pull_distribution{suffix}", lumi, stats, split=split)

    report = [f"Pulls from {d / 'closure_search_bins.csv'}: pull = (Pred - Exp) / sqrt(prediction_stat^2 + expectation_stat^2)",
              f"Bins: 174; TF undefined (omitted): {c['bin'][~tf_defined].tolist()}; zero denominator (omitted): {c['bin'][tf_defined & ~defined].tolist()}; "
              f"valid {defined.sum()} = non-sparse {(defined & ~sparse).sum()} + sparse {(defined & sparse).sum()}"]
    for label, s in stats.items():
        report.append(f"{label}: N {s['n']}, mean {s['mean']:+.3f}, RMS (std about mean) {s['std']:.3f}, RMS about 0 {s['rms_about_0']:.3f}, "
                      f"|pull|<1 {s['frac_abs_lt_1']:.3f}, <2 {s['frac_abs_lt_2']:.3f}, <3 {s['frac_abs_lt_3']:.3f} "
                      f"(normal: 0.683, 0.954, 0.997)")
    for label, sel in (("non-sparse", defined & ~sparse), ("sparse", defined & sparse)):
        order = np.argsort(-np.abs(np.where(sel, pull, 0)))[:8]
        report.append(f"Largest |pull| {label}: " + "; ".join(
            f"bin {rows[i]['bin']} (Njet {rows[i]['njet']}, Nb {rows[i]['nb']}, HTmiss {rows[i]['htmiss']}, HT {rows[i]['ht']}): pull {pull[i]:+.2f}, "
            f"P {c['prediction'][i]:.4g}+-{c['prediction_stat'][i]:.3g}, E {c['expectation'][i]:.4g}+-{c['expectation_stat'][i]:.3g}" for i in order))
    ratio_pull = (c["ratio"] - 1) / c["ratio_stat"]
    both = defined & np.isfinite(ratio_pull)
    report.append(f"Cross-check vs the closure CSV's ratio-based pull (R - 1)/sigma_R: max |difference| {np.max(np.abs(ratio_pull[both] - pull[both])):.3g} "
                  f"(the two differ only by how sigma_E enters: sigma_R*E = sqrt(sigma_P^2 + R^2 sigma_E^2))")
    (out / "pull_summary.txt").write_text("\n".join(report) + "\n")
    (out / "pull_summary.json").write_text(json.dumps(stats, indent=1))
    print("\n".join(report))


if __name__ == "__main__":
    main()
