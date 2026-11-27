#!/usr/bin/env python3
"""Lost-lepton search-bin validation and MC transfer factors.

After R. Clark's RA2b update (24/9/26, pages 8 and 9):

1. 1l CR in the 174 search bins: Data - Other MC (QCD, diboson, Z->nunu)
   against the stacked lost-lepton MC (W+jets, ttbar, single top), with the
   ratio (Data - Other) / LL MC.
2. TF_i = N_0L,LL,i / N_1l,LL,i per search bin, from the corrected 0L MC and
   the 1l CR MC (W+jets + ttbar + single top only, no data).
3. The same TF integrated over HT and HTmiss in each (Njet, Nb) category,
   with the 0L and 1l LL MC yields.

Inputs and normalization follow plot_1l_cr_data_mc.py: all result and patch
directories, mergeAndScale with luminosity_override at the effective data
luminosity, data summed without scaling.  The search-bin to (Njet, Nb, HTmiss,
HT) mapping is evaluated from analyzer.modules.common.hadronic_susy.search_bin_id.

Uncertainties (statistical only): sigma^2 of an MC sum is the sum of the
stored sumw2 of its components; Data - Other has sigma^2 = (Garwood 68%
data interval, per side)^2 + sigma_Other^2; the ratio bars are the numerator
uncertainty / LL MC with the LL MC stat. drawn as the band around 1; for the
TF (sigma_TF/TF)^2 = (sigma_0L/N_0L)^2 + (sigma_1l/N_1l)^2, the 0L and 1l
selections being disjoint event sets (0 vs exactly 1 lepton).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import mplhep
import numpy as np

from plot_1l_cr_data_mc import ALL_MC_OUT, DATA_RUN, MC_RUN, draw, garwood, load_data, load_mc
from plot_1l_cr_mc_composition import COLORS, LABELS, MAIN, OTHER_PARTS

from analyzer.modules.common.hadronic_susy import KINEMATIC_BINS, NJET_BINS, search_bin_id
from analyzer.postprocessing.hadronic_susy import _draw_search_bin_separators
from analyzer.postprocessing.plots.common import PlotConfiguration
from analyzer.postprocessing.plots.utils import saveFigVariants

MC_0L_RUN = Path("analysis_products/production_runs/2026-10-25_020713_hadronic_susy_0L_corrected")
PIPELINE_0L = "susy_full_validation"
PIPELINE_1L = "susy_1l_cr"
SB = "SearchBinYield"
N_BINS = 174
SB_OUT = Path("analysis_products/plots/lost_lepton/1l_cr_search_bins/PRELIMINARY_INCOMPLETE_DATA_2026-10-26_121557_1LCR_data")
TF_OUT = Path("analysis_products/plots/lost_lepton/transfer_factors/0L_corrected_2026-10-25_020713__1LCR_2026-10-24_234909")
CMS_PC = dict(cms_text="Preliminary", cms_text_pos=0, image_type=[".png", ".pdf"])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mc-1l-dirs", type=Path, nargs="+", default=sorted(MC_RUN.glob("background_results*")))
    parser.add_argument("--mc-0l-dirs", type=Path, nargs="+", default=sorted(MC_0L_RUN.glob("background_results*")))
    parser.add_argument("--data-dirs", type=Path, nargs="+", default=sorted(DATA_RUN.glob("data_results*")))
    parser.add_argument("--luminosity", type=Path, default=ALL_MC_OUT / "luminosity" / "luminosity.json")
    parser.add_argument("--search-bin-output", type=Path, default=SB_OUT)
    parser.add_argument("--tf-output", type=Path, default=TF_OUT)
    parser.add_argument("--allow-incomplete-data", action="store_true")
    return parser.parse_args()


# ----------------------------------------------------------------------------
# Search-bin definition
# ----------------------------------------------------------------------------

def search_bin_table():
    """One row per search bin 1..174, evaluated with search_bin_id at a point inside each cell."""
    rows = []
    for nj_idx, (nj_low, nj_high) in enumerate(NJET_BINS):
        n_nb = 3 if nj_idx == 0 else 4
        for nb_idx in range(n_nb):
            for kin_idx, (mht_low, mht_high, ht_low, ht_high) in enumerate(KINEMATIC_BINS):
                htmiss = mht_low + 1.0
                ht = max(ht_low, htmiss) + 1.0
                sb = int(search_bin_id([nj_low], [nb_idx], [ht], [htmiss])[0])
                if sb < 1:
                    continue
                rows.append({
                    "bin": sb, "njet_idx": nj_idx, "nb_idx": nb_idx, "kin_idx": kin_idx,
                    "njet": f"{nj_low}-{nj_high}" if nj_high else f">={nj_low}",
                    "nb": str(nb_idx) if nb_idx < n_nb - 1 else f">={nb_idx}",
                    "htmiss": f"{mht_low:g}-{mht_high:g}" if mht_high else f">={mht_low:g}",
                    "ht": f"{ht_low:g}-{ht_high:g}" if ht_high else f">={ht_low:g}",
                })
    rows.sort(key=lambda r: r["bin"])
    if [r["bin"] for r in rows] != list(range(1, N_BINS + 1)):
        raise ValueError("search_bin_id does not map the (Njet, Nb, kinematic) cells onto 1..174")
    categories = []
    for row in rows:
        key = (row["njet_idx"], row["nb_idx"])
        if not categories or categories[-1]["key"] != key:
            categories.append({"key": key, "index": len(categories) + 1, "njet": row["njet"], "nb": row["nb"], "bins": []})
        categories[-1]["bins"].append(row["bin"])
        row["category"] = categories[-1]["index"]
    return rows, categories


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

def search_bins(grouped, label, report):
    """{group: (values, variances)} over the 174 bins; flow contents are reported, not used."""
    out = {}
    for key, hists in grouped.items():
        values, variances, edges = hists[SB]
        if len(edges) != N_BINS + 1 or not np.allclose(edges, np.arange(0.5, N_BINS + 1.0)):
            raise ValueError(f"{label}/{key}: SearchBinYield is not 174 unit bins from 0.5")
        out[key] = (values[1:-1], variances[1:-1])
        if key in (*MAIN, "other") and (values[0] != 0 or values[-1] != 0):
            report.append(f"{label}/{key}: SearchBinYield flow (not used) underflow {values[0]:.4g}, overflow {values[-1]:.4g}")
    return out


def ll_sum(bins):
    return sum(bins[k][0] for k in MAIN), sum(bins[k][1] for k in MAIN)


def ratio_unc(num, num_var, den, den_var):
    """num/den with (sigma/R)^2 = num_var/num^2 + den_var/den^2; NaN where den <= 0 or num <= 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        valid = (den > 0) & (num > 0)
        r = np.where(den > 0, num / den, np.nan)
        s = np.where(valid, r * np.sqrt(num_var / num ** 2 + den_var / den ** 2), np.nan)
    return r, s


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------

def save(fig, ax, out, meta, lumi_text, metadata):
    saveFigVariants(fig, ax, out, meta, plot_configuration=PlotConfiguration(**CMS_PC, lumi_text=lumi_text), metadata=metadata,
                    dpi=180, bbox_inches="tight")
    plt.close(fig)


def category_decorations(axes, categories, label_ax):
    """Njet separators/labels and Nb labels for a category-index axis."""
    previous = None
    for cat in categories:
        nj = cat["key"][0]
        if previous is not None and nj != previous:
            for axis in axes:
                axis.axvline(cat["index"] - 0.5, color="black", linestyle=(0, (4, 4)), linewidth=1.0)
        previous = nj
    for nj in sorted({c["key"][0] for c in categories}):
        cats = [c for c in categories if c["key"][0] == nj]
        center = 0.5 * (cats[0]["index"] + cats[-1]["index"])
        text = cats[0]["njet"].replace(">=", r"\geq ")
        low_high = text.split("-")
        label = (rf"${low_high[0]} \leq N_{{\rm jet}} \leq {low_high[1]}$" if len(low_high) == 2 else rf"$N_{{\rm jet}} {text}$")
        label_ax.text(center, 0.97, label, transform=label_ax.get_xaxis_transform(), ha="center", va="top", fontsize=13)
        for c in cats:
            label_ax.text(c["index"], 0.88, c["nb"].replace(">=", "≥"), transform=label_ax.get_xaxis_transform(), ha="center", va="top", fontsize=11)
    label_ax.text(0.6, 0.88, r"$N_{b}$", transform=label_ax.get_xaxis_transform(), ha="left", va="top", fontsize=11)


def search_bin_decorations(ax, rax=None):
    _draw_search_bin_separators(ax, rax)
    for axis in (ax, rax):
        if axis is not None:
            axis.set_xlim(0.5, N_BINS + 0.5)
            axis.set_xticks(np.arange(20, 180, 20))


# ----------------------------------------------------------------------------
# 1. 1l CR search bins
# ----------------------------------------------------------------------------

def plot_1l_search_bins(args, rows, data_bins, mc1, lumi, meta, lumi_text, report):
    out = args.search_bin_output
    out.mkdir(parents=True, exist_ok=True)
    data, _ = data_bins
    other, other_var = mc1["other"]
    if not np.allclose(other, sum(mc1[k][0] for k in OTHER_PARTS), rtol=1e-12):
        raise ValueError("Other != QCD + diboson + Znunu")
    ll, ll_var = ll_sum(mc1)
    total = sum(mc1[k][0] for k in (*MAIN, *OTHER_PARTS))
    if not np.allclose(total, ll + other, rtol=1e-12):
        raise ValueError("total MC != LL MC + Other")
    d_lo, d_hi = garwood(data)
    numerator = data - other
    if not np.allclose(numerator + other, data, rtol=1e-12, atol=1e-9):
        raise ValueError("raw data != (Data - Other) + Other")
    num_lo, num_hi = np.hypot(d_lo, np.sqrt(other_var)), np.hypot(d_hi, np.sqrt(other_var))
    edges = np.arange(0.5, N_BINS + 1.0)
    shown = {k: (edges, mc1[k][0], np.sqrt(mc1[k][1]), 0.0, 0.0) for k in (*MAIN, "other", *OTHER_PARTS)}
    spec = {"xlabel": "Search region bin number", "ylabel": "Events / bin"}
    legend = {"loc": "upper left", "bbox_to_anchor": (1.01, 1.0), "frameon": False, "fontsize": 15, "ncol": 1,
              "title": r"1$\ell$ CR, $m_{T} < 100$ GeV", "title_fontsize": 14}
    mc, mc_unc, ratio, rlo, rhi, valid = draw(SB, shown, MAIN, numerator, num_lo, num_hi, data > 0, meta, out / "search_bins_1l_cr_data_minus_other_vs_ll_mc",
                                              lumi_text, r"Data $-$ other MC", r"(Data$-$oth.)/LL MC", spec=spec, figsize=(20, 10), note=None,
                                              legend_kwargs=legend, decorate=search_bin_decorations)
    if not np.allclose(mc, ll, rtol=1e-12):
        raise ValueError("stack != LL MC")
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_num = (num_lo + num_hi) / 2 / np.abs(numerator)
        rel_ll = np.sqrt(ll_var) / ll
        pull = (numerator - ll) / np.sqrt(((num_lo + num_hi) / 2) ** 2 + ll_var)
    flags = []
    for i in range(N_BINS):
        f = []
        if numerator[i] <= 0:
            f.append("data_minus_other<=0")
        if ll[i] <= 0:
            f.append("ll_mc<=0")
        if data[i] == 0:
            f.append("no_data")
        if np.isfinite(rel_num[i]) and rel_num[i] > 0.3:
            f.append("numerator_rel_unc>30%")
        if np.isfinite(rel_ll[i]) and rel_ll[i] > 0.3:
            f.append("ll_mc_rel_unc>30%")
        flags.append(";".join(f))

    with (out / "search_bins_1l_cr_data_minus_other_vs_ll_mc.csv").open("w", newline="") as handle:
        keys = (*MAIN, *OTHER_PARTS)
        fields = ["bin", "njet", "nb", "htmiss", "ht", "data", "data_err_low", "data_err_high", "other_mc", "other_mc_stat"]
        fields += [f"{k}{s}" for k in keys for s in ("", "_stat")]
        fields += ["ll_mc", "ll_mc_stat", "data_minus_other", "data_minus_other_err_low", "data_minus_other_err_high",
                   "ratio", "ratio_err_low", "ratio_err_high", "ratio_err_incl_ll_stat", "pull", "flags"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            r = {k: row[k] for k in ("bin", "njet", "nb", "htmiss", "ht")}
            r.update({"data": f"{data[i]:.0f}", "data_err_low": f"{d_lo[i]:.6g}", "data_err_high": f"{d_hi[i]:.6g}",
                      "other_mc": f"{other[i]:.6g}", "other_mc_stat": f"{np.sqrt(other_var[i]):.6g}"})
            for k in keys:
                r[k] = f"{mc1[k][0][i]:.6g}"
                r[f"{k}_stat"] = f"{np.sqrt(mc1[k][1][i]):.6g}"
            tot = np.hypot((rlo[i] + rhi[i]) / 2, ratio[i] * rel_ll[i]) if valid[i] else np.nan
            r.update({"ll_mc": f"{ll[i]:.6g}", "ll_mc_stat": f"{np.sqrt(ll_var[i]):.6g}", "data_minus_other": f"{numerator[i]:.6g}",
                      "data_minus_other_err_low": f"{num_lo[i]:.6g}", "data_minus_other_err_high": f"{num_hi[i]:.6g}",
                      "ratio": f"{ratio[i]:.6g}" if valid[i] else "nan", "ratio_err_low": f"{rlo[i]:.6g}" if valid[i] else "nan",
                      "ratio_err_high": f"{rhi[i]:.6g}" if valid[i] else "nan", "ratio_err_incl_ll_stat": f"{tot:.6g}",
                      "pull": f"{pull[i]:.4g}", "flags": flags[i]})
            writer.writerow(r)

    n_data, n_other, n_ll = data.sum(), other.sum(), ll.sum()
    integ = {"data": n_data, "other_mc": n_other, "data_minus_other": n_data - n_other, "ll_mc": n_ll,
             "ll_mc_stat": float(np.sqrt(ll_var.sum())), "ratio": (n_data - n_other) / n_ll,
             **{k: float(mc1[k][0].sum()) for k in (*MAIN, *OTHER_PARTS)}}
    with (out / "integrated_yields.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(integ))
        writer.writeheader()
        writer.writerow({k: f"{v:.6g}" for k, v in integ.items()})

    lines = [f"1l CR search bins: data {n_data:.0f}, other MC {n_other:.6g}, data - other {n_data - n_other:.6g}, LL MC {n_ll:.6g}, "
             f"(data - other)/LL {integ['ratio']:.4f}"]
    for name in ("data_minus_other<=0", "ll_mc<=0", "no_data", "numerator_rel_unc>30%", "ll_mc_rel_unc>30%"):
        hit = [rows[i]["bin"] for i in range(N_BINS) if name in flags[i].split(";")]
        lines.append(f"  bins with {name}: {len(hit)} {hit}")
    good = valid & (data >= 20)
    order = np.argsort(-np.abs(np.where(good, pull, 0.0)))[:10]
    lines.append("  largest |pull| (bins with >= 20 data events): " + ", ".join(
        f"{rows[i]['bin']} (Nj {rows[i]['njet']}, Nb {rows[i]['nb']}, MHT {rows[i]['htmiss']}, HT {rows[i]['ht']}) R={ratio[i]:.2f} pull {pull[i]:+.1f}"
        for i in order if good[i]))
    for nj in sorted({r["njet_idx"] for r in rows}):
        mask = np.array([r["njet_idx"] == nj for r in rows])
        sel = good & mask
        spread = f"{ratio[sel].min():.2f}-{ratio[sel].max():.2f}" if np.any(sel) else "none"
        lines.append(f"  Njet {rows[np.flatnonzero(mask)[0]]['njet']}: (data - other)/LL = {numerator[mask].sum() / ll[mask].sum():.3f}; "
                     f"per-bin ratio range (>= 20 data events) {spread}")
    report += lines
    return out


# ----------------------------------------------------------------------------
# 2./3. Transfer factors
# ----------------------------------------------------------------------------

def plot_tf(args, rows, categories, mc0, mc1, ref0, ref1, lumi, lumi_text, report):
    out = args.tf_output
    out.mkdir(parents=True, exist_ok=True)
    n0, v0 = ll_sum(mc0)
    n1, v1 = ll_sum(mc1)
    tf, tf_unc = ratio_unc(n0, v0, n1, v1)
    r0, _ = ll_sum(ref0)
    r1, _ = ll_sum(ref1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tf_ref = np.where(r1 > 0, r0 / r1, np.nan)
    both = np.isfinite(tf) & np.isfinite(tf_ref) & (tf_ref > 0)
    dev = float(np.max(np.abs(tf[both] / tf_ref[both] - 1)))
    same_zero = np.array_equal(tf == 0, tf_ref == 0) and np.array_equal(np.isfinite(tf), np.isfinite(tf_ref))
    if not (np.isfinite(dev) and dev < 1e-12 and same_zero):
        raise ValueError(f"TF changes with the common luminosity rescaling: {dev}")
    report.append(f"TF luminosity cancellation: TF at {lumi:.4f} fb^-1 vs at the era luminosity, max |relative difference| {dev:.1e} "
                  f"over the {both.sum()} bins with TF > 0; zero/undefined bins identical")
    meta = [{"sample_type": "MC", "era": {"name": "2024", "lumi": round(lumi, 2), "energy": 13.6}}]

    # Per search bin.
    flags = []
    for i in range(N_BINS):
        f = []
        if n1[i] <= 0:
            f.append("1l_ll<=0:TF_undefined")
        if n0[i] <= 0:
            f.append("0l_ll<=0")
        rel = tf_unc[i] / tf[i] if np.isfinite(tf_unc[i]) and tf[i] > 0 else np.nan
        if np.isfinite(rel) and rel > 0.3:
            f.append("tf_rel_unc>30%")
        flags.append(";".join(f))
    with (out / "tf_search_bins.csv").open("w", newline="") as handle:
        fields = ["bin", "category", "njet", "nb", "htmiss", "ht"] + [f"{sel}_{k}{s}" for sel in ("0l", "1l") for k in (*MAIN, "ll") for s in ("", "_stat")]
        fields += ["tf", "tf_stat", "tf_rel_stat", "flags"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(rows):
            r = {k: row[k] for k in ("bin", "category", "njet", "nb", "htmiss", "ht")}
            for sel, bins, n, v in (("0l", mc0, n0, v0), ("1l", mc1, n1, v1)):
                for k in MAIN:
                    r[f"{sel}_{k}"], r[f"{sel}_{k}_stat"] = f"{bins[k][0][i]:.6g}", f"{np.sqrt(bins[k][1][i]):.6g}"
                r[f"{sel}_ll"], r[f"{sel}_ll_stat"] = f"{n[i]:.6g}", f"{np.sqrt(v[i]):.6g}"
            r.update({"tf": f"{tf[i]:.6g}", "tf_stat": f"{tf_unc[i]:.6g}",
                      "tf_rel_stat": f"{tf_unc[i] / tf[i]:.4g}" if np.isfinite(tf_unc[i]) and tf[i] > 0 else "nan", "flags": flags[i]})
            writer.writerow(r)

    plt.style.use(mplhep.style.CMS)
    fig, ax = plt.subplots(figsize=(20, 7))
    x = np.arange(1, N_BINS + 1)
    ok = np.isfinite(tf)
    ax.errorbar(x[ok], tf[ok], yerr=np.nan_to_num(tf_unc[ok]), fmt="o", color="black", markersize=4, elinewidth=1.0)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_ylim(0, max(1.3, np.nanpercentile(tf[ok], 98) * 1.3))
    ax.set_ylabel(r"TF = $N^{0\ell}_{\rm LL\,MC} / N^{1\ell}_{\rm LL\,MC}$")
    ax.set_xlabel("Search region bin number")
    _draw_tf_separators(ax)
    search_bin_decorations_tf(ax)
    save(fig, ax, out / "tf_search_bins", meta, lumi_text, {"plot": "TF per search bin", "definition": "0L LL MC / 1l LL MC"})

    # Integrated over HT and HTmiss per (Njet, Nb) category.
    idx = {r["bin"]: i for i, r in enumerate(rows)}
    cat_rows = []
    comp = {sel: {k: np.zeros(len(categories)) for k in MAIN} for sel in ("0l", "1l")}
    sums = {sel: np.zeros(len(categories)) for sel in ("0l", "1l")}
    vars_ = {sel: np.zeros(len(categories)) for sel in ("0l", "1l")}
    for c, cat in enumerate(categories):
        sel_idx = [idx[b] for b in cat["bins"]]
        for sel, bins in (("0l", mc0), ("1l", mc1)):
            for k in MAIN:
                comp[sel][k][c] = bins[k][0][sel_idx].sum()
            sums[sel][c] = sum(comp[sel][k][c] for k in MAIN)
            vars_[sel][c] = sum(bins[k][1][sel_idx].sum() for k in MAIN)
    ctf, ctf_unc = ratio_unc(sums["0l"], vars_["0l"], sums["1l"], vars_["1l"])
    for c, cat in enumerate(categories):
        cat_rows.append({"category": cat["index"], "njet": cat["njet"], "nb": cat["nb"],
                         "search_bins": " ".join(str(b) for b in cat["bins"]), "n_search_bins": len(cat["bins"]),
                         "0l_ll": f"{sums['0l'][c]:.6g}", "0l_ll_stat": f"{np.sqrt(vars_['0l'][c]):.6g}",
                         "1l_ll": f"{sums['1l'][c]:.6g}", "1l_ll_stat": f"{np.sqrt(vars_['1l'][c]):.6g}",
                         **{f"{sel}_{k}": f"{comp[sel][k][c]:.6g}" for sel in ("0l", "1l") for k in MAIN},
                         "tf": f"{ctf[c]:.6g}", "tf_stat": f"{ctf_unc[c]:.6g}", "tf_rel_stat": f"{ctf_unc[c] / ctf[c]:.4g}"})
    with (out / "tf_njet_nb_categories.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cat_rows[0]))
        writer.writeheader()
        writer.writerows(cat_rows)
    if sorted(b for cat in categories for b in cat["bins"]) != list(range(1, N_BINS + 1)):
        raise ValueError("categories do not partition the 174 search bins")
    if not (np.isclose(sums["0l"].sum(), n0.sum(), rtol=1e-12) and np.isclose(sums["1l"].sum(), n1.sum(), rtol=1e-12)):
        raise ValueError("category sums != search-bin sums")

    fig, axes = plt.subplots(3, 1, figsize=(12, 14), sharex=True, gridspec_kw={"height_ratios": (1, 1, 0.8), "hspace": 0.06})
    xc = np.arange(1, len(categories) + 1)
    cedges = np.arange(0.5, len(categories) + 1.0)
    for axis, sel, title in ((axes[0], "0l", r"0$\ell$ MC (lost lepton)"), (axes[1], "1l", r"1$\ell$ MC (single lepton)")):
        bottom = np.zeros(len(categories))
        handles = []
        for k in ("single_top", "ttbar", "wjets"):
            top = bottom + comp[sel][k]
            handles.append(axis.stairs(top, cedges, baseline=bottom, fill=True, color=COLORS[k], edgecolor="black", linewidth=0.9, label=LABELS[k]))
            bottom = top
        unc = np.sqrt(vars_[sel])
        band = axis.bar(xc, 2 * unc, bottom=np.maximum(bottom - unc, 1e-12), width=1.0, fill=False, edgecolor="gray", hatch="////", linewidth=0.0,
                        label="MC stat. unc.")
        axis.set_yscale("log")
        axis.set_ylim(max(bottom[bottom > 0].min() * 0.05, 1e-2), bottom.max() * 300)
        axis.set_ylabel(f"{'0' if sel == '0l' else '1'}" + r"$\ell$ LL MC / category")
        axis.legend(handles=handles[::-1] + [band], loc="upper right", frameon=False, fontsize=13, title=title, title_fontsize=13,
                    bbox_to_anchor=(1.0, 0.8))
    ok = np.isfinite(ctf)
    axes[2].errorbar(xc[ok], ctf[ok], yerr=ctf_unc[ok], fmt="o", color="black", markersize=6)
    axes[2].set_ylim(max(0.0, np.nanmin(ctf - ctf_unc) - 0.1), np.nanmax(ctf + ctf_unc) + 0.1)
    axes[2].set_ylabel("TF")
    axes[2].set_xlabel(r"($N_{\rm jet}$, $N_{b}$) category index")
    axes[2].set_xticks(xc)
    axes[2].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[2].set_xlim(0.5, len(categories) + 0.5)
    axes[2].grid(axis="y", alpha=0.25)
    category_decorations(axes, categories, axes[0])
    save(fig, axes[0], out / "tf_njet_nb_categories", meta, lumi_text,
         {"plot": "TF integrated over HT and HTmiss per (Njet, Nb) category", "definition": "sum 0L LL MC / sum 1l LL MC"})

    lines = []
    for name in ("1l_ll<=0:TF_undefined", "0l_ll<=0", "tf_rel_unc>30%"):
        hit = [rows[i]["bin"] for i in range(N_BINS) if name in flags[i].split(";")]
        lines.append(f"TF search bins with {name}: {len(hit)} {hit}")
    rel = tf_unc / tf
    lines.append(f"TF per search bin: defined (1l LL > 0) in {np.isfinite(tf).sum()}/174, TF = 0 (0L LL = 0) in {(tf == 0).sum()}; median {np.nanmedian(tf):.3f}, 16-84% {np.nanpercentile(tf, 16):.3f}-"
                 f"{np.nanpercentile(tf, 84):.3f}, min {np.nanmin(tf):.3f} (bin {rows[int(np.nanargmin(tf))]['bin']}), max {np.nanmax(tf):.3f} "
                 f"(bin {rows[int(np.nanargmax(tf))]['bin']}); median rel. stat {np.nanmedian(rel):.1%}")
    for nj in sorted({r["njet_idx"] for r in rows}):
        mask = np.array([r["njet_idx"] == nj for r in rows])
        lines.append(f"  Njet {rows[np.flatnonzero(mask)[0]]['njet']}: per-bin TF {np.nanmin(tf[mask]):.3f}-{np.nanmax(tf[mask]):.3f}, "
                     f"std {np.nanstd(tf[mask]):.3f}, median rel. stat {np.nanmedian(rel[mask]):.1%}")
    lines.append("TF per (Njet, Nb) category: " + "; ".join(f"{c['index']} (Nj {c['njet']}, Nb {c['nb']}) {ctf[i]:.3f}+-{ctf_unc[i]:.3f}"
                                                       for i, c in enumerate(categories)))
    lines.append(f"Category TF: range {np.nanmin(ctf):.3f}-{np.nanmax(ctf):.3f}, std {np.nanstd(ctf):.3f}; per-bin TF std {np.nanstd(tf):.3f}")
    report += lines
    return out


def _draw_tf_separators(ax):
    """Search-bin separators for a linear-y TF axis (labels placed in axes coordinates)."""
    from analyzer.postprocessing.hadronic_susy import _search_bin_boundaries
    major, minor, njet_labels, b_labels = _search_bin_boundaries()
    for x in minor:
        ax.axvline(x, color="black", linestyle=":", linewidth=1.0, zorder=0)
    for x in major:
        ax.axvline(x, color="black", linestyle=(0, (4, 4)), linewidth=1.0, zorder=0)
    for x, text in njet_labels:
        ax.text(x, 0.97, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=13)
    for x, text in b_labels:
        ax.text(x, 0.88, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=10)


def search_bin_decorations_tf(ax):
    ax.set_xlim(0.5, N_BINS + 0.5)
    ax.set_xticks(np.arange(20, 180, 20))


def main():
    args = parse_args()
    rows, categories = search_bin_table()
    lumi_info = json.loads(args.luminosity.read_text())
    lumi = lumi_info["L_effective_fb"]
    report = [f"Luminosity: {lumi:.6f} fb^-1 effective (from {args.luminosity}; union {lumi_info['L_union_fb']:.6f})",
              f"Search bins: 174 bins from search_bin_id, {len(categories)} (Njet, Nb) categories"]
    names = [SB]
    data_hists, data_meta, incomplete = load_data(args.data_dirs, 16, args.allow_incomplete_data, report)
    det1, det0 = {}, {}
    g1, f1, era1 = load_mc(args.mc_1l_dirs, lumi, 46, report, pipeline_name=PIPELINE_1L, names=names, label="1l CR MC", details=det1)
    g0, f0, era0 = load_mc(args.mc_0l_dirs, lumi, 46, report, pipeline_name=PIPELINE_0L, names=names, label="0L MC", details=det0)
    for key in MAIN:
        if det0["members"][key] != det1["members"][key]:
            raise ValueError(f"LL group {key} differs between 0L and 1l: {det0['members'][key]} vs {det1['members'][key]}")
    report.append("LL grouping identical in 0L and 1l: " + "; ".join(f"{k}: {len(det1['members'][k])} samples" for k in MAIN))
    if not np.isclose(f0, f1, rtol=1e-15):
        raise ValueError("0L and 1l MC rescaled by different factors")
    mc1 = search_bins(g1, "1l CR MC", report)
    mc0 = search_bins(g0, "0L MC", report)
    ref1 = search_bins(det1["reference"], "1l CR MC (era lumi)", [])
    ref0 = search_bins(det0["reference"], "0L MC (era lumi)", [])
    data_sb = search_bins({"data": {SB: data_hists[SB]}}, "data", report)["data"]
    if incomplete:
        report.insert(0, f"STATUS: PRELIMINARY - {len(incomplete)} of 16 data samples incomplete; data unscaled, luminosity of the processed lumisections.")

    lumi_text = f"2024, {lumi:.1f} fb$^{{-1}}$ (13.6 TeV)"
    meta = [{"sample_type": "MC", "era": {"name": "2024", "lumi": round(lumi, 2), "energy": 13.6}}, data_meta]
    sb_report = list(report)
    sb_out = plot_1l_search_bins(args, rows, data_sb, mc1, lumi, meta, lumi_text, sb_report)
    tf_report = [line for line in report if not line.startswith(("Data:", "    INCOMPLETE", "STATUS"))]
    tf_out = plot_tf(args, rows, categories, mc0, mc1, ref0, ref1, lumi, lumi_text, tf_report)

    unc = ("Uncertainties: MC sums sigma^2 = sum of stored sumw2; Data - Other sigma^2 = Garwood 68% data interval (per side)^2 + Other sumw2; "
           "ratio bars = that / LL MC, LL MC stat. as the band around 1; TF (sigma/TF)^2 = (sigma_0L/N_0L)^2 + (sigma_1l/N_1l)^2 "
           "(0L and 1l are disjoint event selections). Statistical only.")
    for out, lines in ((sb_out, sb_report), (tf_out, tf_report)):
        (out / "luminosity_used.json").write_text(json.dumps({"L_data_fb": lumi, "L_mc_era_fb": era1, "mc_scale_factor": f1,
                                                              "mc_variance_factor": f1 ** 2, "source": str(args.luminosity)}, indent=1))
        (out / "validation_summary.txt").write_text("\n".join(lines + [unc]) + "\n")
    with (tf_out / "search_bin_definition.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["bin", "category", "njet", "nb", "htmiss", "ht", "njet_idx", "nb_idx", "kin_idx"])
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(sb_report[len(report):]))
    print("\n".join(tf_report))
    print(f"Wrote {sb_out} and {tf_out}")


if __name__ == "__main__":
    main()
