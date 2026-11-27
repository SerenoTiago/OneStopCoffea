#!/usr/bin/env python3
"""MC closure of the lost-lepton transfer-factor method.

Expectation: lost-lepton MC (W+jets + ttbar + single top) selected directly in
the 0L signal region.  Prediction: the same processes in the 1l CR MC times a
transfer factor that is coarser than the plotted binning, so that the
prediction is not equal to the expectation by construction.

All closures are projections of the 174 search bins (the only histogram that
carries Njet, Nb, HT and HTmiss jointly).  For a TF categorization c(i) of the
search bins i and a plotting grouping J(i):

    TF_c   = A_c / B_c,  A_c = sum_{i in c} N0L_i,  B_c = sum_{i in c} N1l_i
    Pred_J = sum_{i in J} TF_c(i) * N1l_i,      Exp_J = sum_{i in J} N0L_i

Tests (TF categorization -> plotted variable):
    (Njet, Nb) category, integrated over HT and HTmiss -> HTmiss, HT, search bins
    Nb category (0, 1, >=2), integrated over Njet, HT, HTmiss -> Njet
    Njet category, integrated over Nb, HT, HTmiss -> Nb
Each TF is summed over the plotted variable, so sum_J Pred_J = sum_J Exp_J
exactly and the tests probe shapes only.  Supplementary fine-binned versions
use one inclusive TF (sum 0L / sum 1l) on the stored HT, HTmiss, Njet and Nb
histograms.

Uncertainties: the search-bin (or fine-bin) yields are sums of disjoint,
independent events (0L and 1l are disjoint: zero vs exactly one veto lepton),
with variances from the stored sumw2.  Pred_J and Exp_J are functions of these
elementary yields, so their variances, the covariance between them (TF_c
contains the bins being predicted and the expectation), and the covariance
between plotted bins are propagated to first order with the full Jacobian.
The naive values (TF and CR yield independent, expectation independent of the
prediction) are saved for comparison.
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

from compare_kinematic_backgrounds import fine_display
from plot_1l_cr_data_mc import ALL_MC_OUT, MC_RUN, load_mc
from plot_1l_cr_mc_composition import MAIN, VARIABLES
from plot_lost_lepton_search_bins_tf import MC_0L_RUN, N_BINS, PIPELINE_0L, PIPELINE_1L, SB, search_bin_table

from analyzer.modules.common.hadronic_susy import KINEMATIC_BINS
from analyzer.postprocessing.hadronic_susy import _draw_search_bin_separators
from analyzer.postprocessing.plots.common import PlotConfiguration
from analyzer.postprocessing.plots.utils import saveFigVariants

OUT = Path("analysis_products/plots/lost_lepton/mc_closure/0L_corrected_2026-10-25_020713__1LCR_2026-10-24_234909")
NAMES = [SB, "JetHT", "HTMiss", "JetN", "BJetN"]
EXP_COLOR, PRED_COLOR = "#b2182b", "#2166ac"
MEANINGFUL = 0.2  # closure-ratio stat. uncertainty below which a bin counts as statistically meaningful


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mc-1l-dirs", type=Path, nargs="+", default=sorted(MC_RUN.glob("background_results*")))
    parser.add_argument("--mc-0l-dirs", type=Path, nargs="+", default=sorted(MC_0L_RUN.glob("background_results*")))
    parser.add_argument("--luminosity", type=Path, default=ALL_MC_OUT / "luminosity" / "luminosity.json")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    return parser.parse_args()


# ----------------------------------------------------------------------------
# Closure algebra with full first-order error propagation
# ----------------------------------------------------------------------------

def closure(x0, v0, x1, v1, cat, grp):
    """Prediction/expectation per group J for TF categories ``cat`` of the elementary bins.

    x0/v0: 0L LL yields/variances, x1/v1: 1l LL yields/variances of the
    elementary bins (independent of each other).  Returns a dict of per-group
    arrays, the TF table and the covariance of Pred - Exp.
    """
    ncat, ngrp = cat.max() + 1, grp.max() + 1
    A, B = np.bincount(cat, x0, ncat), np.bincount(cat, x1, ncat)
    VA, VB = np.bincount(cat, v0, ncat), np.bincount(cat, v1, ncat)
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = np.where(B > 0, A / B, np.nan)
        tf_unc = np.where((A > 0) & (B > 0), tf * np.sqrt(VA / A ** 2 + VB / B ** 2), np.nan)
    good_cat = B > 0
    S = np.zeros((ngrp, ncat))
    VS = np.zeros((ngrp, ncat))
    np.add.at(S, (grp, cat), x1)
    np.add.at(VS, (grp, cat), v1)
    tf0 = np.where(good_cat, tf, 0.0)
    P = (S * tf0).sum(axis=1)
    E = np.bincount(grp, x0, ngrp)
    VE = np.bincount(grp, v0, ngrp)
    undefined = ((S != 0) & ~good_cat[None, :]).any(axis=1)  # group uses a category without a defined TF

    # Jacobians d/dx0_k and d/dx1_k (groups x elementary bins).
    in_grp = (grp[None, :] == np.arange(ngrp)[:, None]).astype(float)
    Bk = np.where(good_cat, B, 1.0)[cat]
    Ak = A[cat]
    Sk = S[:, cat]
    GP0 = np.where(good_cat[cat][None, :], Sk / Bk[None, :], 0.0)
    GP1 = np.where(good_cat[cat][None, :], in_grp * tf0[cat][None, :] - Ak[None, :] * Sk / Bk[None, :] ** 2, 0.0)
    GE0 = in_grp
    varP = (GP0 ** 2 * v0).sum(axis=1) + (GP1 ** 2 * v1).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where((E > 0) & ~undefined, P / E, np.nan)
        GR0 = (GP0 - ratio[:, None] * GE0) / E[:, None]
        GR1 = GP1 / E[:, None]
        var_ratio = (GR0 ** 2 * v0).sum(axis=1) + (GR1 ** 2 * v1).sum(axis=1)
        # Naive: TF and CR yield independent, expectation independent of the prediction.
        rel2 = np.where(S > 0, (tf_unc[None, :] / tf[None, :]) ** 2 + VS / S ** 2, 0.0)
        varP_naive = np.nansum((S * tf0) ** 2 * rel2, axis=1)
        var_ratio_naive = ratio ** 2 * (varP_naive / P ** 2 + VE / E ** 2)
    GD0, GD1 = GP0 - GE0, GP1
    cov_diff = (GD0 * v0) @ GD0.T + (GD1 * v1) @ GD1.T
    cr = S.sum(axis=1)
    return {
        "expectation": E, "expectation_stat": np.sqrt(VE), "cr": cr, "cr_stat": np.sqrt(VS.sum(axis=1)),
        "prediction": P, "prediction_stat": np.sqrt(varP), "prediction_stat_naive": np.sqrt(varP_naive),
        "ratio": ratio, "ratio_stat": np.sqrt(var_ratio), "ratio_stat_naive": np.sqrt(var_ratio_naive),
        "tf_eff": np.where(cr > 0, P / np.where(cr > 0, cr, 1.0), np.nan), "undefined": undefined,
        "S": S, "cov_diff": cov_diff,
    }, {"A": A, "A_stat": np.sqrt(VA), "B": B, "B_stat": np.sqrt(VB), "tf": tf, "tf_stat": tf_unc}


def metrics(res, name):
    r, s = res["ratio"], res["ratio_stat"]
    finite = np.isfinite(r) & np.isfinite(s) & (s > 0)
    meaningful = finite & (s < MEANINGFUL)
    out = {"test": name, "n_bins": len(r), "n_finite": int(finite.sum()), "n_meaningful": int(meaningful.sum()),
           "overall_ratio": float(res["prediction"].sum() / res["expectation"].sum())}
    out["median_ratio"] = float(np.median(r[finite])) if finite.any() else np.nan
    out["rms_dev_all"] = float(np.sqrt(np.mean((r[finite] - 1) ** 2))) if finite.any() else np.nan
    if meaningful.any():
        w = 1 / s[meaningful] ** 2
        pulls = (r[meaningful] - 1) / s[meaningful]
        out.update({"rms_dev_meaningful": float(np.sqrt(np.mean((r[meaningful] - 1) ** 2))),
                    "weighted_mean_ratio_meaningful": float(np.sum(w * r[meaningful]) / w.sum()),
                    "max_abs_dev_meaningful": float(np.max(np.abs(r[meaningful] - 1))),
                    "max_abs_pull_meaningful": float(np.max(np.abs(pulls)))})
    pull_all = (r[finite] - 1) / s[finite]
    out["frac_within_1sigma"] = float(np.mean(np.abs(pull_all) < 1)) if finite.any() else np.nan
    out["frac_within_2sigma"] = float(np.mean(np.abs(pull_all) < 2)) if finite.any() else np.nan
    # chi^2 = D^T C^+ D with the full covariance of D = Pred - Exp (rank-deficient: sum D = 0 by construction).
    for label, mask in (("all", finite), ("meaningful", meaningful)):
        if mask.sum() >= 2:
            d = (res["prediction"] - res["expectation"])[mask]
            c = res["cov_diff"][np.ix_(mask, mask)]
            rank = np.linalg.matrix_rank(c, tol=1e-9 * np.max(np.abs(c)))
            out[f"chi2_{label}"] = float(d @ np.linalg.pinv(c, rcond=1e-9) @ d)
            out[f"ndf_{label}"] = int(rank)
    return out


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------

def plot_closure(res, out, lumi, lumi_text, *, edges, xlabel, ylabel, tick_labels=None, tf_text="", log=True,
                 search_bins=False, separators=(), figsize=(12, 11), pred_label=r"TF prediction (1$\ell$ CR MC $\times$ TF)",
                 title="Lost lepton (W+jets, $t\\bar{t}$, single top)\nMC closure"):
    centers = 0.5 * (edges[1:] + edges[:-1])
    widths = np.diff(edges)
    E, sE, P, sP = res["expectation"], res["expectation_stat"], res["prediction"], res["prediction_stat"]
    r, sr = res["ratio"], res["ratio_stat"]
    plt.style.use(mplhep.style.CMS)
    fig, (ax, rax) = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": (3, 1), "hspace": 0.06})
    ax.stairs(np.where(P > 0, P, np.nan), edges, color=PRED_COLOR, linewidth=2.0, label=pred_label)
    ax.bar(centers, 2 * sP, bottom=P - sP, width=widths, color=PRED_COLOR, alpha=0.25, linewidth=0.0)
    show = E > 0
    ax.errorbar(centers[show], E[show], yerr=np.minimum(sE[show], E[show] * (1 - 1e-9)) if log else sE[show], xerr=None if search_bins else widths[show] / 2,
                fmt="o", color=EXP_COLOR, markersize=4 if search_bins else 6, elinewidth=1.2, label=r"MC expectation (0$\ell$ SR MC)")
    if log:
        ax.set_yscale("log")
        positive = np.concatenate((E[E > 0], P[P > 0]))
        ax.set_ylim(positive.min() * 0.2, positive.max() * (400 if search_bins else 300))
    ax.set_ylabel(ylabel)
    if search_bins:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=15,
                  title=title + (f"\n{tf_text}" if tf_text else ""), title_fontsize=13)
    else:
        ax.legend(loc="upper right", frameon=False, fontsize=15)
        ax.text(0.04, 0.95, title + (f"\n{tf_text}" if tf_text else ""),
                transform=ax.transAxes, ha="left", va="top", fontsize=13, linespacing=1.4)

    valid = np.isfinite(r) & np.isfinite(sr)
    rax.axhline(1.0, color="black", linewidth=1.0)
    rax.errorbar(centers[valid], r[valid], yerr=sr[valid], fmt="o", color="black", markersize=4 if search_bins else 6, elinewidth=1.2)
    precise = valid & (sr < 0.25)
    low, high = 0.5, 1.5
    if precise.any():
        low = min(low, np.floor((r[precise] - sr[precise]).min() * 10) / 10)
        high = max(high, np.ceil((r[precise] + sr[precise]).max() * 10) / 10)
    low, high = max(low, 0.0), min(high, 2.5)
    rax.set_ylim(low, high)
    span = high - low
    for beyond, edge, marker in ((r > high, high - 0.06 * span, "^"), (r < low, low + 0.06 * span, "v")):
        mark = valid & beyond
        rax.plot(centers[mark], np.full(mark.sum(), edge), marker=marker, color="black", linestyle="none", markersize=8)
    rax.set_ylabel("Pred. / Exp.")
    rax.set_xlabel(xlabel)
    rax.set_xlim(edges[0], edges[-1])
    if tick_labels is not None:
        rax.set_xticks(centers, tick_labels)
        rax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for x in separators:
        for axis in (ax, rax):
            axis.axvline(x, color="black", linestyle=(0, (4, 4)), linewidth=1.0)
    if search_bins:
        _draw_search_bin_separators(ax, rax)
        rax.set_xticks(np.arange(20, 180, 20))
    meta = [{"sample_type": "MC", "era": {"name": "2024", "lumi": round(lumi, 2), "energy": 13.6}}]
    saveFigVariants(fig, ax, out, meta, plot_configuration=PlotConfiguration(cms_text="Preliminary", cms_text_pos=0, image_type=[".png", ".pdf"],
                                                                                lumi_text=lumi_text),
                    metadata={"plot": out.name, "tf": tf_text}, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_table(path, labels, res, extra_columns=None, tf_used=None):
    keys = ("expectation", "expectation_stat", "cr", "cr_stat", "tf_eff", "prediction", "prediction_stat", "prediction_stat_naive",
            "ratio", "ratio_stat", "ratio_stat_naive")
    extra_columns = extra_columns or {}
    with path.open("w", newline="") as handle:
        fields = ["bin"] + list(extra_columns) + (["tf_used", "tf_used_stat"] if tf_used else []) + list(keys) + ["pull", "flags"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, label in enumerate(labels):
            row = {"bin": label, **{k: v[i] for k, v in extra_columns.items()}}
            if tf_used:
                row["tf_used"], row["tf_used_stat"] = f"{tf_used[0][i]:.6g}", f"{tf_used[1][i]:.6g}"
            row.update({k: f"{res[k][i]:.6g}" for k in keys})
            row["pull"] = f"{(res['ratio'][i] - 1) / res['ratio_stat'][i]:.4g}" if res["ratio_stat"][i] > 0 else "nan"
            flags = []
            if res["expectation"][i] <= 0:
                flags.append("expectation<=0")
            if res["cr"][i] <= 0:
                flags.append("cr<=0")
            if res["undefined"][i]:
                flags.append("tf_undefined")
            if np.isfinite(res["ratio_stat"][i]) and res["ratio_stat"][i] >= MEANINGFUL:
                flags.append("low_stat(ratio_stat>=0.2)")
            row["flags"] = ";".join(flags)
            writer.writerow(row)


def write_tf_table(path, names, tf, members):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tf_category", "definition", "0l_ll", "0l_ll_stat", "1l_ll", "1l_ll_stat", "tf", "tf_stat", "search_bins"])
        for c, name in enumerate(names):
            writer.writerow([c, name, f"{tf['A'][c]:.6g}", f"{tf['A_stat'][c]:.6g}", f"{tf['B'][c]:.6g}", f"{tf['B_stat'][c]:.6g}",
                             f"{tf['tf'][c]:.6g}", f"{tf['tf_stat'][c]:.6g}", " ".join(str(b) for b in members[c])])


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def ll(grouped, name):
    return (sum(grouped[k][name][0] for k in MAIN), sum(grouped[k][name][1] for k in MAIN), grouped["wjets"][name][2])


def main():
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    lumi = json.loads(args.luminosity.read_text())["L_effective_fb"]
    lumi_text = f"2024, {lumi:.1f} fb$^{{-1}}$ (13.6 TeV)"
    report = [f"MC closure of the lost-lepton TF method (MC only). Displayed yields normalized to {lumi:.6f} fb^-1 "
              f"(effective luminosity of the processed 2024C-I JetMET data, {args.luminosity})."]
    det0, det1 = {}, {}
    g0, f0, _ = load_mc(args.mc_0l_dirs, lumi, 46, report, pipeline_name=PIPELINE_0L, names=NAMES, label="0L MC", details=det0)
    g1, f1, _ = load_mc(args.mc_1l_dirs, lumi, 46, report, pipeline_name=PIPELINE_1L, names=NAMES, label="1l CR MC", details=det1)
    for key in MAIN:
        if det0["members"][key] != det1["members"][key]:
            raise ValueError(f"LL group {key} differs between 0L and 1l")
    if f0 != f1:
        raise ValueError("0L and 1l MC normalized differently")
    report.append("Checks: LL = W+jets + ttbar + single top on both sides, identical sample lists ("
                  + ", ".join(f"{k} {len(det0['members'][k])}" for k in MAIN) + "); both normalized with mergeAndScale "
                  f"(sign_genweight, lumi*xsec/sum sign(genWeight)) and the same luminosity factor {f0:.6f}; QCD, diboson, Znunu excluded.")

    rows, categories = search_bin_table()
    x0, v0, e0 = ll(g0, SB)
    x1, v1, e1 = ll(g1, SB)
    x0, v0, x1, v1 = x0[1:-1], v0[1:-1], x1[1:-1], v1[1:-1]
    if len(x0) != N_BINS or not np.allclose(e0, np.arange(0.5, N_BINS + 1.0)) or not np.array_equal(e0, e1):
        raise ValueError("SearchBinYield binning")
    r0, _, _ = ll(det0["reference"], SB)
    r1, _, _ = ll(det1["reference"], SB)
    r0, r1 = r0[1:-1], r1[1:-1]
    neg = [(rows[i]["bin"], f"0L {x0[i]:.3g}" if x0[i] < 0 else "", f"1l {x1[i]:.3g}" if x1[i] < 0 else "") for i in range(N_BINS) if x0[i] < 0 or x1[i] < 0]
    report.append(f"Negative weighted LL yields (search bins): {neg if neg else 'none'}; zero 0L LL: {[rows[i]['bin'] for i in range(N_BINS) if x0[i] == 0]}; "
                  f"zero 1l LL: {[rows[i]['bin'] for i in range(N_BINS) if x1[i] == 0]}")

    njet_idx = np.array([r["njet_idx"] for r in rows])
    nb_idx = np.array([r["nb_idx"] for r in rows])
    kin_idx = np.array([r["kin_idx"] for r in rows])
    cat_njnb = np.array([r["category"] - 1 for r in rows])
    cat_nb3 = np.minimum(nb_idx, 2)
    cat_nj = njet_idx
    mht_lows = sorted({k[0] for k in KINEMATIC_BINS})
    grp_htmiss = np.array([mht_lows.index(KINEMATIC_BINS[k][0]) for k in kin_idx])
    ht_keys = []
    for mht_low, _, ht_low, ht_high in KINEMATIC_BINS:
        key = (mht_low >= 850, ht_high if mht_low < 850 else ht_low)
        if key not in ht_keys:
            ht_keys.append(key)
    grp_ht = np.array([ht_keys.index((KINEMATIC_BINS[k][0] >= 850, KINEMATIC_BINS[k][3] if KINEMATIC_BINS[k][0] < 850 else KINEMATIC_BINS[k][2]))
                       for k in kin_idx])
    ht_labels = []
    for low_mht, value in ht_keys:
        if not low_mht:
            ht_labels.append({600.0: "300–600", 1200.0: "600–1200", None: "≥1200"}[value])
        else:
            ht_labels.append({850.0: "850–1700", 1700.0: "≥1700"}[value])

    def fmt(x):
        return f"{x:g}"

    tests = {
        "htmiss": dict(cat=cat_njnb, grp=grp_htmiss, cat_names=[f"Njet {c['njet']}, Nb {c['nb']}" for c in categories],
                       labels=["300–350", "350–600", "600–850", "≥850"], xlabel=r"$H_{T}^{miss}$ [GeV] (search-region intervals)",
                       tf_text=r"TF per ($N_{\rm jet}$, $N_{b}$), integrated over $H_{T}$, $H_{T}^{miss}$"),
        "ht": dict(cat=cat_njnb, grp=grp_ht, cat_names=[f"Njet {c['njet']}, Nb {c['nb']}" for c in categories],
                   labels=ht_labels, xlabel=r"$H_{T}$ [GeV] ($H_{T}^{miss}$ < 850 | $\geq$ 850 GeV)", separators=(2.5,),
                   tf_text=r"TF per ($N_{\rm jet}$, $N_{b}$), integrated over $H_{T}$, $H_{T}^{miss}$"),
        "njet": dict(cat=cat_nb3, grp=njet_idx, cat_names=["Nb 0", "Nb 1", "Nb >=2"],
                     labels=["2–3", "4–5", "6–7", "8–9", "≥10"], xlabel=r"$N_{\rm jet}$",
                     tf_text=r"TF per $N_{b}$ (0, 1, $\geq$2), integrated over $N_{\rm jet}$, $H_{T}$, $H_{T}^{miss}$"),
        "nbjet": dict(cat=cat_nj, grp=nb_idx, cat_names=[f"Njet {c}" for c in ("2-3", "4-5", "6-7", "8-9", ">=10")],
                      labels=["0", "1", "2", "≥3"], xlabel=r"$N_{b}$ ($N_{b}$ = 2 includes $\geq$2 for $N_{\rm jet}$ 2–3)",
                      tf_text=r"TF per $N_{\rm jet}$, integrated over $N_{b}$, $H_{T}$, $H_{T}^{miss}$"),
        "search_bins": dict(cat=cat_njnb, grp=np.arange(N_BINS), cat_names=[f"Njet {c['njet']}, Nb {c['nb']}" for c in categories],
                            labels=[str(r["bin"]) for r in rows], xlabel="Search region bin number",
                            tf_text=r"TF per ($N_{\rm jet}$, $N_{b}$)" + "\n" + r"integrated over $H_{T}$, $H_{T}^{miss}$"),
    }
    all_metrics = []
    for name, t in tests.items():
        res, tf = closure(x0, v0, x1, v1, t["cat"], t["grp"])
        # The TF must be coarser than the plotted grouping: every TF category spans several plotted bins.
        spans = [len(set(t["grp"][t["cat"] == c])) for c in range(t["cat"].max() + 1)]
        if min(spans) < 2:
            raise ValueError(f"{name}: a TF category covers a single plotted bin (tautological closure)")
        _, tf_ref = closure(r0, v0, r1, v1, t["cat"], t["grp"])
        ok = np.isfinite(tf["tf"]) & (tf_ref["tf"] > 0)
        lumi_dev = float(np.max(np.abs(tf["tf"][ok] / tf_ref["tf"][ok] - 1)))
        if not lumi_dev < 1e-12:
            raise ValueError(f"{name}: TF depends on the common luminosity ({lumi_dev})")
        if not np.isclose(res["prediction"].sum(), res["expectation"].sum(), rtol=1e-9):
            raise ValueError(f"{name}: integrated prediction != integrated expectation")
        if not np.isclose(res["expectation"].sum(), x0.sum(), rtol=1e-12) or not np.isclose(res["cr"].sum(), x1.sum(), rtol=1e-12):
            raise ValueError(f"{name}: groups do not partition the search bins")
        nontrivial = float(np.nanmax(np.abs(res["ratio"] - 1)))
        members = [[rows[i]["bin"] for i in np.flatnonzero(t["cat"] == c)] for c in range(t["cat"].max() + 1)]
        write_tf_table(out / f"tf_used_{name}.csv", t["cat_names"], tf, members)
        if name == "search_bins":
            extra = {k: [r[k] for r in rows] for k in ("njet", "nb", "htmiss", "ht")}
            extra["tf_category"] = [t["cat_names"][c] for c in t["cat"]]
            write_table(out / f"closure_{name}.csv", t["labels"], res, extra, tf_used=(tf["tf"][t["cat"]], tf["tf_stat"][t["cat"]]))
            plot_closure(res, out / f"closure_{name}", lumi, lumi_text, edges=np.arange(0.5, N_BINS + 1.0), xlabel=t["xlabel"],
                         ylabel="Events / bin", tf_text=t["tf_text"], search_bins=True, figsize=(20, 10))
        else:
            used = {"tf_categories": [" | ".join(f"{t['cat_names'][c]}: {tf['tf'][c]:.4f}" for c in np.flatnonzero(res["S"][j] != 0))
                                      for j in range(len(t["labels"]))]}
            write_table(out / f"closure_{name}.csv", t["labels"], res, used)
            plot_closure(res, out / f"closure_{name}", lumi, lumi_text, edges=np.arange(len(t["labels"]) + 1) - 0.5, xlabel=t["xlabel"],
                         ylabel="Events / bin", tick_labels=t["labels"], tf_text=t["tf_text"], separators=t.get("separators", ()))
        m = metrics(res, name)
        m["tf_prescription"] = t["tf_text"].replace("\n", " ")
        all_metrics.append(m)
        report.append(f"{name}: TF categories {len(spans)} each spanning {min(spans)}-{max(spans)} plotted bins; TF unchanged under the common "
                      f"luminosity rescaling (max |rel dev| {lumi_dev:.1e}); sum Pred = sum Exp = {res['expectation'].sum():.6g} (by construction); "
                      f"max |Pred/Exp - 1| = {nontrivial:.3f} (not identically 1)")
        if name != "search_bins":
            report.append("    " + "; ".join(f"{lab}: E {res['expectation'][j]:.5g}+-{res['expectation_stat'][j]:.3g}, P {res['prediction'][j]:.5g}"
                                              f"+-{res['prediction_stat'][j]:.3g}, P/E {res['ratio'][j]:.3f}+-{res['ratio_stat'][j]:.3f} "
                                              f"(naive +-{res['ratio_stat_naive'][j]:.3f})" for j, lab in enumerate(t["labels"])))
        else:
            for nj in range(5):
                sel = njet_idx == nj
                ok = sel & np.isfinite(res["ratio"]) & (res["ratio_stat"] < MEANINGFUL)
                report.append(f"    search bins Njet {rows[np.flatnonzero(sel)[0]]['njet']}: meaningful bins {ok.sum()}/{sel.sum()}, "
                              f"median P/E {np.median(res['ratio'][ok]) if ok.any() else float('nan'):.3f}, "
                              f"P/E range {res['ratio'][ok].min() if ok.any() else float('nan'):.2f}-{res['ratio'][ok].max() if ok.any() else float('nan'):.2f}")
            for k in range(len(KINEMATIC_BINS)):
                sel = (kin_idx == k) & np.isfinite(res["ratio"]) & (res["ratio_stat"] < MEANINGFUL)
                mht_low, mht_high, ht_low, ht_high = KINEMATIC_BINS[k]
                report.append(f"    search bins kinematic cell {k + 1} (HTmiss {fmt(mht_low)}-{fmt(mht_high) if mht_high else 'inf'}, "
                              f"HT {fmt(ht_low)}-{fmt(ht_high) if ht_high else 'inf'}): meaningful {sel.sum()}, "
                              f"median P/E {np.median(res['ratio'][sel]) if sel.any() else float('nan'):.3f}")

    # Supplementary: fine-binned closure with one inclusive TF.
    for var in ("ht", "htmiss", "njet", "nbjet"):
        spec = VARIABLES[var]
        h0 = {spec["hist"]: ll(g0, spec["hist"])}
        h1 = {spec["hist"]: ll(g1, spec["hist"])}
        edges, f0v, f0e, _, _ = fine_display(h0, spec["hist"], spec["display"])
        _, f1v, f1e, _, _ = fine_display(h1, spec["hist"], spec["display"])
        n = len(f0v)
        res, tf = closure(f0v, f0e ** 2, f1v, f1e ** 2, np.zeros(n, dtype=int), np.arange(n))
        if not np.isclose(f0v.sum(), x0.sum(), rtol=1e-9):
            raise ValueError(f"{var}: fine histogram total != search-bin total")
        labels = [f"{edges[j]:g}-{edges[j + 1]:g}" for j in range(n)]
        write_table(out / f"closure_{var}_fine_inclusive_tf.csv", labels, res, tf_used=(np.full(n, tf["tf"][0]), np.full(n, tf["tf_stat"][0])))
        integer = spec.get("integer", False)
        plot_closure(res, out / f"closure_{var}_fine_inclusive_tf", lumi, lumi_text, edges=edges, xlabel=spec["xlabel"], ylabel=spec["ylabel"],
                     tick_labels=[f"{round(0.5 * (edges[j] + edges[j + 1])):d}" for j in range(n)] if integer else None,
                     tf_text=f"Single inclusive TF = {tf['tf'][0]:.4f}")
        m = metrics(res, f"{var}_fine_inclusive_tf")
        m["tf_prescription"] = f"one inclusive TF {tf['tf'][0]:.5f} +- {tf['tf_stat'][0]:.5f}"
        all_metrics.append(m)

    # Direct cross-check that the expectation is the 0L histogram itself (not reconstructed with the TF).
    jet0 = ll(g0, "JetN")
    jet_edges = jet0[2]
    centers = 0.5 * (jet_edges[1:] + jet_edges[:-1])
    direct = [jet0[0][1:-1][(centers >= lo) & (centers <= hi)].sum() for lo, hi in ((2, 3), (4, 5), (6, 7), (8, 9), (10, 99))]
    direct[-1] += jet0[0][-1]
    res_nj, _ = closure(x0, v0, x1, v1, cat_nb3, njet_idx)
    report.append("Expectation cross-check: Njet-group expectation from the search bins vs the 0L JetN histogram: "
                  + ", ".join(f"{a:.6g}/{b:.6g}" for a, b in zip(res_nj["expectation"], direct)))
    if not np.allclose(res_nj["expectation"], direct, rtol=1e-9):
        raise ValueError("expectation differs from the direct 0L JetN histogram")

    # Process-level content of the LL definition.
    tth = "tt_hadronic_2024"
    for label, det in (("0L", det0), ("1l", det1)):
        if tth in det["per_dataset"]:
            v = det["per_dataset"][tth][SB][0][1:-1].sum()
            total = (x0 if label == "0L" else x1).sum()
            report.append(f"{label} LL yield from the fully hadronic ttbar sample (TTto4Q, no prompt lepton): {v:.5g} of {total:.6g} ({v / total:.2%})")
    report.append("LL definition: process-level proxy only. All W+jets (WtoLNu), ttbar (2L2Nu, LNu2Q, 4Q) and single-top (incl. hadronic t-channel "
                  "and tW) events passing each selection are counted; no generator-level lost-e/mu or hadronic-tau tagging, no reco-gen "
                  "lepton matching in the 1l CR, and no lepton or b-tag scale factors. This is not the Run-2 'LL + Hadtau' definition.")

    with (out / "closure_metrics.csv").open("w", newline="") as handle:
        fields = sorted({k for m in all_metrics for k in m}, key=lambda k: (k != "test", k))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for m in all_metrics:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in m.items()})
    for m in all_metrics:
        report.append("Metrics " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
    prescription = {
        "expectation": "0L SR MC, W+jets + ttbar + single top, search-bin yields (sumw2 variances)",
        "prediction": "Pred_J = sum_{i in J} TF_c(i) * N1l_i with TF_c = sum_{i in c} N0L_i / sum_{i in c} N1l_i",
        "tests": {name: t["tf_text"].replace("\n", " ") for name, t in tests.items()},
        "supplementary": "fine-binned HT, HTmiss, Njet, Nb with one inclusive TF",
        "uncertainties": "first-order propagation with the full Jacobian over the independent elementary 0L and 1l bin yields "
                         "(captures TF-CR and prediction-expectation correlations); naive columns treat them as independent",
        "meaningful_bin": f"closure-ratio stat. uncertainty < {MEANINGFUL}",
        "chi2": "D^T C^+ D with D = Pred - Exp and its full covariance (pseudo-inverse; rank-deficient because sum D = 0); Gaussian approximation",
        "luminosity_fb": lumi,
        "run2_reference": "AN-18-271 v7 Sec. 7.1 and App. D: Average TF is per search bin (lepton SFs averaged per bin), applied to 1l CR "
                          "events and projected onto finer variables (Fig. 75), with generator-level LL+Hadtau and found-lepton definitions",
    }
    (out / "closure_prescription.json").write_text(json.dumps(prescription, indent=1))
    (out / "validation_summary.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
