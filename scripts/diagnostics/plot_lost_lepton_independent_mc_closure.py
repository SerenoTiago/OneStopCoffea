#!/usr/bin/env python3
"""Independent (odd/even) MC closure of the per-search-bin lost-lepton TF.

Input: the LL closure diagnostic production (W+jets, ttbar, single top only),
which fills SearchBin x EventParity and SearchBin x {HT, HTmiss, Njet, Nb} x
EventParity in both the 0L and the 1l CR pipeline in one pass.  EventParity =
event % 2.

For each search bin i the TF is derived from odd events and applied to even
events:

    TF_i^odd   = N0L_i^odd / N1l_i^odd
    Pred^even  = sum_i TF_i^odd * N1l_{i,v}^even       (v: plotted bin)
    Exp^even   = sum_i N0L_{i,v}^even

The four inputs (0L odd, 1l odd, 0L even, 1l even) are disjoint event sets
(0L and 1l are disjoint by the lepton veto; odd and even by parity), so they
are statistically independent and prediction and expectation are uncorrelated.
Uncertainties come from the stored sumw2 and are propagated to first order with
the full Jacobian; the covariance between plotted bins (shared TF_i) enters the
chi^2.  Search bins with N1l_i^odd <= 0 have no TF: they are excluded from both
prediction and expectation of every projection, and the excluded expectation is
reported.  Bins with ratio stat. uncertainty >= 0.2 or a TF relative
uncertainty >= 0.5 are flagged as sparse (open markers), never clipped.

Cross-check (CSV only): the same odd -> even closure with the TF coarsened to
(Njet, Nb) categories and to one inclusive TF, to separate the effect of the TF
granularity from that of statistical independence.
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
import matplotlib.ticker
import mplhep
import numpy as np

from plot_1l_cr_data_mc import ALL_MC_OUT
from plot_1l_cr_mc_composition import MAIN, VARIABLES, group_of
from plot_lost_lepton_mc_closure import EXP_COLOR, MEANINGFUL, PRED_COLOR, metrics
from plot_lost_lepton_search_bins_tf import N_BINS, PIPELINE_0L, PIPELINE_1L, search_bin_table

from analyzer.core.results import loadResults, mergeAndScale
from analyzer.modules.common.hadronic_susy import KINEMATIC_BINS
from analyzer.postprocessing.hadronic_susy import _draw_search_bin_separators
from analyzer.postprocessing.plots.common import PlotConfiguration
from analyzer.postprocessing.plots.utils import saveFigVariants

RUN = Path("analysis_products/production_runs/2026-11-02_010339_hadronic_susy_LL_closure_diag")
OUT = Path("analysis_products/plots/lost_lepton/independent_mc_closure/LL_closure_diag_2026-11-02")
EXPECTED_SAMPLES = 27
EVEN, ODD = 0, 1
HISTS = {"search_bins": "SearchBinParity", "htmiss": "SearchBinHTMissParity", "ht": "SearchBinHTParity",
         "njet": "SearchBinNJetParity", "nbjet": "SearchBinNBJetParity"}
SPARSE_TF = 0.5  # TF relative stat. uncertainty above which a search bin is flagged sparse
TF_TEXT = r"TF$_i$ = N$^{0\ell}_i$ / N$^{1\ell}_i$ per search bin, odd events" + "\n" + r"applied to even-event 1$\ell$ CR, compared with even 0$\ell$"
PRED_LABEL = r"Prediction: TF$_i^{\rm odd}$ $\times$ 1$\ell$ CR MC (even)"
EXP_LABEL = r"Expectation: 0$\ell$ SR MC (even)"
TITLE = "Lost lepton (W+jets, $t\\bar{t}$, single top)\nIndependent MC closure (odd TF $\\rightarrow$ even)"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dirs", type=Path, nargs="+", default=sorted(RUN.glob("background_results*")))
    parser.add_argument("--luminosity", type=Path, default=ALL_MC_OUT / "luminosity" / "luminosity.json")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    return parser.parse_args()


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

def central(h):
    return h[{"variation": "central"}] if "variation" in h.axes.name else h


def load(dirs, lumi, report):
    """Summed LL histograms {pipeline: {key: (values, variances, variable edges)}} at ``lumi``.

    Arrays have shape (174, [n_var + 2 with flow], 2 parities); search-bin and
    parity flow are verified empty or reported and dropped.
    """
    paths = sorted(str(p) for d in dirs for p in d.glob("*.result"))
    raw = loadResults(paths)
    status = []
    for d in raw.keys():
        if group_of(d) not in MAIN:
            raise ValueError(f"{d}: not W+jets, ttbar or single top")
        for s in raw[d]:
            x = raw[d][s]
            fs = x["_provenance"].file_set
            total = sum(fi.nevents for fi in fs.files.values())
            if x.metadata["sample_type"] != "MC" or x.metadata.get("mc_normalization") not in ("sign_genweight", "genweight"):
                raise ValueError(f"{s}: normalization {x.metadata.get('mc_normalization')}")
            if x["_gen_weight_sum"].n_events != fs.chunked_events:
                raise ValueError(f"{s}: gen-weight sum covers {x['_gen_weight_sum'].n_events} events, processed {fs.chunked_events}")
            status.append((d, s, fs.chunked_events, total))
    incomplete = [r for r in status if r[2] != r[3]]
    if len(status) != EXPECTED_SAMPLES or incomplete:
        raise ValueError(f"{len(status)} samples, incomplete {incomplete}")
    groups = {k: sorted(s for d, s, _, _ in status if group_of(d) == k) for k in MAIN}
    report.append(f"Input: {len(paths)} result files from {[str(d) for d in dirs]} -> {len(status)} samples, all processed == n_events "
                  f"({sum(r[2] for r in status)} events); " + ", ".join(f"{k} {len(v)}" for k, v in groups.items()) + "; no QCD, Z, diboson, data or signal")

    scaled = mergeAndScale(loadResults(paths), luminosity_override=lumi)
    out = {}
    for pipe in (PIPELINE_0L, PIPELINE_1L):
        acc = {}
        for d in scaled.keys():
            for key, name in HISTS.items():
                h = central(scaled[d]["pipelines"][pipe][name].histogram)
                v, w = h.values(flow=True), h.variances(flow=True)
                if key in acc:
                    acc[key] = (acc[key][0] + v, acc[key][1] + w, acc[key][2])
                else:
                    edges = h.axes[1].edges if h.ndim == 3 else None
                    if not (np.allclose(h.axes[0].edges, np.arange(0.5, N_BINS + 1.0)) and np.allclose(h.axes[-1].edges, [-0.5, 0.5, 1.5])):
                        raise ValueError(f"{name}: unexpected search-bin or parity binning")
                    acc[key] = (v, w, edges)
        out[pipe] = {}
        for key, (v, w, edges) in acc.items():
            if v[..., 0].sum() != 0 or v[..., -1].sum() != 0:
                raise ValueError(f"{pipe}/{key}: parity flow not empty")
            if key == "search_bins":
                report.append(f"{pipe}: search-bin flow (events in no search bin, excluded): under {v[0].sum():.4g}, over {v[-1].sum():.4g}")
            out[pipe][key] = (v[1:-1, ..., 1:3], w[1:-1, ..., 1:3], edges)
        base_v, base_w, _ = out[pipe]["search_bins"]
        for key in ("htmiss", "ht", "njet", "nbjet"):
            v, w, _ = out[pipe][key]
            if not (np.allclose(v.sum(axis=1), base_v, rtol=1e-9, atol=1e-9) and np.allclose(w.sum(axis=1), base_w, rtol=1e-9, atol=1e-9)):
                raise ValueError(f"{pipe}/{key}: projection over the variable (incl. flow) != SearchBinParity")
    report.append("Normalization: mergeAndScale (lumi * xsec / D, D = generator-weight sum of the stored mc_normalization) with luminosity_override; the TF is a ratio of "
                  "identically normalized yields and is luminosity independent. Every SearchBin x variable x parity histogram, "
                  "summed over the variable incl. flow, reproduces SearchBinParity (values and sumw2) in both pipelines.")
    return out, groups


# ----------------------------------------------------------------------------
# Closure algebra (independent inputs)
# ----------------------------------------------------------------------------

def closure_oe(a, va, b, vb, cat, S, VS, E, VE):
    """Odd-derived TF applied to even events.

    a/va, b/vb: odd 0L / 1l yields and variances per search bin; cat: TF
    category of each search bin (arange for per-bin TF); S/VS: even 1l yields
    (search bin x plotted bin); E/VE: even 0L yields (search bin x plotted bin).
    """
    ncat = cat.max() + 1
    A, B = np.bincount(cat, a, ncat), np.bincount(cat, b, ncat)
    VA, VB = np.bincount(cat, va, ncat), np.bincount(cat, vb, ncat)
    good = B > 0
    Bs = np.where(good, B, 1.0)
    tf = np.where(good, A / Bs, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        tf_stat = np.where(good, np.sqrt(VA / Bs ** 2 + A ** 2 * VB / Bs ** 4), np.nan)
    use = good[cat]  # search bins with a defined TF
    tfi = np.where(use, tf[cat], 0.0)
    M = (cat[None, :] == np.arange(ncat)[:, None]) & use[None, :]  # category x search bin
    Sc = (M.astype(float) @ S).T  # plotted bin x category
    P = Sc @ np.where(good, tf, 0.0)
    JA, JB = Sc / Bs[None, :], -Sc * (A / Bs ** 2)[None, :]
    var_cr = (tfi[:, None] ** 2 * VS).sum(axis=0)
    cov_tf = (JA * VA) @ JA.T + (JB * VB) @ JB.T
    covP = cov_tf + np.diag(var_cr)
    Eu, VEu = E[use].sum(axis=0), VE[use].sum(axis=0)
    varP = np.diag(covP)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(Eu > 0, P / Eu, np.nan)
        ratio_stat = np.where(Eu > 0, np.sqrt(varP / Eu ** 2 + P ** 2 * VEu / Eu ** 4), np.nan)
    return {
        "expectation": Eu, "expectation_stat": np.sqrt(VEu), "cr": S[use].sum(axis=0), "cr_stat": np.sqrt(VS[use].sum(axis=0)),
        "prediction": P, "prediction_stat": np.sqrt(varP), "prediction_stat_tf": np.sqrt(np.diag(cov_tf)), "prediction_stat_cr": np.sqrt(var_cr),
        "ratio": ratio, "ratio_stat": ratio_stat,
        "expectation_excluded": E[~use].sum(axis=0), "cr_excluded": S[~use].sum(axis=0),
        "cov_diff": covP + np.diag(VEu), "undefined": np.zeros(len(P), bool),
    }, {"A": A, "A_stat": np.sqrt(VA), "B": B, "B_stat": np.sqrt(VB), "tf": tf, "tf_stat": tf_stat}


def fold(v, edges, display):
    """Fold the variable axis (with flow, axis 1) into the display range: shape (174, n_shown, ...)."""
    low, high = display
    first, last = int(np.argmin(np.abs(edges - low))), int(np.argmin(np.abs(edges - high)))
    if not (np.isclose(edges[first], low) and np.isclose(edges[last], high)):
        raise ValueError(f"display range {display} not on bin edges")
    shown = v[:, first + 1:last + 1].copy()
    below, above = v[:, :first + 1].sum(axis=1), v[:, last + 1:].sum(axis=1)
    shown[:, 0] += below
    shown[:, -1] += above
    return edges[first:last + 1], shown, below.sum(axis=0), above.sum(axis=0)


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------

def plot(res, flags, out, lumi, lumi_text, *, edges, xlabel, ylabel, tick_labels=None, search_bins=False, figsize=(12, 11), separators=(),
         split=True):
    centers = 0.5 * (edges[1:] + edges[:-1])
    widths = np.diff(edges)
    E, sE, P, sP = res["expectation"], res["expectation_stat"], res["prediction"], res["prediction_stat"]
    r, sr = res["ratio"], res["ratio_stat"]
    sparse, invalid = flags["sparse"], flags["invalid"]
    plt.style.use(mplhep.style.CMS)
    fig, (ax, rax) = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": (3, 1), "hspace": 0.06})
    ax.stairs(np.where(P > 0, P, np.nan), edges, color=PRED_COLOR, linewidth=2.0, label=PRED_LABEL)
    ax.bar(centers, 2 * sP, bottom=P - sP, width=widths, color=PRED_COLOR, alpha=0.25, linewidth=0.0)
    show = E > 0
    ax.errorbar(centers[show], E[show], yerr=np.minimum(sE[show], E[show] * (1 - 1e-9)), xerr=None if search_bins else widths[show] / 2,
                fmt="o", color=EXP_COLOR, markersize=4 if search_bins else 6, elinewidth=1.2, label=EXP_LABEL)
    ax.set_yscale("log")
    positive = np.concatenate((E[E > 0], P[P > 0]))
    ax.set_ylim(positive.min() * 0.2, positive.max() * (400 if search_bins else 300))
    ax.set_ylabel(ylabel)
    handles, labels = ax.get_legend_handles_labels()
    for axis in (ax, rax):
        for j in np.flatnonzero(invalid):
            axis.axvspan(edges[j], edges[j + 1], facecolor="none", edgecolor="0.5", hatch="///", linewidth=0.0)
    if invalid.any():
        handles.append(matplotlib.patches.Patch(facecolor="none", edgecolor="0.5", hatch="///"))
        labels.append(r"TF undefined (N$^{1\ell,\rm odd}$ $\leq$ 0)")
    if split and sparse.any():
        handles.append(matplotlib.lines.Line2D([], [], marker="o", markerfacecolor="white", color="black", linestyle="none"))
        labels.append(f"Sparse (ratio unc. $\\geq$ {MEANINGFUL} or TF rel. unc. $\\geq$ {SPARSE_TF})")
    if search_bins:
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=15,
                  title=TITLE + "\n" + TF_TEXT, title_fontsize=13)
    else:
        ax.legend(handles, labels, loc="upper right", frameon=False, fontsize=14)
        ax.text(0.04, 0.95, TITLE, transform=ax.transAxes, ha="left", va="top", fontsize=13, linespacing=1.4)

    valid = np.isfinite(r) & np.isfinite(sr)
    rax.axhline(1.0, color="black", linewidth=1.0)
    ms = 4 if search_bins else 6
    groups = ((valid & ~sparse, "black"), (valid & sparse, "white")) if split else ((valid, "black"),)
    for sel, face in groups:
        rax.errorbar(centers[sel], r[sel], yerr=sr[sel], fmt="o", color="black", markerfacecolor=face, markersize=ms, elinewidth=1.2)
    precise = valid & ~sparse
    low, high = 0.5, 1.5
    if precise.any():
        low = min(low, np.floor((r[precise] - sr[precise]).min() * 10) / 10)
        high = max(high, np.ceil((r[precise] + sr[precise]).max() * 10) / 10)
    low, high = max(low, 0.0), min(high, 2.5)
    rax.set_ylim(low, high)
    span = high - low
    # Points outside the ratio range are marked with arrows at the frame edge (values in the CSV).
    for beyond, edge, marker in ((r > high, high - 0.06 * span, "^"), (r < low, low + 0.06 * span, "v")):
        mark = valid & beyond
        rax.plot(centers[mark], np.full(mark.sum(), edge), marker=marker, color="black", markerfacecolor="white" if search_bins and split else "black",
                 linestyle="none", markersize=8)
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
    saveFigVariants(fig, ax, out, meta, plot_configuration=PlotConfiguration(cms_text="Preliminary", cms_text_pos=0,
                                                                                image_type=[".png", ".pdf"], lumi_text=lumi_text),
                    metadata={"plot": out.name, "tf": TF_TEXT}, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def plot_both(res, flags, out, *args, **kwargs):
    """Main plot without the sparse distinction, plus <name>_sparseVSnonsparse with sparse bins as open markers."""
    plot(res, flags, out, *args, split=False, **kwargs)
    plot(res, flags, out.with_name(out.name + "_sparseVSnonsparse"), *args, split=True, **kwargs)


def projection_flags(res, S, tf_used, sb_sparse):
    """Sparse/excluded flags for a projection with even 1l content S (search bin x plotted bin)."""
    P = res["prediction"]
    sparse_share = np.where(P != 0, (np.nan_to_num(tf_used)[:, None] * S)[sb_sparse].sum(axis=0) / np.where(P != 0, P, 1), 0)
    flags = {"invalid": np.zeros(len(P), bool), "sparse": ~np.isfinite(res["ratio"]) | (res["ratio_stat"] >= MEANINGFUL) | (sparse_share > 0.5)}
    text = []
    for j in range(len(P)):
        f = []
        if res["expectation_excluded"][j] or res["cr_excluded"][j]:
            f.append(f"tf_undefined_bins_excluded(Exp {res['expectation_excluded'][j]:.3g}, CR {res['cr_excluded'][j]:.3g})")
        if res["expectation"][j] <= 0:
            f.append("expectation<=0(ratio undefined)")
        if np.isfinite(res["ratio_stat"][j]) and res["ratio_stat"][j] >= MEANINGFUL:
            f.append(f"low_stat(ratio_stat>={MEANINGFUL})")
        if sparse_share[j] > 0.5:
            f.append(f"pred_from_sparse_tf_bins({sparse_share[j]:.2f})")
        text.append(";".join(f))
    return flags, sparse_share, text


def search_bin_groupings(rows):
    """Search-bin groupings of the coarse closure plots (HTmiss intervals, HT | HTmiss, Njet, Nb)."""
    njet_idx = np.array([r["njet_idx"] for r in rows])
    nb_idx = np.array([r["nb_idx"] for r in rows])
    kin_idx = np.array([r["kin_idx"] for r in rows])
    mht_lows = sorted({k[0] for k in KINEMATIC_BINS})
    grp_htmiss = np.array([mht_lows.index(KINEMATIC_BINS[k][0]) for k in kin_idx])
    ht_keys = []
    for mht_low, _, ht_low, ht_high in KINEMATIC_BINS:
        key = (mht_low >= 850, ht_high if mht_low < 850 else ht_low)
        if key not in ht_keys:
            ht_keys.append(key)
    grp_ht = np.array([ht_keys.index((KINEMATIC_BINS[k][0] >= 850, KINEMATIC_BINS[k][3] if KINEMATIC_BINS[k][0] < 850 else KINEMATIC_BINS[k][2]))
                       for k in kin_idx])
    ht_labels = [{600.0: "300–600", 1200.0: "600–1200", None: "≥1200"}[value] if not high_mht else {850.0: "850–1700", 1700.0: "≥1700"}[value]
                 for high_mht, value in ht_keys]
    return {
        "htmiss": dict(grp=grp_htmiss, labels=["300–350", "350–600", "600–850", "≥850"], xlabel=r"$H_{T}^{miss}$ [GeV] (search-region intervals)"),
        "ht": dict(grp=grp_ht, labels=ht_labels, xlabel=r"$H_{T}$ [GeV] ($H_{T}^{miss}$ < 850 | $\geq$ 850 GeV)", separators=(2.5,)),
        "njet": dict(grp=njet_idx, labels=["2–3", "4–5", "6–7", "8–9", "≥10"], xlabel=r"$N_{\rm jet}$"),
        "nbjet": dict(grp=nb_idx, labels=["0", "1", "2", "≥3"], xlabel=r"$N_{b}$ ($N_{b}$ = 2 includes $\geq$2 for $N_{\rm jet}$ 2–3)"),
    }


def write_table(path, labels, res, extra):
    keys = ("expectation", "expectation_stat", "cr", "cr_stat", "prediction", "prediction_stat", "prediction_stat_tf", "prediction_stat_cr",
            "ratio", "ratio_stat", "expectation_excluded", "cr_excluded")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["bin"] + [k for k in extra if k != "flags"] + list(keys) + ["pull", "flags"])
        writer.writeheader()
        for j, label in enumerate(labels):
            row = {"bin": label, **{k: v[j] for k, v in extra.items() if k != "flags"}, **{k: repr(float(res[k][j])) for k in keys}}
            row["pull"] = repr(float((res["ratio"][j] - 1) / res["ratio_stat"][j])) if res["ratio_stat"][j] > 0 else "nan"
            row["flags"] = extra["flags"][j]
            writer.writerow(row)


def main():
    args = parse_args()
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; choose a new --output-dir")
    out.mkdir(parents=True, exist_ok=True)
    lumi = json.loads(args.luminosity.read_text())["L_effective_fb"]
    lumi_text = f"2024, {lumi:.1f} fb$^{{-1}}$ (13.6 TeV)"
    report = [f"Independent odd/even MC closure of the per-search-bin lost-lepton TF; yields normalized to {lumi:.6f} fb^-1 ({args.luminosity})."]
    h, groups = load(args.results_dirs, lumi, report)
    rows, categories = search_bin_table()

    n0, w0, _ = h[PIPELINE_0L]["search_bins"]
    n1, w1, _ = h[PIPELINE_1L]["search_bins"]
    a, va, b, vb = n0[:, ODD], w0[:, ODD], n1[:, ODD], w1[:, ODD]
    for label, p in ((PIPELINE_0L, n0), (PIPELINE_1L, n1)):
        report.append(f"{label}: even {p[:, EVEN].sum():.6g}, odd {p[:, ODD].sum():.6g} (odd fraction {p[:, ODD].sum() / p.sum():.4f})")
    per_bin = np.arange(N_BINS)

    # Search-bin closure.
    eye = np.eye(N_BINS)
    res, tf = closure_oe(a, va, b, vb, per_bin, eye * n1[:, EVEN], eye * w1[:, EVEN], eye * n0[:, EVEN], eye * w0[:, EVEN])
    tf_rel = np.where(tf["tf"] > 0, tf["tf_stat"] / np.where(tf["tf"] > 0, tf["tf"], 1), np.inf)
    undefined_tf = b <= 0
    sb_flags = {"invalid": undefined_tf,
                "sparse": ~undefined_tf & (~np.isfinite(res["ratio"]) | (res["ratio_stat"] >= MEANINGFUL) | (tf_rel >= SPARSE_TF))}
    flag_text = []
    for i in range(N_BINS):
        f = []
        if b[i] <= 0:
            f.append(f"tf_undefined(N1l_odd={b[i]:.3g})")
        if a[i] < 0:
            f.append("N0L_odd<0")
        if a[i] == 0 and b[i] > 0:
            f.append("N0L_odd=0(TF=0)")
        if n1[i, EVEN] <= 0:
            f.append(f"N1l_even<={n1[i, EVEN]:.3g}")
        if n0[i, EVEN] <= 0:
            f.append(f"N0L_even<={n0[i, EVEN]:.3g}(ratio undefined)")
        if np.isfinite(res["ratio_stat"][i]) and res["ratio_stat"][i] >= MEANINGFUL:
            f.append(f"low_stat(ratio_stat>={MEANINGFUL})")
        if b[i] > 0 and tf_rel[i] >= SPARSE_TF:
            f.append(f"sparse_tf(rel>={SPARSE_TF})")
        flag_text.append(";".join(f))
    extra = {k: [r[k] for r in rows] for k in ("njet", "nb", "htmiss", "ht")}
    extra.update({"N0L_odd": [repr(float(x)) for x in a], "N0L_odd_stat": [repr(float(x)) for x in np.sqrt(va)],
                  "N1L_odd": [repr(float(x)) for x in b], "N1L_odd_stat": [repr(float(x)) for x in np.sqrt(vb)],
                  "TF_odd": [repr(float(x)) for x in tf["tf"]], "TF_odd_stat": [repr(float(x)) for x in tf["tf_stat"]], "flags": flag_text})
    write_table(out / "closure_search_bins.csv", [r["bin"] for r in rows], res, extra)
    plot_both(res, sb_flags, out / "closure_search_bins", lumi, lumi_text, edges=np.arange(0.5, N_BINS + 1.0), xlabel="Search region bin number",
         ylabel="Events / bin", search_bins=True, figsize=(20, 10))
    all_metrics = [dict(metrics(res, "search_bins"), tf_prescription="per search bin, odd -> even")]
    valid = np.isfinite(res["ratio"])
    report += [
        f"Search bins: TF defined (N1l_odd > 0) in {(~undefined_tf).sum()}/174; undefined in {[rows[i]['bin'] for i in np.flatnonzero(undefined_tf)]}; "
        f"N0L_odd <= 0 in {[rows[i]['bin'] for i in np.flatnonzero(a <= 0)]}; closure ratio defined in {valid.sum()}/174; "
        f"N0L_even <= 0 in {[rows[i]['bin'] for i in np.flatnonzero(n0[:, EVEN] <= 0)]}; sparse (flagged) {sb_flags['sparse'].sum()}; "
        f"non-sparse with defined ratio {(valid & ~sb_flags['sparse']).sum()}",
        f"Negative weighted yields: 0L odd {[rows[i]['bin'] for i in np.flatnonzero(a < 0)]}, 1l odd {[rows[i]['bin'] for i in np.flatnonzero(b < 0)]}, "
        f"0L even {[rows[i]['bin'] for i in np.flatnonzero(n0[:, EVEN] < 0)]}, 1l even {[rows[i]['bin'] for i in np.flatnonzero(n1[:, EVEN] < 0)]}",
    ]

    njet_idx = np.array([r["njet_idx"] for r in rows])
    nb_idx = np.array([r["nb_idx"] for r in rows])
    kin_idx = np.array([r["kin_idx"] for r in rows])
    cat_njnb = np.array([r["category"] - 1 for r in rows])
    good = valid & ~sb_flags["sparse"]
    r_sb, s_sb = res["ratio"], res["ratio_stat"]
    for nj in range(5):
        sel = (njet_idx == nj) & good
        allsel = njet_idx == nj
        w = 1 / s_sb[sel] ** 2
        report.append(f"    Njet {rows[np.flatnonzero(allsel)[0]]['njet']}: non-sparse {sel.sum()}/{allsel.sum()}, median P/E {np.median(r_sb[sel]):.3f}, "
                      f"weighted mean {np.sum(w * r_sb[sel]) / w.sum():.3f}, summed P/E {res['prediction'][allsel & valid].sum() / res['expectation'][allsel & valid].sum():.3f}")
    for k, (mht_low, mht_high, ht_low, ht_high) in enumerate(KINEMATIC_BINS):
        sel = (kin_idx == k) & good
        allsel = (kin_idx == k) & valid
        report.append(f"    kinematic cell {k + 1} (HTmiss {mht_low:g}-{mht_high or 'inf'}, HT {ht_low:g}-{ht_high or 'inf'}): non-sparse {sel.sum()}, "
                      f"median P/E {np.median(r_sb[sel]) if sel.any() else float('nan'):.3f}, "
                      f"summed P/E {res['prediction'][allsel].sum() / res['expectation'][allsel].sum():.3f}")
    pulls = (r_sb[good] - 1) / s_sb[good]
    worst = np.argsort(-np.abs(np.where(good, (r_sb - 1) / s_sb, 0)))[:10]
    report.append("    largest |pull| non-sparse bins: " + "; ".join(
        f"bin {rows[i]['bin']} (Njet {rows[i]['njet']}, Nb {rows[i]['nb']}, HTmiss {rows[i]['htmiss']}, HT {rows[i]['ht']}) P/E {r_sb[i]:.3f}+-{s_sb[i]:.3f} pull {(r_sb[i] - 1) / s_sb[i]:+.2f}"
        for i in worst))
    report.append(f"    non-sparse pulls: mean {pulls.mean():+.3f}, rms {pulls.std():.3f}, |pull|<1 {np.mean(np.abs(pulls) < 1):.3f}, |pull|<2 {np.mean(np.abs(pulls) < 2):.3f}")

    # Kinematic projections from SearchBin x variable x parity.
    comparison = []
    tf_used = np.where(undefined_tf, np.nan, tf["tf"])
    for var in ("htmiss", "ht", "njet", "nbjet"):
        spec = VARIABLES[var]
        v0, q0, edges = h[PIPELINE_0L][var]
        v1, q1, _ = h[PIPELINE_1L][var]
        shown_edges, S, below1, above1 = fold(v1[..., EVEN], edges, spec["display"])
        _, VS, _, _ = fold(q1[..., EVEN], edges, spec["display"])
        _, E, below0, above0 = fold(v0[..., EVEN], edges, spec["display"])
        _, VE, _, _ = fold(q0[..., EVEN], edges, spec["display"])
        n = S.shape[1]
        res_v, _ = closure_oe(a, va, b, vb, per_bin, S, VS, E, VE)
        # Sparse: ratio poorly measured, or prediction dominated (>50%) by search bins with a sparse TF.
        flags, sparse_share, ftxt = projection_flags(res_v, S, tf_used, sb_flags["sparse"])
        integer = spec.get("integer", False)
        labels = [f"{round(0.5 * (shown_edges[j] + shown_edges[j + 1])):d}" if integer else f"{shown_edges[j]:g}-{shown_edges[j + 1]:g}" for j in range(n)]
        if integer:
            labels[-1] = f"≥{labels[-1]}"
        write_table(out / f"closure_{var}.csv", labels, res_v, {"pred_share_from_sparse_tf_bins": [f"{x:.4g}" for x in sparse_share], "flags": ftxt})
        plot_both(res_v, flags, out / f"closure_{var}", lumi, lumi_text, edges=shown_edges, xlabel=spec["xlabel"], ylabel=spec["ylabel"],
             tick_labels=labels if integer else None)
        m = metrics(res_v, var)
        m["tf_prescription"] = "per search bin, odd -> even"
        all_metrics.append(m)
        report.append(f"{var}: display {spec['display']}, folded into first/last bin: 0L even below {below0.sum():.4g} above {above0.sum():.4g}, "
                      f"1l even below {below1.sum():.4g} above {above1.sum():.4g}; excluded (TF undefined) Exp {res_v['expectation_excluded'].sum():.4g}, "
                      f"CR {res_v['cr_excluded'].sum():.4g}")
        report.append("    " + "; ".join(f"{labels[j]}: P/E {res_v['ratio'][j]:.3f}+-{res_v['ratio_stat'][j]:.3f}" for j in range(n)))

        # Cross-check: same odd -> even closure with coarser TFs (CSV only).
        variants = {"per_search_bin": per_bin, "njet_nb_category": cat_njnb, "inclusive": np.zeros(N_BINS, int)}
        out_rows = {}
        for vname, cat in variants.items():
            r_c, _ = closure_oe(a, va, b, vb, cat, S, VS, E, VE)
            out_rows[vname] = r_c
            mc = metrics(r_c, f"{var}_{vname}")
            comparison.append({"variable": var, "tf": vname, "overall_ratio": mc["overall_ratio"], "chi2_meaningful": mc.get("chi2_meaningful"),
                               "ndf_meaningful": mc.get("ndf_meaningful"), "rms_dev_meaningful": mc.get("rms_dev_meaningful"),
                               "max_abs_dev_meaningful": mc.get("max_abs_dev_meaningful")})
        with (out / f"crosscheck_tf_granularity_{var}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["bin", "expectation", "expectation_stat"] + [f"{vn}_{k}" for vn in variants for k in ("prediction", "ratio", "ratio_stat")])
            for j in range(n):
                writer.writerow([labels[j], repr(float(E[:, j].sum())), repr(float(np.sqrt(VE[:, j].sum())))]
                                + [repr(float(out_rows[vn][k][j])) for vn in variants for k in ("prediction", "ratio", "ratio_stat")])

    # Search-bin groupings (HTmiss intervals, HT | HTmiss, Njet, Nb) from SearchBinParity, per-bin TF odd -> even.
    for var, g in search_bin_groupings(rows).items():
        onehot = (g["grp"][:, None] == np.arange(len(g["labels"]))[None, :]).astype(float)
        S, VS, E, VE = onehot * n1[:, EVEN, None], onehot * w1[:, EVEN, None], onehot * n0[:, EVEN, None], onehot * w0[:, EVEN, None]
        res_g, _ = closure_oe(a, va, b, vb, per_bin, S, VS, E, VE)
        flags, sparse_share, ftxt = projection_flags(res_g, S, tf_used, sb_flags["sparse"])
        name = f"{var}_search_bin_groups"
        members = [" ".join(str(rows[i]["bin"]) for i in np.flatnonzero(g["grp"] == j)) for j in range(len(g["labels"]))]
        write_table(out / f"closure_{name}.csv", g["labels"], res_g,
                    {"search_bins": members, "pred_share_from_sparse_tf_bins": [f"{x:.4g}" for x in sparse_share], "flags": ftxt})
        plot_both(res_g, flags, out / f"closure_{name}", lumi, lumi_text, edges=np.arange(len(g["labels"]) + 1) - 0.5, xlabel=g["xlabel"],
             ylabel="Events / bin", tick_labels=g["labels"], separators=g.get("separators", ()))
        m = metrics(res_g, name)
        m["tf_prescription"] = "per search bin, odd -> even"
        all_metrics.append(m)
        report.append(f"{name}: " + "; ".join(f"{g['labels'][j]}: E {res_g['expectation'][j]:.5g}+-{res_g['expectation_stat'][j]:.3g}, "
                                              f"P {res_g['prediction'][j]:.5g}+-{res_g['prediction_stat'][j]:.3g}, P/E {res_g['ratio'][j]:.3f}+-{res_g['ratio_stat'][j]:.3f}"
                                              + (f" [{ftxt[j]}]" if ftxt[j] else "") for j in range(len(g["labels"]))))

    with (out / "crosscheck_tf_granularity_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    for c in comparison:
        report.append("Granularity cross-check " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in c.items()))
    with (out / "closure_metrics.csv").open("w", newline="") as handle:
        fields = sorted({k for m in all_metrics for k in m}, key=lambda k: (k != "test", k))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for m in all_metrics:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in m.items()})
    for m in all_metrics:
        report.append("Metrics " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in m.items()))
    prescription = {
        "input": str(RUN), "samples": groups, "luminosity_fb": lumi,
        "tf": "TF_i^odd = N0L_i^odd / N1l_i^odd per search bin (EventParity = event % 2, odd = 1)",
        "prediction": "Pred_v^even = sum_i TF_i^odd * N1l_{i,v}^even over search bins with a defined TF",
        "expectation": "Exp_v^even = sum_i N0L_{i,v}^even over the same search bins",
        "kinematic_inputs": {k: v for k, v in HISTS.items()},
        "uncertainties": "stored sumw2; first-order propagation with the full Jacobian; 0L/1l and odd/even inputs are disjoint "
                         "(independent), so Pred and Exp are uncorrelated; bin-to-bin covariance from shared TF_i used in chi2",
        "undefined": "search bins with N1l_odd <= 0 have no TF and are excluded from Pred and Exp (excluded content reported)",
        "sparse": f"ratio stat >= {MEANINGFUL}, TF relative stat >= {SPARSE_TF}, or (projections) > 50% of the prediction from sparse-TF bins; "
                  "flagged with open markers, not clipped; out-of-range ratios shown as arrows at the frame edge",
        "ll_definition": "process-level proxy: all W+jets, ttbar and single-top events passing each selection; no generator-level "
                         "lost-lepton tagging, no lepton or b-tag scale factors",
    }
    (out / "closure_prescription.json").write_text(json.dumps(prescription, indent=1))
    (out / "validation_summary.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
