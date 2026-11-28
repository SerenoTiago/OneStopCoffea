#!/usr/bin/env python3
"""Per-search-bin TF bookkeeping sanity check (tautological by construction).

Not a closure test.  With TF_i = N0L_i / N1l_i and Npred_i = TF_i * N1l_i, the
prediction equals the 0L lost-lepton MC (W+jets + ttbar + single top) in every
bin with N1l_i > 0.  The check verifies that the search-bin mapping, the 0L/1l
sample lists, the normalization and the TF/prediction code reproduce this to
floating-point precision.

Uncertainties use the same first-order propagation with the full Jacobian as
plot_lost_lepton_mc_closure.py.  Because TF_i is built from the same N0L_i and
N1l_i, dNpred_i/dN1l_i = 0 and dNpred_i/dN0L_i = 1: sigma(Npred_i) =
sigma(N0L_i) and the ratio uncertainty is exactly zero.  Treating TF and N1l
as independent would instead show a spurious nonzero spread.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from plot_1l_cr_data_mc import ALL_MC_OUT, MC_RUN, load_mc
from plot_1l_cr_mc_composition import MAIN
from plot_lost_lepton_mc_closure import closure, ll, plot_closure
from plot_lost_lepton_search_bins_tf import MC_0L_RUN, N_BINS, PIPELINE_0L, PIPELINE_1L, SB, search_bin_table

OUT = Path("analysis_products/plots/lost_lepton/per_bin_tf_sanity_check/0L_corrected_2026-10-25_020713__1LCR_2026-10-24_234909")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mc-1l-dirs", type=Path, nargs="+", default=sorted(MC_RUN.glob("background_results*")))
    parser.add_argument("--mc-0l-dirs", type=Path, nargs="+", default=sorted(MC_0L_RUN.glob("background_results*")))
    parser.add_argument("--luminosity", type=Path, default=ALL_MC_OUT / "luminosity" / "luminosity.json")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    return parser.parse_args()


def main():
    args = parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    lumi = json.loads(args.luminosity.read_text())["L_effective_fb"]
    report = [f"Per-search-bin TF sanity check (tautological by construction; NOT a closure test). MC normalized to {lumi:.6f} fb^-1."]
    det0, det1 = {}, {}
    g0, f0, _ = load_mc(args.mc_0l_dirs, lumi, 46, report, pipeline_name=PIPELINE_0L, names=[SB], label="0L MC", details=det0)
    g1, f1, _ = load_mc(args.mc_1l_dirs, lumi, 46, report, pipeline_name=PIPELINE_1L, names=[SB], label="1l CR MC", details=det1)
    for key in MAIN:
        if det0["members"][key] != det1["members"][key]:
            raise ValueError(f"{key}: different sample lists in 0L and 1l")
    if f0 != f1:
        raise ValueError("0L and 1l MC normalized differently")
    report.append("Same samples on both sides: " + ", ".join(f"{k} {len(det0['members'][k])}" for k in MAIN)
                  + f"; same normalization (mergeAndScale, stored mc_normalization, luminosity factor {f0:.6f}); QCD, diboson, Znunu excluded")

    rows, _ = search_bin_table()
    if [r["bin"] for r in rows] != list(range(1, N_BINS + 1)):
        raise ValueError("search-bin table is not 1..174")
    y0, w0, e0 = ll(g0, SB)
    y1, w1, e1 = ll(g1, SB)
    if not (len(e0) == N_BINS + 1 and np.allclose(e0, np.arange(0.5, N_BINS + 1.0)) and np.array_equal(e0, e1)):
        raise ValueError("SearchBinYield edges are not 0.5..174.5 in unit steps")
    if len(y0) != N_BINS + 2:
        raise ValueError("expected 174 bins plus underflow and overflow")
    report.append(f"SearchBinYield: edges 0.5..174.5, search bin i <-> histogram index i (flow excluded); flow content (excluded): "
                  f"0L under {y0[0]:.4g} over {y0[-1]:.4g}, 1l under {y1[0]:.4g} over {y1[-1]:.4g}")
    n0, v0, n1, v1 = y0[1:-1], w0[1:-1], y1[1:-1], w1[1:-1]

    # Independent direct computation of the identity.
    valid = n1 > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = np.where(valid, n0 / n1, np.nan)
        pred = tf * n1
        ratio = np.where(valid & (n0 > 0), pred / n0, np.nan)
    diff = pred - n0
    both = valid & (n0 > 0)
    max_abs = float(np.max(np.abs(diff[valid])))
    max_rel = float(np.max(np.abs(ratio[both] - 1)))
    nonfinite = [rows[i]["bin"] for i in range(N_BINS) if valid[i] and not (np.isfinite(tf[i]) and np.isfinite(pred[i]))]

    # Same identity through the closure machinery (each search bin its own TF category).
    idx = np.arange(N_BINS)
    res, _ = closure(n0, v0, n1, v1, idx, idx)
    machinery = float(np.nanmax(np.abs(res["ratio"][both] - 1)))
    if not (max_rel < 1e-12 and machinery < 1e-12 and max_abs <= 1e-12 * max(n0.max(), 1.0) and not nonfinite):
        raise ValueError(f"per-bin TF identity broken: max rel {max_rel}, machinery {machinery}, max abs {max_abs}, non-finite {nonfinite}")
    if not np.allclose(res["prediction_stat"][both], np.sqrt(v0[both]), rtol=1e-9):
        raise ValueError("exact propagation should give sigma(Npred) = sigma(N0L)")
    report += [
        f"Valid bins (N1l > 0): {valid.sum()}/174; bins with N1l <= 0 (TF undefined): {[rows[i]['bin'] for i in range(N_BINS) if not valid[i]]}",
        f"Bins with N0L <= 0: {[(rows[i]['bin'], float(n0[i])) for i in range(N_BINS) if n0[i] <= 0]} (TF = 0, Npred = 0 = N0L; ratio undefined)",
        f"Negative yields: 0L {[rows[i]['bin'] for i in range(N_BINS) if n0[i] < 0]}, 1l {[rows[i]['bin'] for i in range(N_BINS) if n1[i] < 0]}; "
        f"non-finite TF/Npred in valid bins: {nonfinite}",
        f"Max |Npred - N0L| over valid bins: {max_abs:.3e} events (largest N0L {n0.max():.6g})",
        f"Max |Npred/N0L - 1| over bins with N0L > 0: {max_rel:.3e} (direct), {machinery:.3e} (closure() machinery)",
        f"Exact first-order propagation: sigma(Npred_i) = sigma(N0L_i) in all valid bins; max ratio uncertainty "
        f"{np.nanmax(res['ratio_stat'][both]):.1e}. The naive independent-input propagation would give a median ratio "
        f"uncertainty of {np.nanmedian(res['ratio_stat_naive'][both]):.3f}, which is spurious here.",
    ]

    with (out / "per_bin_tf_sanity_check.csv").open("w", newline="") as handle:
        fields = ["search_bin", "njet", "nb", "htmiss", "ht", "N0L", "var0L", "N1L", "var1L", "TF", "Npred", "Npred_minus_N0L",
                  "pred_over_exp", "pred_over_exp_minus_1", "Npred_stat_exact"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(rows):
            writer.writerow({"search_bin": r["bin"], "njet": r["njet"], "nb": r["nb"], "htmiss": r["htmiss"], "ht": r["ht"],
                             "N0L": repr(float(n0[i])), "var0L": repr(float(v0[i])), "N1L": repr(float(n1[i])), "var1L": repr(float(v1[i])),
                             "TF": repr(float(tf[i])), "Npred": repr(float(pred[i])), "Npred_minus_N0L": repr(float(diff[i])),
                             "pred_over_exp": repr(float(ratio[i])), "pred_over_exp_minus_1": repr(float(ratio[i] - 1)),
                             "Npred_stat_exact": repr(float(res["prediction_stat"][i]))})

    lumi_text = f"2024, {lumi:.1f} fb$^{{-1}}$ (13.6 TeV)"
    plot_closure(res, out / "per_bin_tf_sanity_check", lumi, lumi_text, edges=np.arange(0.5, N_BINS + 1.0), xlabel="Search region bin number",
                 ylabel="Events / bin", search_bins=True, figsize=(20, 10),
                 pred_label=r"TF prediction (1$\ell$ CR MC $\times$ per-bin TF)",
                 title="Lost lepton (W+jets, $t\\bar{t}$, single top)\nPer-search-bin TF sanity check",
                 tf_text=r"TF$_i$ = N$^{0\ell}_i$ / N$^{1\ell}_i$")
    (out / "validation_summary.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
