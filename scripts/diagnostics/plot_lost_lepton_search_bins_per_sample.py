#!/usr/bin/env python3
"""1l CR search bins, Data - Other MC vs lost-lepton MC, with the LL MC split by sample.

Same inputs, normalization, numerator and ratio as
plot_lost_lepton_search_bins_tf.py (search_bins_1l_cr_data_minus_other_vs_ll_mc):
the points, ratio and LL MC stat. band are unchanged; only the stack is split.

One plot per LL group (W+jets, ttbar, single top): that group is broken into
its samples, the other two LL groups stay merged (gray).  At most MAX_SHOWN
samples of a group are drawn individually (largest 1l CR yield first); the rest
are folded into "other <group> samples".  The CSV has every sample.

Per-sample normalization reproduces mergeAndScale exactly:
s = L * x_sec / mcNormalization(sample, processed_events), applied to values
(s) and variances (s^2) of each sample; the per-sample sums are checked bin by
bin against the mergeAndScale dataset histograms.  No production is rerun.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import plot_1l_cr_data_mc as dm
import plot_1l_cr_mc_composition as comp
from plot_1l_cr_data_mc import DATA_RUN, MC_RUN, draw, garwood, load_data, load_mc, result_paths
from plot_1l_cr_mc_composition import MAIN, OTHER_PARTS, group_of, hist_arrays
from plot_lost_lepton_search_bins_tf import N_BINS, PIPELINE_1L, SB, search_bin_decorations, search_bin_table, search_bins

from analyzer.core.results import loadResults, mcNormalization

OUT = Path("analysis_products/plots/lost_lepton/actual/1l_cr_search_bins_per_sample/PRELIMINARY_INCOMPLETE_DATA_2026-10-26_121557_1LCR_data")
LUMI_JSON = Path("analysis_products/plots/lost_lepton/old/1l_cr_data_mc/PRELIMINARY_INCOMPLETE_DATA_2026-10-26_121557_1LCR_data/luminosity/luminosity.json")
REFERENCE_CSV = Path("analysis_products/plots/lost_lepton/actual/1l_cr_search_bins/PRELIMINARY_INCOMPLETE_DATA_2026-10-26_121557_1LCR_data/"
                     "search_bins_1l_cr_data_minus_other_vs_ll_mc.csv")
MAX_SHOWN = 7
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
FOLD_COLOR = "#ffffff"
MERGED_COLORS = ("#d9d9d9", "#9e9e9e")
GROUP_TITLE = {"wjets": "W+jets", "ttbar": r"$t\bar{t}$", "single_top": "single top"}


def sample_label(group, name):
    if group == "wjets":
        ht = name.split("_HT")[1].split("_")[0].replace("to", "–")
        ht = ht + "+" if "–" not in ht else ht
        mlnu = r"$m_{\ell\nu} < 120$" if "MLNu0to120" in name else r"$m_{\ell\nu} > 120$"
        return rf"W+jets $H_T$ {ht}, {mlnu}"
    if group == "ttbar":
        return {"TTto2L2Nu": r"$t\bar{t}$ dileptonic", "TTtoLNu2Q": r"$t\bar{t}$ semileptonic", "TTto4Q": r"$t\bar{t}$ hadronic"}[name]
    top = r"$\bar{t}$" if name.startswith("Tbar") else "$t$"
    if "tchannel" in name:
        return f"{top} t-ch., " + ("$W\\to\\ell\\nu$" if "LNu" in name else "$W\\to qq$")
    if "schannel" in name:
        return f"{top} s-ch., $W\\to\\ell\\nu$"
    decay = {"2L2Nu": "dilep.", "4Q": "had.", "LNu2Q": "semilep."}[name.split("to", 1)[1]]
    return f"{top}W, {decay}"


def per_sample_search_bins(dirs, lumi, merged_ll):
    """{(group, sample): (values, variances)} over the 174 bins for every LL sample, scaled as mergeAndScale does."""
    raw = loadResults(result_paths(dirs))
    out = {}
    for dataset in raw.keys():
        group = group_of(dataset)
        if group not in MAIN:
            continue
        for sample in raw[dataset]:
            data = raw[dataset][sample]
            meta = data.metadata
            if meta["sample_type"] != "MC":
                raise ValueError(f"{dataset}/{sample}: not MC")
            scale = lumi * meta["x_sec"] / mcNormalization(data, data["_provenance"].chunked_events)
            values, variances, edges = hist_arrays(data["pipelines"][PIPELINE_1L], SB)
            if len(edges) != N_BINS + 1:
                raise ValueError(f"{dataset}/{sample}: unexpected SearchBinYield binning")
            out[(group, sample)] = (values[1:-1] * scale, variances[1:-1] * scale ** 2)
    for group in MAIN:
        vals = sum(v for (g, _), (v, _) in out.items() if g == group)
        var = sum(w for (g, _), (_, w) in out.items() if g == group)
        ref_v, ref_w = merged_ll[group]
        if not (np.allclose(vals, ref_v, rtol=1e-10, atol=1e-12) and np.allclose(var, ref_w, rtol=1e-10, atol=1e-12)):
            raise ValueError(f"{group}: per-sample sum differs from mergeAndScale")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    rows, _ = search_bin_table()
    lumi_info = json.loads(LUMI_JSON.read_text())
    lumi = lumi_info["L_effective_fb"]
    report = [f"Luminosity: {lumi:.6f} fb^-1 effective (from {LUMI_JSON})"]
    mc_dirs = sorted(MC_RUN.glob("background_results*"))
    data_hists, data_meta, incomplete = load_data(sorted(DATA_RUN.glob("data_results*")), 16, True, report)
    det = {}
    g1, factor, era = load_mc(mc_dirs, lumi, 46, report, pipeline_name=PIPELINE_1L, names=[SB], label="1l CR MC", details=det)
    mc1 = search_bins(g1, "1l CR MC", report)
    data, _ = search_bins({"data": {SB: data_hists[SB]}}, "data", report)["data"]
    if incomplete:
        report.insert(0, f"STATUS: PRELIMINARY - {len(incomplete)} of 16 data samples incomplete; data unscaled, luminosity of the processed lumisections.")
    samples = per_sample_search_bins(mc_dirs, lumi, mc1)
    report.append("Per-sample scaling L*x_sec/mcNormalization reproduces mergeAndScale bin by bin (values and variances) for "
                  + ", ".join(f"{g} ({sum(1 for k in samples if k[0] == g)} samples)" for g in MAIN))

    other, other_var = mc1["other"]
    d_lo, d_hi = garwood(data)
    numerator = data - other
    num_lo, num_hi = np.hypot(d_lo, np.sqrt(other_var)), np.hypot(d_hi, np.sqrt(other_var))
    ll = sum(mc1[k][0] for k in MAIN)
    edges = np.arange(0.5, N_BINS + 1.0)
    lumi_text = f"2024, {lumi:.1f} fb$^{{-1}}$ (13.6 TeV)"
    meta = [{"sample_type": "MC", "era": {"name": "2024", "lumi": round(lumi, 2), "energy": 13.6}}, data_meta]

    # Reference: points, LL total and ratio of the existing combined plot.
    with REFERENCE_CSV.open() as handle:
        ref = list(csv.DictReader(handle))
    for i, r in enumerate(ref):
        if not (np.isclose(float(r["data_minus_other"]), numerator[i], rtol=1e-5, atol=1e-4) and np.isclose(float(r["ll_mc"]), ll[i], rtol=1e-5, atol=1e-4)):
            raise ValueError(f"bin {r['bin']}: differs from {REFERENCE_CSV}")
    report.append(f"Data - Other and LL MC per bin agree with {REFERENCE_CSV} (6 significant digits)")

    for group in MAIN:
        members = sorted((s for g, s in samples if g == group), key=lambda s: -samples[(group, s)][0].sum())
        total = mc1[group][0].sum()
        shown, folded = members[:MAX_SHOWN], members[MAX_SHOWN:]
        # Bottom to top: the group's samples (largest first, so the log scale gives them the room),
        # the folded remainder, then the other two LL groups merged.  Colours follow the yield rank.
        stack, entries = [], {}
        for color, s in zip(OKABE_ITO, shown):
            entries[s] = (samples[(group, s)], color, sample_label(group, s))
            stack.append(s)
        if folded:
            v = sum(samples[(group, s)][0] for s in folded)
            w = sum(samples[(group, s)][1] for s in folded)
            entries["folded"] = ((v, w), FOLD_COLOR, f"other {GROUP_TITLE[group]} samples ({len(folded)})")
            stack.append("folded")
        merged = sorted((k for k in MAIN if k != group), key=lambda k: -mc1[k][0].sum())
        for key, color in zip(merged, MERGED_COLORS):
            entries[f"merged_{key}"] = (mc1[key], color, f"{comp.LABELS[key]} (all samples)")
            stack.append(f"merged_{key}")

        shown_mc = {k: (edges, e[0][0], np.sqrt(e[0][1]), 0.0, 0.0) for k, e in entries.items()}
        shown_mc["wjets"] = shown_mc[stack[0]]  # draw() reads the edges from this key
        dm.COLORS.update({k: e[1] for k, e in entries.items()})
        dm.LABELS.update({k: e[2] for k, e in entries.items()})
        spec = {"xlabel": "Search region bin number", "ylabel": "Events / bin"}
        legend = {"loc": "upper left", "bbox_to_anchor": (1.01, 1.0), "frameon": False, "fontsize": 14, "ncol": 1,
                  "title": r"1$\ell$ CR, $m_{T} < 100$ GeV", "title_fontsize": 14}
        name = f"search_bins_1l_cr_data_minus_other_vs_ll_mc_{group}_samples"
        mc, *_ = draw(SB, shown_mc, stack, numerator, num_lo, num_hi, data > 0, meta, out / name, lumi_text,
                      r"Data $-$ other MC", r"(Data$-$oth.)/LL MC", spec=spec, figsize=(20, 10), note=None,
                      legend_kwargs=legend, decorate=search_bin_decorations)
        if not np.allclose(mc, ll, rtol=1e-12):
            raise ValueError(f"{group}: stack != LL MC")
        report.append(f"{group}: {len(members)} samples, {total:.6g} events; drawn individually: "
                      + ", ".join(f"{s} {samples[(group, s)][0].sum():.4g} ({samples[(group, s)][0].sum() / total:.2%})" for s in shown)
                      + ("; folded: " + ", ".join(f"{s} {samples[(group, s)][0].sum():.4g}" for s in folded) if folded else ""))

    keys = sorted(samples, key=lambda k: (MAIN.index(k[0]), -samples[k][0].sum()))
    with (out / "search_bins_ll_mc_per_sample.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bin", "njet", "nb", "htmiss", "ht", "data_minus_other", "ll_mc"]
                        + [c for g, s in keys for c in (f"{g}:{s}", f"{g}:{s}_stat")])
        for i, row in enumerate(rows):
            writer.writerow([row[k] for k in ("bin", "njet", "nb", "htmiss", "ht")] + [f"{numerator[i]:.6g}", f"{ll[i]:.6g}"]
                            + [x for k in keys for x in (f"{samples[k][0][i]:.6g}", f"{np.sqrt(samples[k][1][i]):.6g}")])
    with (out / "integrated_ll_mc_per_sample.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "sample", "yield", "stat", "fraction_of_group", "fraction_of_ll"])
        for g, s in keys:
            v, w = samples[(g, s)]
            writer.writerow([g, s, f"{v.sum():.6g}", f"{np.sqrt(w.sum()):.6g}", f"{v.sum() / mc1[g][0].sum():.6g}", f"{v.sum() / ll.sum():.6g}"])

    (out / "luminosity_used.json").write_text(json.dumps({"L_data_fb": lumi, "L_mc_era_fb": era, "mc_scale_factor": factor,
                                                          "source": str(LUMI_JSON)}, indent=1))
    report.append("Points, ratio and band as in search_bins_1l_cr_data_minus_other_vs_ll_mc (statistical only); "
                  "only the LL MC stack is split by sample.")
    (out / "validation_summary.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
