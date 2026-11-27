#!/usr/bin/env python3
"""Data/MC comparison in the single-lepton (lost-lepton) control region.

Extends plot_1l_cr_mc_composition.py with the 2024 JetMET data as points and a
Data/MC ratio panel, after R. Clark's RA2b update (24/9/26, page 7).

MC: all 1LCR background results (original and patch directories), merged and
normalized with mergeAndScale at the data luminosity (luminosity_override,
i.e. every MC histogram is scaled by L_data / L_era and its variances by the
square).  The stack and the ratio denominator contain all MC: W+jets, ttbar,
single top and Other (QCD, diboson, Z->nunu).

Data: the JetMET .result files summed without any scaling (mergeAndScale would
scale incomplete data up to the DAS event count).  L_data is the effective
luminosity of the certified lumisections actually processed, from
data_lumi_1l_cr.py (luminosity.json).

With --subtract-other the points are Data - Other MC and the stack and ratio
denominator are the lost-lepton MC only (W+jets, ttbar, single top); the
numerator uncertainty adds the Other MC stat. in quadrature to the data
interval.

Uncertainties: data points carry Garwood (Poisson 68% central) intervals
(hist.intervals.poisson_interval); the ratio uses the same interval divided by
the total MC (hist.intervals.ratio_uncertainty, "poisson", as in the
postprocessing plots).  The MC statistical uncertainty sqrt(sum w^2) is the
hatched band, drawn as 1 +- sigma_MC / MC in the ratio panel.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import hist.intervals as hinter
import mplhep
import numpy as np

from compare_kinematic_backgrounds import fine_display, positive_for_log
from plot_1l_cr_mc_composition import (
    COLORS,
    GROUPS,
    LABELS,
    MAIN,
    OTHER_PARTS,
    PIPELINE,
    VARIABLES,
    group_of,
    hist_arrays,
)

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))
from analyzer.core.results import loadResults, mergeAndScale  # noqa: E402
from analyzer.postprocessing.plots.common import PlotConfiguration  # noqa: E402
from analyzer.postprocessing.plots.utils import saveFigVariants  # noqa: E402

MC_RUN = Path("analysis_products/production_runs/2026-10-24_234909_hadronic_susy_1LCR")
DATA_RUN = Path("analysis_products/production_runs/2026-10-26_121557_hadronic_susy_1LCR_data")
DATA_DATASET = "data_JetMET_2024"
STACK = ("other", *MAIN)  # bottom to top
ALL_MC_OUT = Path("analysis_products/plots/lost_lepton/1l_cr_data_mc/PRELIMINARY_INCOMPLETE_DATA_2026-10-26_121557_1LCR_data")
SUBTRACTED_OUT = Path("analysis_products/plots/lost_lepton/1l_cr_data_minus_other_vs_ll_mc/PRELIMINARY_INCOMPLETE_DATA_2026-10-26_121557_1LCR_data")
NAMES = [spec["hist"] for spec in VARIABLES.values()] + ["SearchBinYield"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mc-dirs", type=Path, nargs="+",
                        default=[MC_RUN / d for d in ("background_results", "background_results_patch1", "background_results_patch2")])
    parser.add_argument("--data-dirs", type=Path, nargs="+", default=[DATA_RUN / "data_results"])
    parser.add_argument("--output-dir", type=Path, default=None,
                        help=f"Default: {ALL_MC_OUT}, or {SUBTRACTED_OUT} with --subtract-other.")
    parser.add_argument("--luminosity", type=Path, default=None,
                        help=f"luminosity.json from data_lumi_1l_cr.py (default: {ALL_MC_OUT}/luminosity/luminosity.json).")
    parser.add_argument("--lumi-definition", choices=("effective", "union"), default="effective",
                        help="effective: certified LS weighted by the processed fraction of their events in JetMET0+JetMET1; "
                             "union: full LS lumi if processed in either stream (overcounts LS present in only one stream).")
    parser.add_argument("--subtract-other", action="store_true",
                        help="Plot Data - Other MC (QCD, diboson, Znunu) against the lost-lepton MC stack (W+jets, ttbar, single top).")
    parser.add_argument("--expected-mc-samples", type=int, default=46)
    parser.add_argument("--expected-data-samples", type=int, default=16)
    parser.add_argument("--allow-incomplete-data", action="store_true",
                        help="Plot even if data samples are incomplete (the luminosity must then follow the processed lumisections).")
    return parser.parse_args()


def result_paths(dirs):
    paths = sorted(p for d in dirs for p in glob.glob(str(d / "*.result")))
    if not paths:
        raise FileNotFoundError(f"No .result files in {dirs}")
    return paths


def completeness(results):
    rows = []
    for dataset in results.keys():
        for sample in results[dataset]:
            data = results[dataset][sample]
            rows.append((dataset, sample, data["_provenance"].chunked_events, data.metadata["n_events"]))
    return rows


def group_hists(per_dataset, names):
    grouped = {}
    for key in GROUPS:
        members = [d for d in per_dataset if group_of(d) == key]
        grouped[key] = {name: (np.sum([per_dataset[d][name][0] for d in members], axis=0),
                               np.sum([per_dataset[d][name][1] for d in members], axis=0),
                               per_dataset[members[0]][name][2]) for name in names}
    grouped["other"] = {name: (sum(grouped[k][name][0] for k in OTHER_PARTS), sum(grouped[k][name][1] for k in OTHER_PARTS), grouped["qcd"][name][2])
                        for name in names}
    return grouped


def load_mc(dirs, lumi, expected_samples, report, pipeline_name=PIPELINE, names=NAMES, label="MC", details=None):
    """Grouped MC histograms normalized to ``lumi``.

    ``details``, if given, receives the grouping at the era luminosity
    ("reference") and the samples of each group ("members").
    """
    paths = result_paths(dirs)
    raw = loadResults(paths)  # merges patches into their samples; raises on overlapping chunks
    status = completeness(raw)
    incomplete = [r for r in status if r[2] != r[3]]
    if len(status) != expected_samples or incomplete:
        raise ValueError(f"{label}: {len(status)} samples, incomplete {incomplete}")
    era_lumi = {raw[d][s].metadata["era"]["lumi"] for d in raw.keys() for s in raw[d]}
    if len(era_lumi) != 1:
        raise ValueError(f"MC samples with different era luminosities {era_lumi}")
    era_lumi = era_lumi.pop()
    for dataset in raw.keys():
        group_of(dataset)  # rejects signal or unknown datasets

    reference = mergeAndScale(raw)  # era luminosity
    scaled = mergeAndScale(loadResults(paths), luminosity_override=lumi)
    factor = lumi / era_lumi
    per_dataset, ref_dataset, worst = {}, {}, 0.0
    for dataset in scaled.keys():
        pipeline = scaled[dataset]["pipelines"][pipeline_name]
        ref_pipeline = reference[dataset]["pipelines"][pipeline_name]
        per_dataset[dataset] = {name: hist_arrays(pipeline, name) for name in names}
        ref_dataset[dataset] = {name: hist_arrays(ref_pipeline, name) for name in names}
        for name in names:
            values, variances, _ = per_dataset[dataset][name]
            ref_values, ref_variances, _ = ref_dataset[dataset][name]
            if not (np.allclose(values, ref_values * factor, rtol=1e-10, atol=0) and np.allclose(variances, ref_variances * factor ** 2, rtol=1e-10, atol=0)):
                raise ValueError(f"{dataset}/{name}: luminosity rescaling is not values*{factor}, variances*{factor}^2")
            if ref_values.sum() > 0:
                worst = max(worst, abs(values.sum() / ref_values.sum() / factor - 1))
    report.append(f"{label}: {len(paths)} files from {[str(d) for d in dirs]} -> {len(status)} samples, all complete (processed == n_events), no overlapping chunks")
    report.append(f"{label} normalization: mergeAndScale at era lumi {era_lumi} fb^-1, rescaled with luminosity_override={lumi:.6f} fb^-1; "
                  f"factor {factor:.6f} on values and {factor ** 2:.6f} on variances verified bin by bin for every dataset and histogram (max |dev| {worst:.1e})")

    grouped = group_hists(per_dataset, names)
    total = sum(grouped[k][names[-1]][0].sum() for k in STACK)
    if not np.isclose(total, sum(h[names[-1]][0].sum() for h in per_dataset.values()), rtol=1e-12):
        raise ValueError(f"{label} stack total differs from the sum over datasets")
    if details is not None:
        details["reference"] = group_hists(ref_dataset, names)
        details["per_dataset"] = per_dataset
        details["members"] = {key: sorted((d, smp) for d, smp, _, _ in status if group_of(d) == key) for key in GROUPS}
    return grouped, factor, era_lumi


def load_data(dirs, expected_samples, allow_incomplete, report):
    paths = result_paths(dirs)
    results = loadResults(paths)
    if list(results.keys()) != [DATA_DATASET]:
        raise ValueError(f"Unexpected data datasets {list(results.keys())}")
    status = completeness(results)
    if len(status) != expected_samples:
        raise ValueError(f"Expected {expected_samples} data samples, found {len(status)}")
    incomplete = [r for r in status if r[2] != r[3]]
    if incomplete and not allow_incomplete:
        raise ValueError(f"Incomplete data samples: {incomplete}")
    summed, meta = None, None
    for sample in results[DATA_DATASET]:
        data = results[DATA_DATASET][sample]
        m = data.metadata
        if m["sample_type"] != "Data" or m.get("mc_normalization", "unit") != "unit" or "_gen_weight_sum" in data.results:
            raise ValueError(f"{sample}: not plain data ({m['sample_type']}, {m.get('mc_normalization')})")
        pipeline = data["pipelines"][PIPELINE]
        if "golden_lumi" not in pipeline["selection"].cuts:
            raise ValueError(f"{sample}: no golden_lumi selection")
        hists = {name: hist_arrays(pipeline, name) for name in NAMES}
        for name, (values, variances, _) in hists.items():
            if not (np.allclose(values, np.round(values)) and np.allclose(variances, values)):
                raise ValueError(f"{sample}/{name}: data histogram is weighted")
        if summed is None:
            summed, meta = hists, m
        else:
            summed = {n: (summed[n][0] + hists[n][0], summed[n][1] + hists[n][1], summed[n][2]) for n in NAMES}
    processed = sum(r[2] for r in status)
    expected = sum(r[3] for r in status)
    report.append(f"Data: {len(paths)} files from {[str(d) for d in dirs]} -> {len(status)} samples, Data type, unweighted, golden_lumi applied, "
                  f"summed without scaling; processed {processed}/{expected} events ({processed / expected:.4%})")
    for r in incomplete:
        report.append(f"    INCOMPLETE {r[1]}: {r[2]}/{r[3]} ({r[2] / r[3]:.4%})")
    return summed, meta, incomplete


def garwood(counts):
    low, high = hinter.poisson_interval(counts)
    low = np.where(counts > 0, low, 0.0)
    return counts - low, high - counts


def draw(variable, shown_mc, stack, numerator, num_lo, num_hi, ratio_shown, all_meta, output, lumi_text,
         point_label="Data", ratio_label="Data/MC", spec=None, figsize=(12, 11), note=r"1$\ell$ CR, $m_{T} < 100$ GeV",
         legend_kwargs=None, decorate=None):
    """Stack ``stack`` (bottom to top) with the numerator as points; ratio numerator / stack.

    Points with a non-positive numerator are not drawn on the log scale;
    ``ratio_shown`` selects the bins with a meaningful ratio.  ``spec``
    overrides the VARIABLES entry (labels, integer ticks); ``decorate(ax, rax)``
    is called before saving.
    """
    spec = spec or VARIABLES[variable]
    edges = shown_mc["wjets"][0]
    centers = 0.5 * (edges[1:] + edges[:-1])
    widths = np.diff(edges)
    plt.style.use(mplhep.style.CMS)
    fig, (ax, rax) = plt.subplots(2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": (3, 1), "hspace": 0.06})

    cumulative = np.zeros(len(edges) - 1)
    mc_var = np.zeros_like(cumulative)
    handles = []
    for key in stack:
        _, values, errors, _, _ = shown_mc[key]
        top = cumulative + values
        handles.append(ax.stairs(top, edges, baseline=cumulative, fill=True, color=COLORS[key], edgecolor="black", linewidth=0.9, label=LABELS[key]))
        cumulative = top
        mc_var += errors ** 2
    mc, mc_unc = cumulative, np.sqrt(mc_var)
    positive = mc > 0
    band = ax.bar(centers[positive], 2 * mc_unc[positive], bottom=np.maximum(mc[positive] - mc_unc[positive], 1e-12), width=widths[positive],
                  fill=False, edgecolor="gray", hatch="////", linewidth=0.0, label="MC stat. unc.")
    ax.stairs(positive_for_log(mc), edges, color="black", linewidth=1.2)

    show = numerator > 0
    points = ax.errorbar(centers[show], numerator[show], yerr=(np.minimum(num_lo[show], numerator[show] * (1 - 1e-9)), num_hi[show]),
                         fmt="o", color="black", markersize=6, elinewidth=1.4, label=point_label)

    bottom = shown_mc[stack[0]][1]
    ymin = 0.3 * min(np.min(np.concatenate((mc[positive], numerator[show]))), bottom.max() / 10)
    ax.set_yscale("log")
    ax.set_ylim(max(ymin, 1e-2), max(mc.max(), numerator.max()) * 400)
    ax.set_ylabel(spec["ylabel"])
    ax.legend(handles=[points] + handles[::-1] + [band], **(legend_kwargs or {"loc": "upper right", "ncol": 2, "frameon": False, "fontsize": 16}))
    if note:
        ax.text(0.04, 0.95, note, transform=ax.transAxes, ha="left", va="top", fontsize=14)

    # Ratio panel: numerator / stack with the numerator uncertainty / stack; stack MC stat. band around 1.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(positive, numerator / mc, np.nan)
        rel = np.where(positive, mc_unc / mc, np.nan)
    rlo, rhi = (np.where(positive, x / np.where(positive, mc, 1.0), np.nan) for x in (num_lo, num_hi))
    valid = positive & ratio_shown
    rax.bar(centers[positive], 2 * rel[positive], bottom=1 - rel[positive], width=widths[positive], fill=False, edgecolor="gray", hatch="////", linewidth=0.0)
    rax.axhline(1.0, color="black", linewidth=1.0)
    rax.errorbar(centers[valid], ratio[valid], yerr=(rlo[valid], rhi[valid]), fmt="o", color="black", markersize=5, elinewidth=1.2)
    precise = valid & (rhi < 0.25)
    low, high = 0.5, 1.5
    if np.any(precise):
        low = min(low, np.floor((ratio[precise] - rlo[precise]).min() * 10) / 10)
        high = max(high, np.ceil((ratio[precise] + rhi[precise]).max() * 10) / 10)
    low, high = max(low, 0.0), min(high, 2.5)
    rax.set_ylim(low, high)
    # Ratios outside the panel are marked by triangles at its edge.
    span = high - low
    for beyond, edge, marker in ((ratio > high, high - 0.06 * span, "^"), (ratio < low, low + 0.06 * span, "v")):
        mark = valid & beyond
        rax.plot(centers[mark], np.full(mark.sum(), edge), marker=marker, color="black", linestyle="none", markersize=9)
    rax.set_ylabel(ratio_label, fontsize=18 if len(ratio_label) > 8 else None)
    rax.set_xlabel(spec["xlabel"])
    rax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel("")
    if spec.get("integer"):
        rax.set_xticks(np.arange(edges[0] + 0.5, edges[-1], 1.0))
        rax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())

    if decorate is not None:
        decorate(ax, rax)
    pc = PlotConfiguration(cms_text="Preliminary", cms_text_pos=0, image_type=[".png", ".pdf"], lumi_text=lumi_text)
    saveFigVariants(fig, ax, output, all_meta, plot_configuration=pc,
                    metadata={"variable": variable, "stack": list(stack), "points": point_label, "lumi_text": lumi_text}, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return mc, mc_unc, ratio, rlo, rhi, valid


def main() -> int:
    args = parse_args()
    subtract = args.subtract_other
    out = args.output_dir or (SUBTRACTED_OUT if subtract else ALL_MC_OUT)
    out.mkdir(parents=True, exist_ok=True)
    lumi_path = args.luminosity or ALL_MC_OUT / "luminosity" / "luminosity.json"
    lumi_info = json.loads(lumi_path.read_text())
    lumi = lumi_info[{"effective": "L_effective_fb", "union": "L_union_fb"}[args.lumi_definition]]
    report = [f"Luminosity: L_data = {lumi:.6f} fb^-1 ({args.lumi_definition}; effective {lumi_info['L_effective_fb']:.6f}, "
              f"union {lumi_info['L_union_fb']:.6f}, both streams {lumi_info['L_both_streams_full_fb']:.6f}; from {lumi_path})"]

    data_hists, data_meta, incomplete = load_data(args.data_dirs, args.expected_data_samples, args.allow_incomplete_data, report)
    grouped, factor, era_lumi = load_mc(args.mc_dirs, lumi, args.expected_mc_samples, report)
    for name in NAMES:
        if not np.array_equal(data_hists[name][2], grouped["wjets"][name][2]):
            raise ValueError(f"{name}: data and MC binning differ")
    report.append("Binning: data and MC edges identical for " + ", ".join(NAMES))
    data_group = {name: data_hists[name] for name in NAMES}

    stack = MAIN if subtract else STACK
    tag = "1l_cr_data_minus_other_vs_ll_mc" if subtract else "1l_cr_data_mc"
    point_label = r"Data $-$ other MC" if subtract else "Data"
    ratio_label = r"(Data$-$oth.)/LL MC" if subtract else "Data/MC"
    lumi_text = f"2024, {lumi:.1f} fb$^{{-1}}$ (13.6 TeV)"
    mc_meta = {"sample_type": "MC", "era": {"name": "2024", "lumi": round(lumi, 2), "energy": 13.6}}
    all_meta = [mc_meta, {**data_meta}]
    keys = ("wjets", "ttbar", "single_top", "other", *OTHER_PARTS)
    integrated = []
    for variable, spec in VARIABLES.items():
        shown_mc = {key: fine_display(grouped[key], spec["hist"], spec["display"]) for key in (*STACK, *OTHER_PARTS)}
        shown_data = fine_display(data_group, spec["hist"], spec["display"])
        for key, item in list(shown_mc.items()) + [("data", shown_data)]:
            if not (np.all(np.isfinite(item[1])) and np.all(np.isfinite(item[2]))):
                raise ValueError(f"{variable}/{key}: non-finite yields")
        data = shown_data[1]
        d_lo, d_hi = garwood(data)
        other, other_unc = shown_mc["other"][1], shown_mc["other"][2]
        ll = np.sum([shown_mc[k][1] for k in MAIN], axis=0)
        total = np.sum([shown_mc[k][1] for k in (*MAIN, *OTHER_PARTS)], axis=0)
        if not np.allclose(other, np.sum([shown_mc[k][1] for k in OTHER_PARTS], axis=0), rtol=1e-12):
            raise ValueError(f"{variable}: Other != QCD + diboson + Znunu")
        if not np.allclose(total, ll + other, rtol=1e-12):
            raise ValueError(f"{variable}: total MC != LL MC + Other")
        if subtract:
            # Data - Other MC; sigma^2 = sigma_data^2 (Garwood, per side) + sigma_Other,MC^2.
            numerator = data - other
            num_lo, num_hi = np.hypot(d_lo, other_unc), np.hypot(d_hi, other_unc)
            if not np.allclose(numerator + other, data, rtol=1e-12, atol=1e-9):
                raise ValueError(f"{variable}: raw data != (data - other) + other")
        else:
            numerator, num_lo, num_hi = data, d_lo, d_hi
        mc, mc_unc, ratio, rlo, rhi, valid = draw(variable, shown_mc, stack, numerator, num_lo, num_hi, data > 0, all_meta,
                                                  out / f"{variable}_{tag}", lumi_text, point_label, ratio_label)
        if not np.allclose(mc, ll if subtract else total, rtol=1e-12):
            raise ValueError(f"{variable}: stack total != sum of its components")
        if np.any(~np.isfinite(ratio[valid])) or (not subtract and np.any(ratio[valid] <= 0)):
            raise ValueError(f"{variable}: invalid ratio")
        negative = valid & (numerator <= 0)
        edges = shown_mc["wjets"][0]
        if np.any(negative):
            report.append(f"{variable}: {negative.sum()} bin(s) with Data - Other <= 0 (not drawn on the log scale; ratio drawn or marked "
                          "below the panel): " + ", ".join(f"[{edges[i]:g},{edges[i + 1]:g}) data {data[i]:.0f} other {other[i]:.3g}"
                                                         for i in np.flatnonzero(negative)))
        # Ratio uncertainty with the denominator MC stat. added in quadrature (the plot shows the latter as the band).
        with np.errstate(divide="ignore", invalid="ignore"):
            rel_mc = mc_unc / mc
        tlo, thi = np.hypot(rlo, ratio * rel_mc), np.hypot(rhi, ratio * rel_mc)

        with (out / f"{variable}_{tag}_yields.csv").open("w", newline="") as handle:
            fields = ["bin_low", "bin_high", "data", "data_err_low", "data_err_high"] + [f"{k}{s}" for k in keys for s in ("", "_stat")]
            fields += ["ll_mc", "total_mc", "stack_mc", "stack_mc_stat", "stack_mc_rel_stat", "numerator", "numerator_err_low", "numerator_err_high",
                       "ratio", "ratio_err_low", "ratio_err_high", "ratio_err_low_incl_mc_stat", "ratio_err_high_incl_mc_stat"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for i in range(len(edges) - 1):
                row = {"bin_low": f"{edges[i]:g}", "bin_high": f"{edges[i + 1]:g}", "data": f"{data[i]:.0f}",
                       "data_err_low": f"{d_lo[i]:.6g}", "data_err_high": f"{d_hi[i]:.6g}"}
                for k in keys:
                    row[k] = f"{shown_mc[k][1][i]:.6g}"
                    row[f"{k}_stat"] = f"{shown_mc[k][2][i]:.6g}"
                fmt = lambda x: f"{x:.6g}" if valid[i] else "nan"  # noqa: E731
                row.update({"ll_mc": f"{ll[i]:.6g}", "total_mc": f"{total[i]:.6g}", "stack_mc": f"{mc[i]:.6g}", "stack_mc_stat": f"{mc_unc[i]:.6g}",
                            "stack_mc_rel_stat": f"{rel_mc[i]:.6g}" if mc[i] > 0 else "nan",
                            "numerator": f"{numerator[i]:.6g}", "numerator_err_low": f"{num_lo[i]:.6g}", "numerator_err_high": f"{num_hi[i]:.6g}",
                            "ratio": fmt(ratio[i]), "ratio_err_low": fmt(rlo[i]), "ratio_err_high": fmt(rhi[i]),
                            "ratio_err_low_incl_mc_stat": fmt(tlo[i]), "ratio_err_high_incl_mc_stat": fmt(thi[i])})
                writer.writerow(row)

        n_num, n_mc = numerator.sum(), mc.sum()
        num_unc = float(np.sqrt(data.sum() + (other_unc ** 2).sum())) if subtract else float(np.sqrt(data.sum()))
        entry = {"variable": variable, "data": data.sum(), "other_mc": other.sum(), "numerator": n_num, "numerator_stat": num_unc,
                 "ll_mc": ll.sum(), "total_mc": total.sum(), "stack_mc": n_mc, "stack_mc_stat": float(np.sqrt((mc_unc ** 2).sum())),
                 "ratio": n_num / n_mc, "ratio_stat": n_num / n_mc * float(np.hypot(num_unc / n_num, np.sqrt((mc_unc ** 2).sum()) / n_mc))}
        entry.update({k: shown_mc[k][1].sum() for k in keys})
        integrated.append(entry)
        # Shape: per-bin ratio relative to the overall normalization, bins with >= 20 data events.
        enough = valid & (data >= 20)
        shape = ratio / (n_num / n_mc)
        with np.errstate(divide="ignore", invalid="ignore"):
            pull = (numerator - mc * n_num / n_mc) / np.sqrt(((num_lo + num_hi) / 2) ** 2 + (mc_unc * n_num / n_mc) ** 2)
        worst = np.argsort(-np.abs(np.where(enough, pull, 0)))[:3]
        report.append(
            f"{variable}: data {data.sum():.0f}, other MC {other.sum():.6g}, numerator {n_num:.6g}, stack MC {n_mc:.6g} +- {entry['stack_mc_stat']:.3g}, "
            f"ratio {n_num / n_mc:.4f} +- {entry['ratio_stat']:.4f}; per-bin ratio range (>=20 data events) "
            f"{np.nanmin(np.where(enough, ratio, np.nan)):.3f}-{np.nanmax(np.where(enough, ratio, np.nan)):.3f}; "
            "largest normalized-shape pulls: " + ", ".join(f"[{edges[i]:g},{edges[i + 1]:g}) shape {shape[i]:.3f} pull {pull[i]:+.1f}" for i in worst if enough[i])
        )

    with (out / "integrated_yields.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(integrated[0]))
        writer.writeheader()
        for entry in integrated:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in entry.items()})
    (out / "luminosity_used.json").write_text(json.dumps({"L_data_fb": lumi, "definition": args.lumi_definition, "L_mc_era_fb": era_lumi,
                                                          "mc_scale_factor": factor, "mc_variance_factor": factor ** 2,
                                                          "source_file": str(lumi_path), "source": lumi_info}, indent=1))
    if incomplete:
        report.insert(0, f"STATUS: PRELIMINARY - {len(incomplete)} of {args.expected_data_samples} data samples incomplete (missing files); "
                         "data are unscaled and the luminosity covers only the processed lumisections.")
    if subtract:
        report.append("Points: Data - Other MC (QCD + diboson + Znunu); stack and denominator: LL MC = W+jets + ttbar + single top. "
                      "Uncertainties: numerator sigma^2 = Garwood 68% data interval (per side)^2 + Other MC sumw2; ratio bars = numerator "
                      "uncertainty / LL MC; LL MC stat. (sqrt sum w^2 of W+jets, ttbar, single top) is the hatched band, 1 +- sigma/LL in the "
                      "ratio panel; the CSV also gives the ratio uncertainty with the LL MC stat. added in quadrature.")
    else:
        report.append("Uncertainties: data Garwood 68% (hist.intervals.poisson_interval); ratio = data/total MC with Garwood interval / MC; "
                      "MC band sqrt(sum w^2) of all components, 1 +- sigma/MC in the ratio panel.")
    report.append("Bins with zero data are not drawn; zero-MC bins have no ratio. Identities checked per bin: Other = QCD + diboson + Znunu, "
                  "total MC = LL MC + Other, stack = sum of its components" + (", raw data = (Data - Other) + Other." if subtract else "."))
    (out / "validation_summary.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
