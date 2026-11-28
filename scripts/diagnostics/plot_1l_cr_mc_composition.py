#!/usr/bin/env python3
"""Plot the MC composition of the single-lepton (lost-lepton) control region.

Reproduces the MC part of the 1l CR validation plots in R. Clark's RA2b update
(24/9/26, page 7): mT, HT, HTmiss, Nb and Njet stacked as W+jets, ttbar and
single top.  QCD, diboson and Z+jets are summed into "Other", shown only in
the auxiliary *_with_other plots and quantified in the summary.

Inputs are the 1LCR .result files of one production run, from all of its
background_results*/ directories (the original output plus any osca patch
rounds), merged by loadResults (which rejects overlapping chunks) and
normalized with the analyzer's mergeAndScale (lumi * x_sec / D, with D the
generator-weight sum over the processed events of the mc_normalization
convention stored in the results).  The
stored histogram binning is used as is.  This is a developmental plotter: it
performs no event processing.  Results with incomplete samples are written to
a PRELIMINARY_INCOMPLETE_* directory and annotated on every plot.
"""

from __future__ import annotations

import argparse
import copy
import csv
import glob
import sys
from fnmatch import fnmatch
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep
import numpy as np

from compare_kinematic_backgrounds import central_1d, fine_display, positive_for_log

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))
from analyzer.core.results import loadResults, mcNormalization, mergeAndScale  # noqa: E402
from analyzer.postprocessing.plots.common import PlotConfiguration  # noqa: E402
from analyzer.postprocessing.plots.utils import saveFigVariants  # noqa: E402


PIPELINE = "susy_1l_cr"
SIGNAL_PATTERNS = ("2stop*", "signal*", "*T2tt*", "*T1*", "*pMSSM*")

# Groups keyed by dataset_name pattern; every dataset must match exactly one.
# expected_samples guards against silently dropping samples from the grouping.
GROUPS = {
    "wjets": {"patterns": ("wjets_*",), "expected_samples": 12},
    "ttbar": {"patterns": ("tt_hadronic_*", "tt_semileptonic_*", "tt_dileptonic_*"), "expected_samples": 3},
    "single_top": {"patterns": ("single_top_*",), "expected_samples": 12},
    "qcd": {"patterns": ("qcd_*",), "expected_samples": None},
    "diboson": {"patterns": ("diboson_*",), "expected_samples": None},
    "zjets": {"patterns": ("zjets_*",), "expected_samples": None},
}
MAIN = ("single_top", "ttbar", "wjets")  # stacking order, bottom to top
OTHER_PARTS = ("qcd", "diboson", "zjets")

# Colors approximating Riley's page-7 1l CR plots.
COLORS = {"wjets": "#a6d8f7", "ttbar": "#3bb3ad", "single_top": "#3f7f4a", "other": "#bdbdbd"}
LABELS = {
    "wjets": r"W($\ell\nu$)+jets",
    "ttbar": r"$t\bar{t}$",
    "single_top": "Single top",
    "other": r"Other (QCD, VV, Z($\nu\nu$))",
    "qcd": "QCD", "diboson": "Diboson", "zjets": r"Z($\nu\nu$)+jets",
}

# hist: stored histogram; display: shown range (contents outside it, including
# the histogram flow bins, are folded into the edge bins).
VARIABLES = {
    "mt": {"hist": "MT", "xlabel": r"$m_{T}(\ell, p_{T}^{miss})$ [GeV]", "display": (0.0, 200.0), "ylabel": "Events / 5 GeV"},
    "ht": {"hist": "JetHT", "xlabel": r"$H_{T}$ [GeV]", "display": (300.0, 3000.0), "ylabel": "Events / 50 GeV"},
    "htmiss": {"hist": "HTMiss", "xlabel": r"$H_{T}^{miss}$ [GeV]", "display": (300.0, 2000.0), "ylabel": "Events / 50 GeV"},
    "nbjet": {"hist": "BJetN", "xlabel": r"$N_{b}$", "display": (-0.5, 6.5), "ylabel": "Events / bin", "integer": True},
    "njet": {"hist": "JetN", "xlabel": r"$N_{\rm jet}$", "display": (1.5, 13.5), "ylabel": "Events / bin", "integer": True},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("analysis_products/production_runs/2026-10-24_234909_hadronic_susy_1LCR"),
        help="1LCR production run directory.",
    )
    parser.add_argument(
        "--results-glob",
        default="background_results*/*.result",
        help="Result files inside --run-dir; the default includes the osca patch rounds.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: analysis_products/plots/lost_lepton/1l_cr_mc_composition/<production run>, "
        "prefixed PRELIMINARY_INCOMPLETE_ if any sample is incomplete.",
    )
    parser.add_argument("--expected-samples", type=int, default=46, help="Number of samples expected after merging (0 disables the check).")
    return parser.parse_args()


def group_of(dataset_name: str) -> str:
    if any(fnmatch(dataset_name, pattern) for pattern in SIGNAL_PATTERNS):
        raise ValueError(f"Signal dataset {dataset_name} found in the background inputs")
    matches = [key for key, spec in GROUPS.items() if any(fnmatch(dataset_name, p) for p in spec["patterns"])]
    if len(matches) != 1:
        raise ValueError(f"Dataset {dataset_name} matches groups {matches}; expected exactly one")
    return matches[0]


def hist_arrays(pipeline, name):
    histogram = central_1d(pipeline[name])
    if histogram is None:
        # Empty variation axis: no selected events in this sample.
        axis = getattr(pipeline[name], "histogram", pipeline[name]).axes[-1]
        zeros = np.zeros(axis.extent)
        return zeros, zeros.copy(), np.asarray(axis.edges, dtype=float)
    return (
        np.asarray(histogram.values(flow=True), dtype=float),
        np.asarray(histogram.variances(flow=True), dtype=float),
        np.asarray(histogram.axes[0].edges, dtype=float),
    )


def load(paths, expected_samples: int):
    """Grouped normalized histograms, plus provenance and validation records."""
    names = [spec["hist"] for spec in VARIABLES.values()] + ["SearchBinYield"]

    # Independent double-counting check: the per-file event counts of every
    # sample must add up to its merged count and never exceed n_events.
    per_file_events = {}
    for path in paths:
        peek = loadResults([path], peek_only=True)
        for dataset in peek.keys():
            for sample in peek[dataset]:
                key = (dataset, sample)
                per_file_events[key] = per_file_events.get(key, 0) + peek[dataset][sample]["_provenance"].chunked_events

    # Unscaled pass: sample bookkeeping and the independent normalization check.
    raw = loadResults(paths)
    samples, expected_sum = [], {}
    for dataset in raw.keys():
        group = group_of(dataset)
        for sample in raw[dataset]:
            data = raw[dataset][sample]
            meta = data.metadata
            if meta["sample_type"] != "MC":
                raise ValueError(f"{dataset}/{sample} is {meta['sample_type']}, expected MC")
            processed = data["_provenance"].chunked_events
            if per_file_events[dataset, sample] != processed or processed > meta["n_events"]:
                raise ValueError(
                    f"{dataset}/{sample}: per-file events {per_file_events[dataset, sample]}, merged {processed}, "
                    f"n_events {meta['n_events']}: overlapping or excess chunks"
                )
            scale = meta["era"]["lumi"] * meta["x_sec"] / mcNormalization(data, processed)
            pipeline = data["pipelines"][PIPELINE]
            for name in names:
                values = hist_arrays(pipeline, name)[0]
                expected_sum[dataset, name] = expected_sum.get((dataset, name), 0.0) + scale * values.sum()
            samples.append({
                "dataset": dataset, "sample": sample, "group": group, "processed": processed,
                "expected": meta["n_events"], "mc_normalization": meta.get("mc_normalization"),
                "x_sec": meta["x_sec"], "scale": scale, "raw_entries": hist_arrays(pipeline, "MT")[0].sum(),
            })
    if len(samples) != len(per_file_events) or (expected_samples and len(samples) != expected_samples):
        raise ValueError(f"{len(paths)} files gave {len(samples)} merged samples "
                         f"({len(per_file_events)} distinct in the files, {expected_samples} expected)")
    for key, spec in GROUPS.items():
        found = sum(row["group"] == key for row in samples)
        if spec["expected_samples"] is not None and found != spec["expected_samples"]:
            raise ValueError(f"Group {key}: expected {spec['expected_samples']} samples, found {found}")

    scaled = mergeAndScale(loadResults(paths))
    per_dataset, meta_list = {}, []
    for dataset in scaled.keys():
        merged = scaled[dataset]
        pipeline = merged["pipelines"][PIPELINE]
        per_dataset[dataset] = {name: hist_arrays(pipeline, name) for name in names}
        meta_list.append(merged.metadata)
        for name in names:
            got = per_dataset[dataset][name][0].sum()
            want = expected_sum[dataset, name]
            if not np.isclose(got, want, rtol=1e-9, atol=1e-9):
                raise ValueError(f"{dataset}/{name}: mergeAndScale yield {got} != independent lumi*xs/sum(sign genWeight) {want}")

    grouped = {}
    for key in GROUPS:
        members = [dataset for dataset in per_dataset if group_of(dataset) == key]
        if not members:
            raise ValueError(f"No datasets for group {key}")
        grouped[key] = {
            name: (
                np.sum([per_dataset[d][name][0] for d in members], axis=0),
                np.sum([per_dataset[d][name][1] for d in members], axis=0),
                per_dataset[members[0]][name][2],
            )
            for name in names
        }
    grouped["other"] = {
        name: tuple(np.sum([grouped[k][name][i] for k in OTHER_PARTS], axis=0) for i in (0, 1)) + (grouped["qcd"][name][2],)
        for name in names
    }
    return grouped, per_dataset, samples, meta_list


def draw(variable, shown, all_meta, output, *, components):
    spec = VARIABLES[variable]
    edges = shown[components[0]][0]
    plt.style.use(mplhep.style.CMS)
    fig, ax = plt.subplots(figsize=(12, 9))
    cumulative = np.zeros(len(edges) - 1)
    total_var = np.zeros_like(cumulative)
    handles = []
    for key in components:
        _, values, errors, _, _ = shown[key]
        top = cumulative + values
        handles.append(ax.stairs(top, edges, baseline=cumulative, fill=True, color=COLORS[key],
                                 edgecolor="black", linewidth=0.9, label=LABELS[key]))
        cumulative = top
        total_var += errors ** 2
    total_unc = np.sqrt(total_var)
    positive = cumulative > 0
    widths = np.diff(edges)
    band = ax.bar(
        (edges[:-1] + widths / 2)[positive], 2 * total_unc[positive],
        bottom=np.maximum(cumulative[positive] - total_unc[positive], 1e-12), width=widths[positive],
        fill=False, edgecolor="gray", hatch="////", linewidth=0.0, label="MC stat. unc.",
    )
    ax.stairs(positive_for_log(cumulative), edges, color="black", linewidth=1.2)

    ax.set_yscale("log")
    # Keep the bottom component visible where it peaks, not only the stack total.
    bottom = shown[components[0]][1]
    ymin = 0.3 * min(cumulative[positive].min(), bottom.max() / 10)
    ax.set_ylim(max(ymin, 1e-2), cumulative.max() * 400)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel(spec["xlabel"])
    ax.set_ylabel(spec["ylabel"])
    if spec.get("integer"):
        ax.set_xticks(np.arange(edges[0] + 0.5, edges[-1], 1.0))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.legend(handles=handles[::-1] + [band], loc="upper right", frameon=False, fontsize=17)
    ax.text(0.04, 0.95, r"1$\ell$ CR, $m_{T} < 100$ GeV", transform=ax.transAxes, ha="left", va="top", fontsize=14, linespacing=1.4)

    pc = PlotConfiguration(cms_text="Preliminary", cms_text_pos=0, image_type=[".png", ".pdf"])
    saveFigVariants(fig, ax, output, all_meta, plot_configuration=pc,
                    metadata={"variable": variable, "components": list(components)}, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_csv(path, shown):
    keys = ("wjets", "ttbar", "single_top", "other", *OTHER_PARTS)
    fields = ["bin_low", "bin_high"] + [f"{k}{s}" for k in keys for s in ("", "_stat")]
    fields += ["total_main", "total_main_stat", "total_all", "total_all_stat", "other_fraction"]
    edges = shown["wjets"][0]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(len(edges) - 1):
            row = {"bin_low": f"{edges[i]:g}", "bin_high": f"{edges[i + 1]:g}"}
            for k in keys:
                row[k] = f"{shown[k][1][i]:.6g}"
                row[f"{k}_stat"] = f"{shown[k][2][i]:.6g}"
            main = sum(shown[k][1][i] for k in MAIN)
            main_stat = np.sqrt(sum(shown[k][2][i] ** 2 for k in MAIN))
            total = main + shown["other"][1][i]
            row.update({
                "total_main": f"{main:.6g}", "total_main_stat": f"{main_stat:.6g}",
                "total_all": f"{total:.6g}", "total_all_stat": f"{np.hypot(main_stat, shown['other'][2][i]):.6g}",
                "other_fraction": f"{shown['other'][1][i] / total:.6g}" if total > 0 else "nan",
            })
            writer.writerow(row)


def main() -> int:
    args = parse_args()
    paths = sorted(glob.glob(str(args.run_dir / args.results_glob)))
    if not paths:
        raise ValueError(f"No files match {args.run_dir / args.results_glob}")
    grouped, per_dataset, samples, meta_list = load(paths, args.expected_samples)
    incomplete = [row for row in samples if row["processed"] != row["expected"]]
    run_name = args.run_dir.resolve().name
    files_per_dir = {}
    for path in paths:
        files_per_dir[Path(path).parent.name] = files_per_dir.get(Path(path).parent.name, 0) + 1
    if args.output_dir is None:
        prefix = "PRELIMINARY_INCOMPLETE_" if incomplete else ""
        args.output_dir = Path("analysis_products/plots/lost_lepton/1l_cr_mc_composition") / f"{prefix}{run_name}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lumi = {m["era"]["lumi"] for m in meta_list}

    report = [
        (f"STATUS: PRELIMINARY - {len(incomplete)} of {len(samples)} samples incomplete (pre-patch); "
         "normalization uses the processed events, so only MC statistics are reduced.") if incomplete else "STATUS: all samples complete",
        "Binning: stored histogram bins (mT 5 GeV; HT, HTmiss 50 GeV; integer Nb, Njet), not the variable bins of the "
        "RA2b 24/9/26 slides; contents beyond the displayed range are folded into the last bin.",
        f"Inputs: {len(paths)} .result files ({args.results_glob}) in {args.run_dir}: "
        + ", ".join(f"{d} {n}" for d, n in sorted(files_per_dir.items()))
        + f"; merged into {len(samples)} samples, per-file event counts summing to each merged count (no overlap)",
        f"Normalization: mergeAndScale, lumi from era metadata {sorted(lumi)} fb^-1; per-sample scale lumi*x_sec/normalization "
        f"verified independently for every histogram (modes: {sorted({str(r['mc_normalization']) for r in samples})})",
        "Groups: " + "; ".join(
            f"{k}: {sum(r['group'] == k for r in samples)} samples in "
            f"{sorted({r['dataset'] for r in samples if r['group'] == k})}" for k in GROUPS
        ),
        f"Incomplete samples ({len(incomplete)}/{len(samples)}):",
    ]
    report += [f"    {r['dataset']}/{r['sample']}: {r['processed']}/{r['expected']} ({r['processed'] / r['expected']:.2%})" for r in incomplete]

    # Selected yields: every histogram (with flow) and the search-bin histogram
    # must agree, and the stacked total must equal the sum over all datasets.
    report.append("Integrated 1l CR yields (MT histogram incl. flow; MC stat. unc.):")
    all_total = sum(grouped[k]["MT"][0].sum() for k in (*MAIN, "other"))
    for key in (*MAIN, "other", *OTHER_PARTS):
        values, variances, _ = grouped[key]["MT"]
        report.append(f"    {key:11s} {values.sum():12.6g} +- {np.sqrt(variances.sum()):.3g}  ({values.sum() / all_total:.2%} of all MC)")
    dataset_total = sum(hists["MT"][0].sum() for hists in per_dataset.values())
    report.append(f"    {'total':11s} {all_total:12.6g}  (sum over datasets {dataset_total:.6g})")
    if not np.isclose(all_total, dataset_total, rtol=1e-12):
        raise ValueError("Grouped total does not equal the sum over datasets")
    for key in (*MAIN, "other"):
        sb = grouped[key]["SearchBinYield"][0]
        diffs = [grouped[key][spec["hist"]][0].sum() - sb[1:-1].sum() for spec in VARIABLES.values()]
        if sb[0] + sb[-1] != 0 or not np.allclose(diffs, 0.0, atol=1e-6 * max(sb.sum(), 1)):
            raise ValueError(f"{key}: histogram totals disagree with the search-bin yield: {diffs}")

    args_out = args.output_dir
    summary_rows = []
    for variable, spec in VARIABLES.items():
        shown = {key: fine_display(grouped[key], spec["hist"], spec["display"]) for key in (*MAIN, "other", *OTHER_PARTS)}
        for key, (edges, values, errors, below, above) in shown.items():
            if not (np.all(np.isfinite(values)) and np.all(np.isfinite(errors))):
                raise ValueError(f"{variable}/{key}: non-finite yields")
            summary_rows.append({"variable": variable, "component": key, "yield": values.sum(),
                                 "folded_below": below, "folded_above": above})
        main_sum = np.sum([shown[k][1] for k in MAIN], axis=0)
        other_frac = shown["other"][1] / np.where(main_sum + shown["other"][1] > 0, main_sum + shown["other"][1], np.nan)
        report.append(
            f"{variable}: total main {main_sum.sum():.6g}, other {shown['other'][1].sum():.6g} "
            f"({shown['other'][1].sum() / (main_sum.sum() + shown['other'][1].sum()):.2%}); max per-bin other fraction "
            f"{np.nanmax(other_frac):.2%}; folded into edge bins: below {sum(shown[k][3] for k in MAIN):.3g}, "
            f"above {sum(shown[k][4] for k in MAIN):.3g}"
        )
        draw(variable, shown, meta_list, args_out / f"{variable}_1l_cr_mc", components=MAIN)
        draw(variable, shown, meta_list, args_out / f"{variable}_1l_cr_mc_with_other", components=("other", *MAIN))
        write_csv(args_out / f"{variable}_1l_cr_mc_yields.csv", shown)

    with (args_out / "integrated_yields.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["variable", "component", "yield", "folded_below", "folded_above"])
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    with (args_out / "sample_status.csv").open("w", newline="") as handle:
        fields = ["dataset", "sample", "group", "processed", "expected", "fraction", "x_sec", "scale", "raw_entries", "mc_normalization"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in samples:
            row = copy.copy(row)
            row["fraction"] = f"{row['processed'] / row['expected']:.6f}"
            writer.writerow(row)

    (args_out / "validation_summary.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"Wrote plots, tables and validation_summary.txt to {args_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
