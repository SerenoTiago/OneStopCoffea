#!/usr/bin/env python3
"""Plot the MET-definition study (PF vs PUPPI vs Calo MET).

Input: ``.result`` files from ``configurations/diagnostics/met_definition_study.py``.
MC is normalised with ``mergeAndScale`` to the era luminosity (2024:
109.95 fb^-1) unless ``--lumi`` is given.

Outputs, per stage (``baseline``, ``preselection``):

* ``maps/<stage>/<category>__<x>_vs_<y>.{pdf,png}``: y magnitude versus x
  magnitude, log colour scale, with the y = x diagonal;
* ``ratio_maps/<stage>/<category>__<x>_vs_<y>.{pdf,png}``: y / x versus x;
* ``overlays/<stage>/ratio__<x>_vs_<y>.{pdf,png}`` and ``dphi__...``:
  unit-normalised y / x and |dphi(x, y)| for every category on one plot;
* ``summary.csv``: per category, stage and pair, the yield, raw MC events,
  median y / x and the fractions with |y/x - 1| < 0.2 and with y/x outside
  [0.5, 2].
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep
import numpy as np
from matplotlib.colors import LogNorm

from analyzer.core.results import loadResults, mergeAndScale


PIPELINES = ("met_definition_backgrounds", "met_definition_signals")
STAGES = ("baseline", "preselection")

BACKGROUNDS = {
    "qcd": ("QCD multijet", ("qcd_inclusive_2024",)),
    "z_nunu": (r"$Z\to\nu\bar{\nu}$+jets", ("zjets_2024",)),
    "ttbar": (
        r"$t\bar{t}$",
        ("tt_hadronic_2024", "tt_semileptonic_2024", "tt_dileptonic_2024"),
    ),
    "total_background": (
        "Total background",
        (
            "qcd_inclusive_2024",
            "zjets_2024",
            "tt_hadronic_2024",
            "tt_semileptonic_2024",
            "tt_dileptonic_2024",
            "wjets_2024",
            "diboson_2024",
        ),
    ),
}

LABELS = {
    "PFMET": r"PF $p_{T}^{miss}$",
    "PuppiMET": r"PUPPI $p_{T}^{miss}$",
    "CaloMET": r"Calo $p_{T}^{miss}$",
    "HTMiss": r"$H_{T}^{miss}$",
    "GenMET": r"Gen $p_{T}^{miss}$",
}

DEFAULT_MAP_PAIRS = ("PFMET__CaloMET", "PFMET__PuppiMET")
SIGNAL_SAMPLE = re.compile(r"signal_T2tt_(\d+)_(\d+)$")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help=".result files or directories containing them")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--lumi", type=float, default=None, help="override the era luminosity [fb^-1]")
    parser.add_argument(
        "--map-pairs",
        nargs="+",
        default=list(DEFAULT_MAP_PAIRS),
        help="pairs drawn as 2D maps (x__y); 'all' for every pair",
    )
    parser.add_argument("--max-met", type=float, default=1500.0, help="upper axis limit for magnitudes [GeV]")
    return parser.parse_args()


def find_results(inputs):
    paths = []
    for path in inputs:
        paths += sorted(path.rglob("*.result")) if path.is_dir() else [path]
    if not paths:
        sys.exit("No .result files found")
    return [str(p) for p in paths]


def check_one_signal_sample_per_dataset(results):
    """mergeAndScale sums samples within a dataset; signal mass points must not be summed."""
    for dataset in results.keys():
        samples = list(results[dataset].keys())
        if any(SIGNAL_SAMPLE.match(s) for s in samples) and len(samples) != 1:
            sys.exit(
                f"{dataset} has {len(samples)} signal samples {samples}; run one mass "
                "point per output directory so they are not summed"
            )


def signal_categories(raw):
    """Map category key -> (title, (dataset,)) for every signal dataset present."""
    out = {}
    for dataset in raw.keys():
        for sample in raw[dataset].keys():
            match = SIGNAL_SAMPLE.match(sample)
            if match:
                mstop, mlsp = match.groups()
                out[f"t2tt_{mstop}_{mlsp}"] = (
                    rf"T2tt ($m_{{\tilde{{t}}}}$, $m_{{\tilde{{\chi}}^0_1}}$) = ({mstop}, {mlsp}) GeV",
                    (dataset,),
                )
    return out


def get_hist(results, dataset, name):
    pipelines = results[dataset]["pipelines"]
    for pipeline in PIPELINES:
        if pipeline in pipelines:
            item = pipelines[pipeline][name]
            return getattr(item, "histogram", item)
    raise KeyError(f"{dataset}: no MET-definition pipeline")


def summed(results, datasets, name, available):
    missing = [d for d in datasets if d not in available]
    if missing:
        return None, missing
    total = None
    for dataset in datasets:
        h = get_hist(results, dataset, name)
        total = h.copy() if total is None else total + h
    return total, []


def select(h, pair, stage):
    return h[{"pair": pair, "stage": stage}]


def cms_label(ax, lumi):
    mplhep.cms.label("Private Work", data=False, lumi=round(lumi, 2), com=13.6, ax=ax, fontsize=14)


def draw_map(h2, x_name, y_name, title, stage, lumi, path, max_met, ratio=False):
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    xe = h2.axes[0].edges
    ye = h2.axes[1].edges
    values = h2.values().T
    positive = values[values > 0]
    if positive.size == 0:
        plt.close(fig)
        return False
    norm = LogNorm(vmin=positive.min(), vmax=positive.max())
    mesh = ax.pcolormesh(xe, ye, np.where(values > 0, values, np.nan), norm=norm, cmap="viridis", shading="flat")
    fig.colorbar(mesh, ax=ax, label=f"Events / bin ({lumi:g} fb$^{{-1}}$)")
    ax.set_xlim(0, max_met)
    ax.set_xlabel(f"{LABELS[x_name]} [GeV]")
    if ratio:
        ax.axhline(1.0, color="red", linestyle="--", linewidth=1.2)
        ax.set_ylim(0, 3)
        ax.set_ylabel(f"{LABELS[y_name]} / {LABELS[x_name]}")
    else:
        ax.plot([0, max_met], [0, max_met], color="red", linestyle="--", linewidth=1.2, label="y = x")
        ax.set_ylim(0, max_met)
        ax.set_ylabel(f"{LABELS[y_name]} [GeV]")
    ax.text(0.03, 0.97, f"{title}\n{stage}", transform=ax.transAxes, va="top", ha="left", fontsize=13,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    cms_label(ax, lumi)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    return True


def draw_overlay(curves, xlabel, stage, lumi, path, reference=None):
    fig, ax = plt.subplots(figsize=(9, 6.5))
    drawn = False
    for title, edges, values in curves:
        total = values.sum()
        if total <= 0:
            continue
        density = values / total / np.diff(edges)
        mplhep.histplot(density, edges, ax=ax, label=title, linewidth=1.8)
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    if reference is not None:
        ax.axvline(reference, color="0.4", linestyle="--", linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalized to unit area")
    ax.legend(fontsize=11, title=stage, title_fontsize=11)
    cms_label(ax, lumi)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def ratio_summary(h_ratio_1d):
    """Median and agreement fractions from a y/x histogram (flow included)."""
    edges = h_ratio_1d.axes[0].edges
    values = h_ratio_1d.values(flow=True)  # [underflow, bins..., overflow]
    total = values.sum()
    if total <= 0:
        return dict(median_ratio="", frac_within_20pct="", frac_outside_0p5_2="")
    lows = np.concatenate(([-np.inf], edges[:-1], [edges[-1]]))
    highs = np.concatenate(([edges[0]], edges[1:], [np.inf]))
    cumulative = np.cumsum(values) / total
    index = int(np.searchsorted(cumulative, 0.5))
    if np.isfinite(lows[index]) and np.isfinite(highs[index]) and values[index] > 0:
        # Linear interpolation inside the bin holding the median.
        below = cumulative[index - 1] if index > 0 else 0.0
        fraction = (0.5 - below) / (values[index] / total)
        median = lows[index] + fraction * (highs[index] - lows[index])
    else:
        median = highs[index] if np.isfinite(highs[index]) else lows[index]
    within = values[(lows >= 0.8 - 1e-9) & (highs <= 1.2 + 1e-9)].sum() / total
    outside = values[(highs <= 0.5 + 1e-9) | (lows >= 2.0 - 1e-9)].sum() / total
    return dict(
        median_ratio=f"{median:.3f}",
        frac_within_20pct=f"{within:.4f}",
        frac_outside_0p5_2=f"{outside:.4f}",
    )


def main():
    plt.style.use(mplhep.style.CMS)
    args = parse_args()
    paths = find_results(args.inputs)
    raw = loadResults(paths)
    check_one_signal_sample_per_dataset(raw)
    categories = {**signal_categories(raw), **BACKGROUNDS}
    results = mergeAndScale(raw, luminosity_override=args.lumi)
    available = set(results.keys())

    lumi = args.lumi
    if lumi is None:
        lumis = {results[d].metadata["era"]["lumi"] for d in available}
        if len(lumis) != 1:
            sys.exit(f"Inputs mix luminosities {sorted(lumis)}; pass --lumi")
        lumi = lumis.pop()

    hists = {}
    for key, (title, datasets) in categories.items():
        entry = {}
        for name in ("METPairMagnitude", "METPairMagnitudeRaw", "METPairRatio", "METPairDeltaPhi"):
            h, missing = summed(results, datasets, name, available)
            if h is None:
                print(f"skipping {key}: missing datasets {missing}")
                break
            entry[name] = h
        else:
            hists[key] = (title, entry)
    if not hists:
        sys.exit("No category has all of its datasets")

    all_pairs = []
    for _, entry in hists.values():
        for pair in entry["METPairMagnitude"].axes["pair"]:
            if pair not in all_pairs:
                all_pairs.append(pair)
    map_pairs = all_pairs if args.map_pairs == ["all"] else args.map_pairs

    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        for pair in all_pairs:
            x_name, y_name = pair.split("__")
            ratio_curves, dphi_curves = [], []
            for key, (title, entry) in hists.items():
                if pair not in list(entry["METPairMagnitude"].axes["pair"]):
                    continue
                mag = select(entry["METPairMagnitude"], pair, stage)
                raw_mag = select(entry["METPairMagnitudeRaw"], pair, stage)
                ratio = select(entry["METPairRatio"], pair, stage)
                dphi = select(entry["METPairDeltaPhi"], pair, stage)
                ratio_1d = ratio[sum, :]
                dphi_1d = dphi[sum, :]
                ratio_curves.append((title, ratio_1d.axes[0].edges, ratio_1d.values()))
                dphi_curves.append((title, dphi_1d.axes[0].edges, dphi_1d.values()))
                rows.append(dict(
                    category=key,
                    stage=stage,
                    pair=pair,
                    yield_=f"{mag.sum(flow=True).value:.4g}",
                    raw_mc_events=int(raw_mag.sum(flow=True)),
                    **ratio_summary(ratio_1d),
                ))
                if pair in map_pairs:
                    stem = f"{key}__{x_name}_vs_{y_name}"
                    draw_map(mag, x_name, y_name, title, stage, lumi,
                             args.output / "maps" / stage / stem, args.max_met)
                    draw_map(ratio, x_name, y_name, title, stage, lumi,
                             args.output / "ratio_maps" / stage / stem, args.max_met, ratio=True)
            draw_overlay(ratio_curves, f"{LABELS[y_name]} / {LABELS[x_name]}", stage, lumi,
                         args.output / "overlays" / stage / f"ratio__{x_name}_vs_{y_name}", reference=1.0)
            draw_overlay(dphi_curves, rf"$|\Delta\phi|$({LABELS[x_name]}, {LABELS[y_name]})", stage, lumi,
                         args.output / "overlays" / stage / f"dphi__{x_name}_vs_{y_name}")

    with (args.output / "summary.csv").open("w", newline="") as handle:
        fields = ["category", "stage", "pair", "yield", "raw_mc_events",
                  "median_ratio", "frac_within_20pct", "frac_outside_0p5_2"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            row["yield"] = row.pop("yield_")
            writer.writerow(row)
    print(f"Wrote {len(rows)} summary rows and plots for {sorted(hists)} to {args.output}")


if __name__ == "__main__":
    main()
