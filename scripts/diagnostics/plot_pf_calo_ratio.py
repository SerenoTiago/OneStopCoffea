#!/usr/bin/env python3
"""PFMET / CaloMET for the background categories of the MET-definition study.

Input: ``.result`` files from ``configurations/diagnostics/met_definition_study.py``
(normalised with ``mergeAndScale``, as in ``plot_met_definition_comparison.py``).

No rerun is needed.  The study stores CaloMET / PFMET (pair ``PFMET__CaloMET``)
in 100 bins of width 0.05 on [0, 5], plus underflow and overflow.  Each bin
[a, b] with a > 0 maps exactly onto PFMET / CaloMET in [1/b, 1/a]:

* CaloMET / PFMET < 0.2  ->  PFMET / CaloMET > 5 (the Run-2 cleaning cut).
  0.2 is a stored bin edge, so the "> 5" fraction is exact.
* CaloMET / PFMET > 5 (overflow, including PFMET = 0) -> PFMET / CaloMET < 0.2,
  drawn as the single bin [0, 0.2].
* The remaining bins become PFMET / CaloMET bins with edges 1/(edge), which are
  narrow near 1 and wider towards 5 (the widest is [4, 5]).

Normalisation: each curve is divided by its total yield INCLUDING the
overflow, then by the bin width (density).  The "> 5" bin is drawn on
[5, 5 + OVERFLOW_WIDTH] at height fraction / OVERFLOW_WIDTH, and is labelled
with its fraction of the total.

Outputs: ``<output>/pf_over_calo__<stage>.{pdf,png}`` and
``<output>/pf_over_calo.csv`` (yield and "> 5" fraction per category/stage);
with ``--signal``, the same for the T2tt points as ``pf_over_calo_signal*``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_met_definition_comparison import (  # noqa: E402
    check_one_signal_sample_per_dataset,
    cms_label,
    find_results,
    select,
    signal_categories,
    summed,
)

from analyzer.core.results import loadResults, mergeAndScale  # noqa: E402

PAIR = "PFMET__CaloMET"  # stored as y / x = CaloMET / PFMET
STAGES = ("preselection", "baseline")
CUT = 5.0
OVERFLOW_WIDTH = 1.0

LOST_LEPTON = ("tt_semileptonic_2024", "tt_dileptonic_2024", "wjets_2024")
CATEGORIES = {
    "total_background": (
        "Total background",
        ("qcd_inclusive_2024", "zjets_2024", "tt_hadronic_2024", *LOST_LEPTON, "diboson_2024"),
    ),
    "qcd": ("QCD multijet", ("qcd_inclusive_2024",)),
    "lost_lepton": (r"Lost lepton ($t\bar{t}$ 1$\ell$, 2$\ell$, W+jets)", LOST_LEPTON),
    "z_nunu": (r"$Z\to\nu\bar{\nu}$+jets", ("zjets_2024",)),
    "other": (r"Other ($t\bar{t}$ 0$\ell$, diboson)", ("tt_hadronic_2024", "diboson_2024")),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help=".result files or directories containing them")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--signal", action="store_true",
                        help="plot the T2tt signal points found in the inputs instead of the backgrounds")
    return parser.parse_args()


def invert(calo_over_pf):
    """CaloMET/PFMET 1D histogram -> (PF/Calo edges, in-range yields, '> 5' yield, total)."""
    edges = calo_over_pf.axes[0].edges
    values = calo_over_pf.values(flow=True)  # [underflow, bins..., overflow]
    if values[0] != 0:
        sys.exit("CaloMET/PFMET has underflow; ratios should be >= 0")
    bins = values[1:-1]
    cut_index = int(np.flatnonzero(np.isclose(edges, 1.0 / CUT))[0])  # edge at 0.2
    above_cut = bins[:cut_index].sum()  # CaloMET/PFMET < 0.2
    kept = bins[cut_index:][::-1]  # CaloMET/PFMET in [0.2, 5], reversed
    new_edges = np.concatenate([[0.0], 1.0 / edges[cut_index:][::-1]])
    new_values = np.concatenate([[values[-1]], kept])  # overflow -> [0, 0.2]
    return new_edges, new_values, above_cut, values.sum()


def format_percent(fraction):
    if fraction == 0:
        return "0%"
    percent = 100 * fraction
    if percent < 1e-4:
        return "< 0.0001%"
    return f"{np.format_float_positional(percent, precision=2, fractional=False)}%"


def draw(curves, stage, lumi, path):
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    label_lines = []
    for (title, edges, values, above, total), color in zip(curves, colors):
        density = values / total / np.diff(edges)
        fraction = above / total
        plot_edges = np.append(edges, CUT + OVERFLOW_WIDTH)
        plot_values = np.append(density, fraction / OVERFLOW_WIDTH)
        mplhep.histplot(plot_values, plot_edges, ax=ax, label=title, color=color, linewidth=1.8)
        label_lines.append((format_percent(fraction), color))
    ax.axvline(CUT, color="0.3", linestyle=":", linewidth=1.0)
    ax.axvline(1.0, color="0.4", linestyle="--", linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlim(0, CUT + OVERFLOW_WIDTH)
    ticks = [0, 1, 2, 3, 4, 5, CUT + OVERFLOW_WIDTH / 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0", "1", "2", "3", "4", "5", "> 5"])
    ax.set_xlabel(r"PF $p_{T}^{miss}$ / Calo $p_{T}^{miss}$")
    ax.set_ylabel("Fraction of events / unit PF/Calo ratio")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax * 1e4)  # headroom for the legend and the overflow labels
    # Overflow fractions, stacked at the top of the "> 5" column in each curve's colour.
    transform = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    x_text = CUT + OVERFLOW_WIDTH / 2
    for i, (text, color) in enumerate(label_lines):
        ax.text(x_text, 0.95 - 0.055 * i, text, transform=transform, ha="center", va="top",
                color=color, fontsize=12, fontweight="bold")
    ax.legend(fontsize=12, loc="upper left", bbox_to_anchor=(0.2, 1.0))
    cms_label(ax, lumi)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def main():
    plt.style.use(mplhep.style.CMS)
    args = parse_args()
    raw = loadResults(find_results(args.inputs))
    if args.signal:
        check_one_signal_sample_per_dataset(raw)
        categories = dict(sorted(signal_categories(raw).items()))
        if not categories:
            sys.exit("No T2tt signal samples in the inputs")
        prefix = "pf_over_calo_signal"
    else:
        categories = CATEGORIES
        prefix = "pf_over_calo"
    results = mergeAndScale(raw)
    available = set(results.keys())
    lumis = {results[d].metadata["era"]["lumi"] for d in available}
    if len(lumis) != 1:
        sys.exit(f"Inputs mix luminosities {sorted(lumis)}")
    lumi = lumis.pop()

    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        curves = []
        for key, (title, datasets) in categories.items():
            h, missing = summed(results, datasets, "METPairRatio", available)
            if h is None:
                sys.exit(f"{key}: missing datasets {missing}")
            edges, values, above, total = invert(select(h, PAIR, stage)[sum, :])
            curves.append((title, edges, values, above, total))
            rows.append(dict(stage=stage, category=key, yield_=f"{total:.6g}",
                             frac_pf_over_calo_gt_5=f"{above / total:.6g}"))
        draw(curves, stage, lumi, args.output / f"{prefix}__{stage}")

    with open(args.output / f"{prefix}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stage", "category", "yield", "frac_pf_over_calo_gt_5"])
        writer.writeheader()
        for row in rows:
            row["yield"] = row.pop("yield_")
            writer.writerow(row)
    print(f"Wrote {len(rows)} rows and {len(STAGES)} plots to {args.output}")


if __name__ == "__main__":
    main()
