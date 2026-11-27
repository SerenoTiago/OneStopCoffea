#!/usr/bin/env python3
"""Selection-yield comparison: original (m_T < 100 GeV) vs inclusive-m_T 1L CR.

Run with CRDIAG_CAMPAIGN=<1l_nomt campaign> CRDIAG_PIPELINE_SET=1l_nomt after
verify_cr_campaign.py.  Unweighted event counts per diagnostic stage from
CRD_JetN (both pipelines, same campaign = identical processed events).

Per stage: N(original), N(inclusive), absolute and relative increase.

Veto rejection fractions with 68% Clopper-Pearson intervals:
    JVM  f = N(jvmRemoved) / N(jvmN1)      BJV  f = N(bjvRemoved) / N(bjvN1)
for the original selection, the inclusive selection, and the ADDED events
alone (inclusive minus original = events with m_T >= 100 GeV passing every
other cut).  The inclusive rejection is the event-weighted mix of the other
two, so a difference between "original" and "inclusive" rejection comes only
from the composition of the added population, which the "added" column shows
directly; the vetoes themselves are identical in both pipelines.

Output: <campaign>/plots/selection_summaries/nomt_yield_comparison.{md,csv,json}
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cr_diagnostics_common import CAMPAIGN, ERAS, STAGES, load_merged  # noqa: E402

REF, NOMT = "susy_1l_cr", "susy_1l_cr_noMT"
OUT = CAMPAIGN / "plots" / "selection_summaries"


def cp(k, n, cl=0.6827):
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    a = (1 - cl) / 2
    lo = 0.0 if k == 0 else beta.ppf(a, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a, k + 1, n - k)
    return k / n, lo, hi


def counts(H):
    jn = H["CRD_JetN"]
    return {st: float(jn[st, :].values(flow=True).sum()) for st in STAGES}


def fmt_f(t):
    f, lo, hi = t
    return "n/a" if f != f else f"{100 * f:.2f}% (+{100 * (hi - f):.2f}/-{100 * (f - lo):.2f})"


def main():
    merged = load_merged()
    rows, md, js = [], [], {}
    lumi = merged["lumi"]
    md.append("# 1L CR yields: original (m_T < 100 GeV) vs inclusive m_T\n")
    md.append(f"Campaign `{CAMPAIGN.name}`; both selections from the same processing pass.  "
              f"Unweighted events.  Effective luminosity {lumi['effective']:.3f} fb^-1 "
              f"(processed fraction {100 * merged['completeness']['all']:.4f}%).\n")
    for key in ["all"] + ERAS:
        r, n = counts(merged["hists"][key][REF]), counts(merged["hists"][key][NOMT])
        tag = "2024C-I" if key == "all" else f"2024{key}"
        md.append(f"\n## {tag}\n")
        md.append("| stage | N original | N inclusive | increase | relative |")
        md.append("|---|---:|---:|---:|---:|")
        for st in STAGES:
            inc = n[st] - r[st]
            rel = inc / r[st] if r[st] else float("nan")
            md.append(f"| {st} | {r[st]:,.0f} | {n[st]:,.0f} | {inc:,.0f} | {100 * rel:.2f}% |")
            rows.append({"era": tag, "stage": st, "N_original": int(r[st]), "N_inclusive": int(n[st]),
                         "increase": int(inc), "relative_increase": rel})
        veto = {}
        for name, rem, n1 in (("jet veto map", "jvmRemoved", "jvmN1"), ("bad-jet veto", "bjvRemoved", "bjvN1")):
            fo = cp(r[rem], r[n1])
            fi = cp(n[rem], n[n1])
            fa = cp(n[rem] - r[rem], n[n1] - r[n1])
            veto[name] = {"original": fo, "inclusive": fi, "added_mT_ge_100": fa}
            md.append(f"\n{name} rejection N({rem})/N({n1}): original {fmt_f(fo)}; inclusive {fmt_f(fi)}; "
                      f"added (m_T >= 100 GeV) events {fmt_f(fa)}")
        js[tag] = {"original": r, "inclusive": n, "rejection": veto}
    md.append("\nThe vetoes are identical in both selections.  A change of the rejection from 'original' to "
              "'inclusive' is due only to the different rejection in the added m_T >= 100 GeV population "
              "(last value), weighted by its share of the N-1 stage.\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nomt_yield_comparison.md").write_text("\n".join(md) + "\n")
    with (OUT / "nomt_yield_comparison.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "nomt_yield_comparison.json").write_text(json.dumps(js, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
