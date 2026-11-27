#!/usr/bin/env python3
"""Cross-pipeline verification of the run3_2024_1l_nomt_diagnostics campaign.

Run after ``verify_cr_campaign.py`` (with CRDIAG_CAMPAIGN / CRDIAG_PIPELINE_SET
=1l_nomt), which checks each pipeline on its own and writes
merged_histograms.pkl.  This script compares the two pipelines (reference
``susy_1l_cr`` with mt_lt_100, ``susy_1l_cr_noMT`` without) and the reference
with the 2026-11-18 campaign:

per sample (from the .result files):
  * identical coverage: both diagnostics saw every processed event, same
    cutflow 'initial'; one provenance per sample is shared by construction
  * selections differ only by mt_lt_100 (cut lists, one-cut counts, cutflow
    before mt_lt_100)
  * N(noMT, nom) == N-1(mt_lt_100) of the reference
  * per stage N(noMT) >= N(ref); cell-by-cell CRD_JetEtaPhi (both jet sets,
    all stages) and CRD_JetEtaPhiVetoHit noMT >= ref
  * MT histogram: noMT below 100 GeV == ref; ref empty at >= 100 GeV
  * vs 2026-11-18: if the sample's processed chunks are identical in both
    campaigns, every reference histogram and the cutflow are identical; else
    the coverage difference is reported
per era and combined: the same yield / occupancy relations on merged hists.

Output: <campaign>/plots/verification/nomt_verification.{txt,json}.
Exit 1 if any check fails.
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyzer.core.results import loadResults  # noqa: E402
from cr_diagnostics_common import CAMPAIGN, DATASET, ERAS, STAGES, era_of, load_merged  # noqa: E402

REF, NOMT, REMOVED = "susy_1l_cr", "susy_1l_cr_noMT", "mt_lt_100"
OLD = REPO / "analysis_products/diagnostics/2026-11-18_072324_run3_2024_cr_diagnostics_INCOMPLETE-99_979"
HISTS = [
    "CRD_JetEtaPhi", "CRD_JetEtaPhiVetoHit", "CRD_NVetoHitJets", "CRD_JetN", "CRD_BadJetPt",
    "CRD_BadJetEta", "CRD_BadJetDPhiHTMiss", "CRD_NBadJets", "CRD_METRatio", "CRD_METRatioInvalid",
    "CRD_METMagnitude", "CRD_TrigEff", "CRD_HLTAvailable", "CRD_Consistency",
    "MT", "LeptonPt", "PFMET", "JetHT", "JetN", "BJetN", "HTMiss", "SearchBinYield",
]
lines, failures, info = [], [], {}


def check(name, ok, detail=""):
    msg = f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail != "" else "")
    lines.append(msg)
    if not ok:
        failures.append(name)
        print(msg)


def load_dirs(campaign):
    dirs = sorted(p for p in (campaign / "results").iterdir() if p.is_dir())
    files = sorted(f for d in dirs for f in glob.glob(str(d / "*.result")))
    return loadResults(files), files


def fsum(h):
    return float(h.values(flow=True).sum())


def central(h):
    if "variation" not in h.axes.name:
        return h
    if "central" in list(h.axes["variation"]):
        return h[{"variation": "central"}]
    h = h.project(*[a.name for a in h.axes if a.name != "variation"])
    h.reset()
    return h


def relations(tag, H_r, H_n, n1_mt=None, nom_n=None):
    """Yield and occupancy relations between the two pipelines' histograms."""
    jr, jn = H_r["CRD_JetN"], H_n["CRD_JetN"]
    counts = {}
    for st in STAGES:
        a, b = fsum(jr[st, :]), fsum(jn[st, :])
        counts[st] = (a, b)
        check(f"{tag}: {st}: N(noMT) >= N(ref)", b >= a, f"{b:.0f} >= {a:.0f}")
    if n1_mt is not None:
        check(f"{tag}: N(noMT, nom) == N-1(mt_lt_100) of ref", counts["nom"][1] == n1_mt == (nom_n if nom_n is not None else n1_mt),
              f"{counts['nom'][1]:.0f} vs {n1_mt}")
    er, en = H_r["CRD_JetEtaPhi"], H_n["CRD_JetEtaPhi"]
    bad = []
    for st in STAGES:
        for js in ("vetoCandidate", "htmissJet"):
            if np.any(en[st, js, :, :].values(flow=True) < er[st, js, :, :].values(flow=True)):
                bad.append(f"{st}/{js}")
        if np.any(H_n["CRD_JetEtaPhiVetoHit"][st, :, :].values(flow=True)
                  < H_r["CRD_JetEtaPhiVetoHit"][st, :, :].values(flow=True)):
            bad.append(f"{st}/vetoHit")
    check(f"{tag}: cell-by-cell occupancy noMT >= ref (all stages, both jet sets, veto hits)", not bad, bad or "")
    mr, mn = central(H_r["MT"]), central(H_n["MT"])
    k = int(np.searchsorted(mr.axes[0].edges, 100.0))
    vr, vn = mr.values(flow=True), mn.values(flow=True)
    check(f"{tag}: MT hist: noMT [0,100) == ref and ref empty >= 100",
          np.array_equal(vr[: k + 1], vn[: k + 1]) and vr[k + 1:].sum() == 0,
          f"ref {vr.sum():.0f}; noMT {vn.sum():.0f} of which >= 100 GeV {vn[k + 1:].sum():.0f}")
    return counts


def main():
    new, new_files = load_dirs(CAMPAIGN)
    old, _ = load_dirs(OLD)
    samples = sorted(new[DATASET].results)
    check("samples: 16", len(samples) == 16, len(samples))
    per_sample = {}
    for s in samples:
        sd = new[DATASET][s]
        pr, pn = sd["pipelines"][REF], sd["pipelines"][NOMT]
        fr, fnm = pr["selection"], pn["selection"]
        done = int(sd["_provenance"].chunked_events)
        cr, cn = pr["CRD_Consistency"].histogram, pn["CRD_Consistency"].histogram
        check(f"{s}: identical coverage (both diagnostics saw all {done} processed events)",
              int(cr["events"]) == int(cn["events"]) == done == int(fr.cutflow["initial"]) == int(fnm.cutflow["initial"]))
        check(f"{s}: cut lists differ only by {REMOVED}",
              [c for c in fr.cuts if c != REMOVED] == list(fnm.cuts) and REMOVED in fr.cuts)
        check(f"{s}: one-cut counts identical", all(int(fr.one_cut[c]) == int(fnm.one_cut[c]) for c in fnm.cuts))
        before = list(fr.cuts)[: list(fr.cuts).index(REMOVED)]
        check(f"{s}: cutflow identical before {REMOVED}",
              all(int(fr.cutflow[c]) == int(fnm.cutflow[c]) for c in ["initial", *before]))
        H_r = {h: pr[h].histogram for h in HISTS}
        H_n = {h: pn[h].histogram for h in HISTS}
        n1 = int(fr.n_minus_one[REMOVED])
        counts = relations(s, H_r, H_n, n1_mt=n1, nom_n=int(fnm.cutflow[fnm.cuts[-1]]))

        # ---- vs 2026-11-18 ---------------------------------------------------
        so = old[DATASET][s]
        lfn = lambda k: "/store" + k.split("/store", 1)[1]  # noqa: E731
        cov_new = {lfn(k): sorted(v.chunks or []) for k, v in sd["_provenance"].file_set.files.items()}
        cov_old = {lfn(k): sorted(v.chunks or []) for k, v in so["_provenance"].file_set.files.items()}
        same_cov = cov_new == cov_old
        done_old = int(so["_provenance"].chunked_events)
        entry = {"era": era_of(s), "processed": done, "processed_2026_11_18": done_old,
                 "same_coverage_as_2026_11_18": same_cov,
                 "ref": {st: c[0] for st, c in counts.items()}, "noMT": {st: c[1] for st, c in counts.items()}}
        po = so["pipelines"][REF]
        if same_cov:
            bad = [h for h in HISTS if not (po[h].histogram.axes == H_r[h].axes
                   and np.array_equal(po[h].histogram.values(flow=True), H_r[h].values(flow=True)))]
            check(f"{s}: ref identical to 2026-11-18 (same coverage): {len(HISTS)} histograms bin-by-bin", not bad, bad or "")
            fo = po["selection"]
            check(f"{s}: ref cutflow / N-1 identical to 2026-11-18",
                  {k: int(v) for k, v in fo.cutflow.items()} == {k: int(v) for k, v in fr.cutflow.items()}
                  and {k: int(v) for k, v in fo.n_minus_one.items()} == {k: int(v) for k, v in fr.n_minus_one.items()})
        else:
            sub = all(set(map(tuple, cov_old.get(f, []))) <= set(map(tuple, c)) for f, c in cov_new.items()) and set(cov_old) <= set(cov_new)
            entry["old_chunks_subset_of_new"] = sub
            entry["nom_ref_2026_11_18"] = fsum(po["CRD_JetN"].histogram["nom", :])
            lines.append(f"[INFO] {s}: coverage differs from 2026-11-18: processed {done} vs {done_old} "
                         f"(old chunks subset of new: {sub}); nom ref {counts['nom'][0]:.0f} vs {entry['nom_ref_2026_11_18']:.0f}")
        per_sample[s] = entry

    merged = load_merged()
    tot = {}
    for key in ["all"] + ERAS:
        H_r, H_n = merged["hists"][key][REF], merged["hists"][key][NOMT]
        fl = merged["flows"][key]
        n1 = fl[REF]["n_minus_one"][REMOVED]
        tot[key] = relations(f"merged {key}", H_r, H_n, n1_mt=n1,
                             nom_n=fl[NOMT]["cutflow"][fl[NOMT]["cuts"][-1]])
    info["targets_2026_11_18"] = {"nom_ref": 100747, "n1_mt_lt_100": 126515}
    info["this_campaign_all"] = {"nom_ref": tot["all"]["nom"][0], "nom_noMT": tot["all"]["nom"][1]}
    info["coverage_identical_to_2026_11_18_all_samples"] = all(v["same_coverage_as_2026_11_18"] for v in per_sample.values())
    out = CAMPAIGN / "plots" / "verification"
    out.mkdir(parents=True, exist_ok=True)
    (out / "nomt_verification.txt").write_text("\n".join(lines) + f"\n\n{len(lines)} lines, {len(failures)} failure(s)\n")
    (out / "nomt_verification.json").write_text(json.dumps(
        {"failures": failures, "n_checks": sum(1 for x in lines if x.startswith("[P") or x.startswith("[F")),
         "per_sample": per_sample, "info": info, "result_files": new_files}, indent=1, default=str))
    print(json.dumps(info, indent=1, default=str))
    print(f"{len(failures)} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
