#!/usr/bin/env python3
"""Correctness checks for the run3_2024_1l_nomt_diagnostics smoke test.

Inputs: the new smoke results (``--new``; pipelines susy_1l_cr and
susy_1l_cr_noMT, SaveCols ``smoke_events`` with run/lumi/event/MT) and the
2026-11-18 smoke results on the same samples and entry ranges (``--old``;
pipeline susy_1l_cr of run3_2024_cr_diagnostics_smoke).

Checks (PASS/FAIL; exit status 1 if any fails):
  processing   both pipelines present; processed >= requested; same files and
               entry ranges as the 2026-11-18 smoke test; every processed
               event seen by both diagnostics
  histograms   every expected histogram written and readable in both pipelines
  repro        reference pipeline identical to the 2026-11-18 susy_1l_cr
               (all CRD_* and nominal histograms bin-by-bin incl. flow,
               cutflow / N-1 / one-cut, selected run/lumi/event)
  selection    the two pipelines differ only by mt_lt_100 (cut lists,
               one-cut counts, cutflow up to mt_lt_100)
  subset       event level: ref ids subset of noMT ids; noMT-only events have
               MT >= 100, ref events MT < 100; N(noMT nom) = N-1(mt_lt_100)
  stages       per stage N(noMT) >= N(ref)
  occupancy    cell-by-cell CRD_JetEtaPhi (both jet sets, all stages) and
               CRD_JetEtaPhiVetoHit: noMT >= ref
  mt_hist      noMT MT histogram below 100 GeV == ref MT histogram; ref has
               nothing at >= 100 GeV
  jvm_flags    per-jet veto-map / bad-jet flags reproduce the event decisions
  post_veto    no veto-candidate jet in a vetoed cell at nom / bjvN1
  identities   stage counts = SelectOnColumns cutflow / N-1, removed = N-1 -
               nom, pre consistent, CRD_JetN[nom] == nominal JetN
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import correctionlib
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from analyzer.core.results import loadResults  # noqa: E402
from analyzer.modules.diagnostics.cr_detector_diagnostics import STAGES  # noqa: E402

DATASET = "data_JetMET_2024"
REF, NOMT, REMOVED = "susy_1l_cr", "susy_1l_cr_noMT", "mt_lt_100"
NOMINAL = ["MT", "LeptonPt", "PFMET", "JetHT", "JetN", "BJetN", "HTMiss", "SearchBinYield"]
CRD = [
    "CRD_JetEtaPhi", "CRD_JetEtaPhiVetoHit", "CRD_NVetoHitJets", "CRD_JetN", "CRD_BadJetPt",
    "CRD_BadJetEta", "CRD_BadJetDPhiHTMiss", "CRD_NBadJets", "CRD_METRatio", "CRD_METRatioInvalid",
    "CRD_METMagnitude", "CRD_TrigEff", "CRD_HLTAvailable", "CRD_Consistency",
]

failures: list[str] = []
report: dict = {"checks": []}


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    report["checks"].append({"check": name, "ok": bool(ok), "detail": str(detail)})
    if not ok:
        failures.append(name)


def load(directory):
    files = sorted(glob.glob(str(Path(directory) / "*.result")))
    if not files:
        sys.exit(f"no .result files in {directory}")
    return loadResults(files)


def h(pipe, name):
    return pipe[name].histogram


def central(hh):
    return hh[{"variation": "central"}] if "variation" in hh.axes.name else hh


def fsum(hh):
    return float(hh.values(flow=True).sum())


def same_hist(a, b):
    return a.axes == b.axes and np.array_equal(a.values(flow=True), b.values(flow=True))


def ids(pipe):
    d = pipe["smoke_events"].data
    return np.asarray(d["run"]), np.asarray(d["lumi"]), np.asarray(d["event"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--max-events", type=int, required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    new, old = load(args.new), load(args.old)
    samples = sorted(new[DATASET].results)
    check("processing:samples", samples == sorted(old[DATASET].results) and len(samples) == 2, samples)
    vm_cache = {}
    totals = {p: {st: 0.0 for st in STAGES} for p in (REF, NOMT)}
    totals["n1_mt"] = 0

    for s in samples:
        sn, so = new[DATASET][s], old[DATASET][s]
        pipes = sn["pipelines"]
        want = min(args.max_events, sn.metadata["n_events"])
        done = sn["_provenance"].chunked_events
        check(f"processing:{s}:pipelines", set(pipes.results) == {REF, NOMT}, sorted(pipes.results))
        check(f"processing:{s}:events", done >= want and done == so["_provenance"].chunked_events,
              f"processed {done} (2026-11-18 smoke {so['_provenance'].chunked_events}), requested >= {want}")
        fn = {k: sorted(v.chunks or []) for k, v in sn["_provenance"].file_set.files.items()}
        fo = {k: sorted(v.chunks or []) for k, v in so["_provenance"].file_set.files.items()}
        check(f"processing:{s}:same files/ranges as 2026-11-18 smoke", fn == fo, f"{len(fn)} files")

        r, n, o = pipes[REF], pipes[NOMT], so["pipelines"][REF]
        fr, fnm = r["selection"], n["selection"]
        for p, pipe in ((REF, r), (NOMT, n)):
            missing = [x for x in CRD + NOMINAL if x not in pipe.results]
            check(f"histograms:{s}:{p}:all present and readable", not missing
                  and all(h(pipe, x).ndim >= 1 for x in CRD + NOMINAL), f"missing {missing}")
            cons = h(pipe, "CRD_Consistency")
            check(f"processing:{s}:{p}:diagnostic saw every event",
                  int(cons["events"]) == done == int(pipe["selection"].cutflow["initial"]),
                  f"{int(cons['events'])} / {done}")

        # ---- reference reproduces the 2026-11-18 smoke test -------------
        bad = [x for x in CRD + NOMINAL if not same_hist(h(r, x), h(o, x))]
        check(f"repro:{s}:all {len(CRD + NOMINAL)} histograms bin-by-bin", not bad, f"differ: {bad}")
        fo_ = o["selection"]
        for attr in ("cuts", "cutflow", "n_minus_one", "one_cut"):
            va, vb = getattr(fr, attr), getattr(fo_, attr)
            if isinstance(va, dict):
                va, vb = ({k: int(v) for k, v in x.items()} for x in (va, vb))
            check(f"repro:{s}:cutflow.{attr}", va == vb, va if attr == "cutflow" else "")
        ro, rr = ids(o), ids(r)
        check(f"repro:{s}:selected events identical",
              set(zip(*[x.tolist() for x in ro])) == set(zip(*[x.tolist() for x in rr])), f"{len(rr[0])} events")

        # ---- selections differ only by mt_lt_100 -------------------------
        check(f"selection:{s}:cut lists", [c for c in fr.cuts if c != REMOVED] == list(fnm.cuts)
              and REMOVED in fr.cuts and REMOVED not in fnm.cuts, list(fnm.cuts))
        check(f"selection:{s}:one-cut counts identical",
              all(int(fr.one_cut[c]) == int(fnm.one_cut[c]) for c in fnm.cuts))
        before = fr.cuts[: list(fr.cuts).index(REMOVED)]
        check(f"selection:{s}:cutflow identical before {REMOVED}",
              all(int(fr.cutflow[c]) == int(fnm.cutflow[c]) for c in ["initial", *before]))

        # ---- event-level subset ------------------------------------------
        rid = list(zip(*[x.tolist() for x in rr]))
        nn = ids(n)
        nid = list(zip(*[x.tolist() for x in nn]))
        mt_r = np.asarray(r["smoke_events"].data["MT"], dtype=float)
        mt_n = np.asarray(n["smoke_events"].data["MT"], dtype=float)
        check(f"subset:{s}:no duplicate ids", len(set(rid)) == len(rid) and len(set(nid)) == len(nid))
        check(f"subset:{s}:ref subset of noMT", set(rid) <= set(nid), f"ref {len(rid)}, noMT {len(nid)}")
        only = np.array([x not in set(rid) for x in nid], dtype=bool)
        check(f"subset:{s}:ref events MT < 100", bool(np.all(mt_r < 100)), f"max {mt_r.max() if len(mt_r) else 'n/a'}")
        check(f"subset:{s}:noMT-only events MT >= 100", bool(np.all(mt_n[only] >= 100)),
              f"{only.sum()} events, min MT {mt_n[only].min() if only.any() else 'n/a'}")
        n1 = int(fr.n_minus_one[REMOVED])
        last_n = int(fnm.cutflow[fnm.cuts[-1]])
        check(f"subset:{s}:N(noMT nom) == N-1(mt_lt_100) of ref", len(nid) == last_n == n1,
              f"saved {len(nid)}, noMT cutflow {last_n}, ref N-1 {n1}")
        totals["n1_mt"] += n1

        # ---- stages and occupancy ----------------------------------------
        jr, jn = h(r, "CRD_JetN"), h(n, "CRD_JetN")
        for st in STAGES:
            a, b = fsum(jr[st, :]), fsum(jn[st, :])
            totals[REF][st] += a
            totals[NOMT][st] += b
            check(f"stages:{s}:{st} N(noMT) >= N(ref)", b >= a, f"{b:.0f} >= {a:.0f}")
        er, en = h(r, "CRD_JetEtaPhi"), h(n, "CRD_JetEtaPhi")
        for st in STAGES:
            for js in ("vetoCandidate", "htmissJet"):
                a, b = er[st, js, :, :].values(flow=True), en[st, js, :, :].values(flow=True)
                check(f"occupancy:{s}:{st}:{js} cell-by-cell noMT >= ref", bool(np.all(b >= a)),
                      f"jets {b.sum():.0f} >= {a.sum():.0f}; cells violating {(b < a).sum()}")
            a = h(r, "CRD_JetEtaPhiVetoHit")[st, :, :].values(flow=True)
            b = h(n, "CRD_JetEtaPhiVetoHit")[st, :, :].values(flow=True)
            check(f"occupancy:{s}:{st}:vetoHit cell-by-cell noMT >= ref", bool(np.all(b >= a)))

        # ---- MT histogram --------------------------------------------------
        mr, mn = central(h(r, "MT")), central(h(n, "MT"))
        edges = mr.axes[0].edges
        k = int(np.searchsorted(edges, 100.0))
        check(f"mt_hist:{s}:edge at 100", np.isclose(edges[k], 100.0))
        vr, vn = mr.values(flow=True), mn.values(flow=True)  # [under, bins..., over]
        check(f"mt_hist:{s}:noMT[0,100) == ref", np.array_equal(vr[: k + 1], vn[: k + 1]),
              f"ref {vr.sum():.0f}, noMT {vn.sum():.0f}, noMT >= 100: {vn[k + 1:].sum():.0f}")
        check(f"mt_hist:{s}:ref empty at >= 100", float(vr[k + 1:].sum()) == 0)
        check(f"mt_hist:{s}:noMT >= 100 == noMT-only events", float(vn[k + 1:].sum()) == only.sum())

        # ---- veto flags, post-veto maps, identities (both pipelines) ------
        info = sn.metadata["era"]["jet_veto_map"]
        key = (info["file"], info["name"])
        if key not in vm_cache:
            vm_cache[key] = correctionlib.CorrectionSet.from_file(info["file"])[info["name"]]
        corr = vm_cache[key]
        ee, pp = np.meshgrid(er.axes["eta"].centers, er.axes["phi"].centers, indexing="ij")
        vetoed = corr.evaluate("jetvetomap", ee.ravel(), pp.ravel()).reshape(ee.shape) != 0
        for p, pipe in ((REF, r), (NOMT, n)):
            cons = h(pipe, "CRD_Consistency")
            check(f"jvm_flags:{s}:{p}:jvm mismatch == 0", int(cons["jvm_flag_mismatch"]) == 0)
            check(f"jvm_flags:{s}:{p}:bjv mismatch == 0", int(cons["bjv_flag_mismatch"]) == 0)
            nhit = h(pipe, "CRD_NVetoHitJets")
            check(f"jvm_flags:{s}:{p}:jvmRemoved events all have >= 1 hit", nhit["jvmRemoved", 0] == 0)
            check(f"jvm_flags:{s}:{p}:nom events have 0 hits",
                  float(nhit["nom", :].values(flow=True)[2:].sum()) == 0)
            hm, hit = h(pipe, "CRD_JetEtaPhi"), h(pipe, "CRD_JetEtaPhiVetoHit")
            for st in ("nom", "bjvN1"):
                cand = hm[st, "vetoCandidate", :, :].values()
                check(f"post_veto:{s}:{p}:{st} candidates in vetoed cells == 0",
                      float(cand[vetoed].sum()) == 0, f"of {cand.sum():.0f}")
                check(f"post_veto:{s}:{p}:{st} veto-hit jets == 0", fsum(hit[st, :, :]) == 0)
            rem = hit["jvmRemoved", :, :].values()
            check(f"post_veto:{s}:{p}:veto-hit jets only in vetoed cells", float(rem[~vetoed].sum()) == 0,
                  f"{rem.sum():.0f} jets")
            flow = pipe["selection"]
            jj = h(pipe, "CRD_JetN")
            sn_ = {st: fsum(jj[st, :]) for st in STAGES}
            exp = {"nom": int(flow.cutflow[flow.cuts[-1]]),
                   "jvmN1": int(flow.n_minus_one["jet_veto_map"]),
                   "bjvN1": int(flow.n_minus_one["bad_jet_veto"])}
            exp["jvmRemoved"] = exp["jvmN1"] - exp["nom"]
            exp["bjvRemoved"] = exp["bjvN1"] - exp["nom"]
            for st, val in exp.items():
                check(f"identities:{s}:{p}:{st}", sn_[st] == val, f"{sn_[st]:.0f} vs SelectionFlow {val}")
            both = sn_["pre"] - sn_["jvmN1"] - sn_["bjvN1"] + sn_["nom"]
            check(f"identities:{s}:{p}:pre consistent",
                  both >= 0 and sn_["pre"] >= max(sn_["jvmN1"], sn_["bjvN1"]), f"pre {sn_['pre']:.0f}")
            check(f"identities:{s}:{p}:CRD_JetN[nom] == nominal JetN",
                  np.array_equal(jj["nom", :].values(flow=True), central(h(pipe, "JetN")).values(flow=True)))

    check("subset:total N(noMT nom) == sum N-1(mt_lt_100)", totals[NOMT]["nom"] == totals["n1_mt"],
          f"{totals[NOMT]['nom']:.0f} vs {totals['n1_mt']}")
    report["totals"] = totals
    report["failures"] = failures
    Path(args.report).write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(totals, indent=1))
    print(f"\n{len(report['checks'])} checks, {len(failures)} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
