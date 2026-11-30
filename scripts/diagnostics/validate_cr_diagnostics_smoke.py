#!/usr/bin/env python3
"""Correctness checks for the run3_2024_cr_diagnostics smoke test.

Inputs: the smoke-config results (``--diag``; pipelines susy_1l_cr,
qcd_cr_ldp, susy_0l_check, with SaveCols ``smoke_events``) and the unmodified
production 1LCR_data.yaml results on the same samples/events (``--prod1l``).

Checks (each prints PASS/FAIL; exit status 1 if any fails):
  processing    both pipelines present for every sample; processed events
                equal the requested events; diag and prod1l processed the
                same files and entry ranges
  repro_1l      1L nominal histograms and cutflow (cutflow, N-1, one-cut)
                identical to the production configuration
  qcd_partition inverted-dphi and nominal-dphi selected events disjoint
                (run, lumi, event) and together equal the N-1 count without
                the dphi cut; all other cuts identical
  jvm_flags     per-jet veto-map flags reproduce the event-level decision
                (built-in mismatch counters are zero) and so does the bad-jet
                flag; event counts per stage consistent with hit counts
  post_veto     no veto-candidate jet in a vetoed cell at stages nom / bjvN1;
                every veto-hit jet lies in a vetoed cell
  nminus1       stage counts equal the SelectOnColumns cutflow / N-1 counts
                (independent code path) and nominal JetN histogram
  met_ratio     PF/Calo and Puppi/Calo histograms equal an independent
                re-histogramming of the saved per-event MET values
                (orientation, edges, overflow, invalid denominators)
  mindphi_kin   the shared minDelta-phi / correlation identities
                (cr_mindphi_kinematic_checks.run_checks), plus: nominal
                CRD_MinDPhi equals the min of the saved production
                DeltaPhiHTMissJet1-4 values bin by bin, and each correlation
                histogram equals an independent 2D re-histogramming of the
                saved HT / HTmiss / MET values, flow bins included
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
from analyzer.modules.diagnostics.cr_detector_diagnostics import (  # noqa: E402
    KIN_EDGES,
    MAGNITUDE_EDGES,
    MINDPHI_EDGES,
    RATIO_EDGES,
    STAGES,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cr_mindphi_kinematic_checks import MINDPHI_RANGE, fold_phi_edges, run_checks  # noqa: E402

DATASET = "data_JetMET_2024"
NOMINAL_1L_HISTS = ["MT", "LeptonPt", "PFMET", "JetHT", "JetN", "BJetN", "HTMiss", "SearchBinYield"]

failures: list[str] = []
report: dict = {}


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: {detail}")
    report.setdefault(name.split(":")[0], []).append({"check": name, "ok": bool(ok), "detail": str(detail)})
    if not ok:
        failures.append(name)


def load(directory):
    files = sorted(glob.glob(str(Path(directory) / "*.result")))
    if not files:
        sys.exit(f"no .result files in {directory}")
    return loadResults(files)


def h(pipe, name):
    return pipe[name].histogram


def flow_sum(hh):
    return float(hh.values(flow=True).sum())


def saved(pipe):
    return {k: np.asarray(v) for k, v in pipe["smoke_events"].data.items()}


def central(hh):
    """Nominal histogram without its variation axis (empty if no entries)."""
    if "central" in list(hh.axes["variation"]):
        return hh[{"variation": "central"}]
    out = hh.project(*[a.name for a in hh.axes if a.name != "variation"])
    out.reset()
    return out


def flow_hist(edges, *values):
    """Independent N-dim histogram with under/overflow, via searchsorted."""
    out = np.zeros([len(edges) + 1] * len(values))
    idx = tuple(np.searchsorted(edges, np.asarray(v, dtype=float), side="right") for v in values)
    np.add.at(out, idx, 1)
    return out


# saved-column name of each CRD_METvsHTMiss / CRD_METvsHT MET definition
SAVED_MET = {"PuppiMET_Type1": "PuppiMET", "PuppiMET_NanoAOD": "PuppiMET_nano",
             "PFMET": "PFMET", "CaloMET": "CaloMET"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag", required=True)
    ap.add_argument("--prod1l", required=True)
    ap.add_argument("--max-events", type=int, required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    diag, prod = load(args.diag), load(args.prod1l)
    samples = sorted(diag[DATASET].results)
    check("processing:samples", samples == sorted(prod[DATASET].results), samples)

    vm_cache = {}
    totals = {}
    for s in samples:
        sd, sp = diag[DATASET][s], prod[DATASET][s]
        want = min(args.max_events, sd.metadata["n_events"])
        pipes = sd["pipelines"]
        for p in ("susy_1l_cr", "qcd_cr_ldp", "susy_0l_check"):
            check(f"processing:{s}:{p} present", p in pipes.results)
        # --max-sample-events rounds up to whole chunks, so require at least the
        # requested events and exactly the events of the production run.
        done = sd["_provenance"].chunked_events
        done_prod = sp["_provenance"].chunked_events
        check(f"processing:{s}:events", done >= want and done == done_prod,
              f"processed {done} (prod1l {done_prod}), requested >= {want}")
        fd = {k: sorted(v.chunks or []) for k, v in sd["_provenance"].file_set.files.items()}
        fp = {k: sorted(v.chunks or []) for k, v in sp["_provenance"].file_set.files.items()}
        check(f"processing:{s}:same files/ranges as prod1l", fd == fp, f"{len(fd)} files")

        # ---- 1L reproduction -------------------------------------------
        d1, p1 = pipes["susy_1l_cr"], sp["pipelines"]["susy_1l_cr"]
        for name in NOMINAL_1L_HISTS:
            a, b = h(d1, name), h(p1, name)
            same = a.axes == b.axes and np.array_equal(a.values(flow=True), b.values(flow=True))
            check(f"repro_1l:{s}:{name}", same, f"sum {flow_sum(a):.0f} vs {flow_sum(b):.0f}")
        fa, fb = d1["selection"], p1["selection"]
        for attr in ("cuts", "cutflow", "n_minus_one", "one_cut"):
            va, vb = getattr(fa, attr), getattr(fb, attr)
            if isinstance(va, dict):
                va = {k: int(v) for k, v in va.items()}
                vb = {k: int(v) for k, v in vb.items()}
            check(f"repro_1l:{s}:cutflow.{attr}", va == vb, va if attr == "cutflow" else "")

        # ---- QCD partition ---------------------------------------------
        q, z = pipes["qcd_cr_ldp"], pipes["susy_0l_check"]
        sq, sz = saved(q), saved(z)
        ids_q = set(zip(sq["run"].tolist(), sq["lumi"].tolist(), sq["event"].tolist()))
        ids_z = set(zip(sz["run"].tolist(), sz["lumi"].tolist(), sz["event"].tolist()))
        nq, nz = len(sq["event"]), len(sz["event"])
        fq, fz = q["selection"], z["selection"]
        n1_q = int(fq.n_minus_one["htmiss_dphi_inverted"])
        n1_z = int(fz.n_minus_one["htmiss_dphi"])
        check(f"qcd_partition:{s}:disjoint", not (ids_q & ids_z), f"overlap {len(ids_q & ids_z)}")
        check(f"qcd_partition:{s}:no duplicate ids", len(ids_q) == nq and len(ids_z) == nz)
        check(
            f"qcd_partition:{s}:sum",
            nq + nz == n1_q == n1_z,
            f"inverted {nq} + nominal {nz} = {nq + nz}; N-1(inverted) {n1_q}; N-1(nominal) {n1_z}",
        )
        cq = [c for c in fq.cuts if c != "htmiss_dphi_inverted"]
        cz = [c for c in fz.cuts if c != "htmiss_dphi"]
        check(f"qcd_partition:{s}:other cuts identical", cq == cz and all(
            int(fq.one_cut[c]) == int(fz.one_cut[c]) for c in cq), cq)
        totals.setdefault("qcd_nom", 0)
        totals["qcd_nom"] += nq
        totals.setdefault("zero_lepton_nom", 0)
        totals["zero_lepton_nom"] += nz

        for p in ("susy_1l_cr", "qcd_cr_ldp"):
            pipe = pipes[p]
            flow = pipe["selection"]
            n_events = int(flow.cutflow["initial"])
            # ---- per-jet veto flags ------------------------------------
            cons = h(pipe, "CRD_Consistency")
            check(f"jvm_flags:{s}:{p}:events counted", int(cons["events"]) == n_events,
                  f"{int(cons['events'])} vs {n_events}")
            check(f"jvm_flags:{s}:{p}:jvm mismatch == 0", int(cons["jvm_flag_mismatch"]) == 0,
                  int(cons["jvm_flag_mismatch"]))
            check(f"jvm_flags:{s}:{p}:bjv mismatch == 0", int(cons["bjv_flag_mismatch"]) == 0,
                  int(cons["bjv_flag_mismatch"]))
            nhit = h(pipe, "CRD_NVetoHitJets")
            check(f"jvm_flags:{s}:{p}:jvmRemoved has >=1 hit", nhit["jvmRemoved", 0] == 0,
                  f"events with 0 hits in jvmRemoved: {nhit['jvmRemoved', 0]}")
            check(f"jvm_flags:{s}:{p}:nom has 0 hits",
                  float(nhit["nom", :].values(flow=True)[2:].sum()) == 0)

            # ---- post-veto maps ----------------------------------------
            info = sd.metadata["era"]["jet_veto_map"]
            key = (info["file"], info["name"])
            if key not in vm_cache:
                vm_cache[key] = correctionlib.CorrectionSet.from_file(info["file"])[info["name"]]
            corr = vm_cache[key]
            hm = h(pipe, "CRD_JetEtaPhi")
            eta_c, phi_c = hm.axes["eta"].centers, hm.axes["phi"].centers
            ee, pp = np.meshgrid(eta_c, phi_c, indexing="ij")
            vetoed = corr.evaluate("jetvetomap", ee.ravel(), pp.ravel()).reshape(ee.shape) != 0
            for stage in ("nom", "bjvN1"):
                cand = hm[stage, "vetoCandidate", :, :].values()
                check(f"post_veto:{s}:{p}:{stage} candidates in vetoed cells == 0",
                      float(cand[vetoed].sum()) == 0, f"{cand[vetoed].sum():.0f} of {cand.sum():.0f}")
            hit = h(pipe, "CRD_JetEtaPhiVetoHit")
            for stage in ("nom", "bjvN1"):
                check(f"post_veto:{s}:{p}:{stage} veto-hit jets == 0",
                      flow_sum(hit[stage, :, :]) == 0)
            rem, eta_flow = fold_phi_edges(hit["jvmRemoved", :, :].values(flow=True))
            check(f"post_veto:{s}:{p}:offending jets only in vetoed cells (phi flow folded into edge cells)",
                  float(rem[~vetoed].sum()) == 0 and eta_flow == 0,
                  f"{rem.sum():.0f} offending jets, outside vetoed cells {rem[~vetoed].sum():.0f}")
            pre_c = hm["jvmN1", "vetoCandidate", :, :].values()
            report.setdefault("info", {})[f"{s}:{p}:jvmN1 candidates in vetoed cells"] = float(pre_c[vetoed].sum())

            # ---- N-1 stage counts --------------------------------------
            jn = h(pipe, "CRD_JetN")
            stage_n = {st: flow_sum(jn[st, :]) for st in STAGES}
            last = flow.cuts[-1]
            expect = {
                "nom": int(flow.cutflow[last]),
                "jvmN1": int(flow.n_minus_one["jet_veto_map"]),
                "bjvN1": int(flow.n_minus_one["bad_jet_veto"]),
            }
            expect["jvmRemoved"] = expect["jvmN1"] - expect["nom"]
            expect["bjvRemoved"] = expect["bjvN1"] - expect["nom"]
            for st, val in expect.items():
                check(f"nminus1:{s}:{p}:{st}", stage_n[st] == val, f"{stage_n[st]:.0f} vs SelectionFlow {val}")
            both_fail = stage_n["pre"] - stage_n["jvmN1"] - stage_n["bjvN1"] + stage_n["nom"]
            check(f"nminus1:{s}:{p}:pre consistent", both_fail >= 0 and stage_n["pre"] >= max(stage_n["jvmN1"], stage_n["bjvN1"]),
                  f"pre {stage_n['pre']:.0f}, failing both {both_fail:.0f}")
            nominal_jetn = h(pipe, "JetN")
            nom_vals = nominal_jetn[{"variation": "central"}].values(flow=True) if stage_n["nom"] else None
            if nom_vals is not None:
                check(f"nminus1:{s}:{p}:CRD_JetN[nom] == nominal JetN",
                      np.array_equal(jn["nom", :].values(flow=True), nom_vals))
            totals.setdefault(f"{p}:stages", {st: 0 for st in STAGES})
            for st in STAGES:
                totals[f"{p}:stages"][st] += stage_n[st]

            # ---- MET ratios --------------------------------------------
            ev = saved(pipe)
            hr, hinv, hmag = h(pipe, "CRD_METRatio"), h(pipe, "CRD_METRatioInvalid"), h(pipe, "CRD_METMagnitude")
            check(f"met_ratio:{s}:{p}:edges", np.allclose(hr.axes["value"].edges, RATIO_EDGES)
                  and np.isclose(RATIO_EDGES, 5.0).any() and RATIO_EDGES[0] == 0 and RATIO_EDGES[-1] == 50)
            calo = ev["CaloMET"].astype(float)
            for rname, num in (("PFMET_over_CaloMET", "PFMET"), ("PuppiMET_over_CaloMET", "PuppiMET")):
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = np.where(calo > 0, ev[num] / calo, np.nan)
                good = np.isfinite(r)
                ref = np.zeros(len(RATIO_EDGES) + 1)
                idx = np.searchsorted(RATIO_EDGES, r[good], side="right")  # 0 underflow, len overflow
                np.add.at(ref, idx, 1)
                got = hr[rname, "nom", :].values(flow=True)
                check(f"met_ratio:{s}:{p}:{rname} bin-by-bin", np.array_equal(got, ref),
                      f"n={good.sum()}, overflow={got[-1]:.0f}, underflow={got[0]:.0f}")
                n_inv = float(hinv[rname, "nom"]) if "nom" in hinv.axes["stage"] else 0.0
                check(f"met_ratio:{s}:{p}:{rname} invalid denominators", n_inv == float((~good).sum()),
                      f"{n_inv:.0f}")
                check(f"met_ratio:{s}:{p}:{rname} total", got.sum() + n_inv == len(calo) == stage_n["nom"])
                if good.any() and not np.allclose(r[good], 1.0 / r[good]):
                    inv = np.zeros(len(RATIO_EDGES) + 1)
                    np.add.at(inv, np.searchsorted(RATIO_EDGES, 1.0 / r[good], side="right"), 1)
                    check(f"met_ratio:{s}:{p}:{rname} not inverted", not np.array_equal(got, inv))
            for pname, other in (("PFMET_vs_CaloMET", "PFMET"), ("PuppiMET_vs_CaloMET", "PuppiMET")):
                got2 = hmag[pname, "nom", :, :].values()
                # identical within the visible range [0, 2000) on both axes
                inrange = (calo < 2000) & (ev[other] < 2000)
                check(f"met_ratio:{s}:{p}:{pname} 2D in-range",
                      got2.sum() == inrange.sum() and np.array_equal(
                          got2, np.histogram2d(calo[inrange], ev[other][inrange],
                                               bins=[MAGNITUDE_EDGES, MAGNITUDE_EDGES])[0]))

            # ---- minDelta-phi and kinematic correlations ---------------
            label = f"mindphi_kin:{s}:{p}"
            nominal = {x: central(h(pipe, x)) for x in ("HTMiss", "JetHT", "PFMET") if x in pipe.results}
            run_checks(check, label, lambda name: h(pipe, name), stage_n, p, nominal)
            md = np.fmin.reduce(np.stack([ev[f"dphi{i}"].astype(float) for i in range(1, 5)]), axis=0)
            got = h(pipe, "CRD_MinDPhi")["nom", :].values(flow=True)
            check(f"{label}: CRD_MinDPhi[nom] == min of saved DeltaPhiHTMissJet1-4",
                  np.array_equal(got, flow_hist(MINDPHI_EDGES, md)), f"{len(md)} events")
            lo, hi = MINDPHI_RANGE[p]
            if len(md):
                check(f"{label}: saved minDelta-phi within ({lo}, {hi}]",
                      bool(np.all((md > lo) & (md <= hi))), f"range [{md.min():.4f}, {md.max():.4f}]")
                report.setdefault("info", {})[f"{s}:{p}:nom minDelta-phi == 0.50 exactly"] = int(np.sum(md == 0.5))
            for met, col in SAVED_MET.items():
                for name, x in (("CRD_METvsHTMiss", "HTMiss"), ("CRD_METvsHT", "HT")):
                    got = h(pipe, name)[met, :, :].values(flow=True)
                    check(f"{label}: {name}[{met}] == 2D re-histogram of saved {x}, {col}",
                          np.array_equal(got, flow_hist(KIN_EDGES, ev[x], ev[col])),
                          f"outside [0, 1500): {got.sum() - got[1:-1, 1:-1].sum():.0f}")
            got = h(pipe, "CRD_HTMissVsHT").values(flow=True)
            check(f"{label}: CRD_HTMissVsHT == 2D re-histogram of saved HT, HTMiss",
                  np.array_equal(got, flow_hist(KIN_EDGES, ev["HT"], ev["HTMiss"])))

    report["totals"] = totals
    report["failures"] = failures
    Path(args.report).write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(totals, indent=1))
    print(f"\n{len(failures)} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
