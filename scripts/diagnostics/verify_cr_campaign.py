#!/usr/bin/env python3
"""Verify the Run-3 2024 CR diagnostic campaign and export merged histograms.

Loads every .result file of the campaign (main run + patch rounds) together;
``loadResults`` raises on overlapping provenance, so a successful load proves
that no chunk was counted twice.  Then checks, per sample and per pipeline:

* processed events vs n_events; partially processed files and the exact
  unprocessed entry ranges;
* expected pipelines and histograms present;
* built-in consistency counters: events seen by the diagnostic == processed
  events (every processed chunk was histogrammed), per-jet veto-map and
  bad-jet flags reproduce the event-level selections (0 mismatches);
* stage identities: N(nom) = final cutflow, N(jvmN1) / N(bjvN1) = the
  SelectOnColumns N-1 counts, N(jvmRemoved) = N(jvmN1) - N(nom),
  N(bjvRemoved) = N(bjvN1) - N(nom), pre >= N-1 stages; CRD_JetN[nom] ==
  nominal JetN histogram;
* veto-map occupancy: no veto-candidate jet in a vetoed cell and no veto-hit
  jet at nom / bjvN1 / bjvRemoved; all veto-hit jets in vetoed cells;
* MET ratios: no underflow; ratio entries (incl. overflow) + invalid
  denominators == stage event count;
* minDelta-phi and kinematic correlations (cr_mindphi_kinematic_checks.py):
  consistency counters, sums over minDelta-phi == inclusive maps, one
  minimum-Delta-phi jet per event, CR-specific minDelta-phi range,
  N-1 == nominal + removed, correlation totals (incl. flow) == N(nom) and
  projections == nominal HTMiss / JetHT (/ PFMET) histograms.

Writes <out>/verification.json, verification.txt and merged_histograms.pkl
({"all"|era: {pipeline: {hist: hist.Hist}}} plus cutflows, lumi,
completeness), <out> defaulting to <campaign>/plots.  Histograms are merged
per era and combined only (no per-sample copies).  Exit 1 if any check fails.

Results written before 2026-11-29 lack the minDelta-phi / correlation
histograms: verify those campaigns with the script version in their
provenance.  Smoke test: --results <dir> --expect-samples N --no-lumi
--out <dir>.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import correctionlib
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyzer.core.results import loadResults  # noqa: E402
from analyzer.utils.intervals import overlappingPairs  # noqa: E402
from cr_diagnostics_common import CAMPAIGN, DATASET, ERAS, PIPELINES, STAGES, era_of  # noqa: E402
from cr_mindphi_kinematic_checks import NEW_HISTS, fold_phi_edges, run_checks  # noqa: E402

CRD = [
    "CRD_JetEtaPhi", "CRD_JetEtaPhiVetoHit", "CRD_NVetoHitJets", "CRD_JetN", "CRD_BadJetPt",
    "CRD_BadJetEta", "CRD_BadJetDPhiHTMiss", "CRD_NBadJets", "CRD_METRatio", "CRD_METRatioInvalid",
    "CRD_METMagnitude", "CRD_TrigEff", "CRD_HLTAvailable", "CRD_Consistency", *NEW_HISTS,
]
NOMINAL = {
    "susy_1l_cr": ["MT", "LeptonPt", "PFMET", "JetHT", "JetN", "BJetN", "HTMiss", "SearchBinYield"],
    "qcd_cr_ldp": ["JetHT", "JetN", "BJetN", "HTMiss", "SearchBinYield"],
    "susy_1l_cr_noMT": ["MT", "LeptonPt", "PFMET", "JetHT", "JetN", "BJetN", "HTMiss", "SearchBinYield"],
}

lines: list[str] = []
failures: list[str] = []


def check(name, ok, detail=""):
    msg = f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail != "" else "")
    lines.append(msg)
    if not ok:
        failures.append(name)
        print(msg)


def uncovered(nevents, chunks):
    gaps, pos = [], 0
    for a, b in sorted(chunks or []):
        if a > pos:
            gaps.append([pos, a])
        pos = max(pos, b)
    if nevents is not None and pos < nevents:
        gaps.append([pos, nevents])
    return gaps


def per_era_lumi():
    """Effective / certified luminosity per era from the luminosity/ products."""
    L = CAMPAIGN / "luminosity"
    run_era = {}
    for path in (L / "das_cache").glob("filelumis__*.json"):
        era = path.name.split("__")[2][len("Run2024")]
        for runs in json.loads(path.read_text()).values():
            for run in runs:
                run_era[int(run)] = era
    rec = {}
    for line in (L / "brilcalc_byls_golden_full.csv").open():
        if line.startswith("#") or not line.strip():
            continue
        f = line.strip().split(",")
        rec[(int(f[0].split(":")[0]), int(f[1].split(":")[0]))] = float(f[6])
    eff, cert = defaultdict(float), defaultdict(float)
    for r in csv.DictReader((L / "lumisection_weights.csv").open()):
        key = (int(r["run"]), int(r["lumi"]))
        era = run_era[key[0]]
        eff[era] += float(r["event_fraction_weight"]) * rec.get(key, 0.0)
        cert[era] += rec.get(key, 0.0)
    total = json.loads((L / "luminosity.json").read_text())
    return {
        "effective": total["L_effective_fb"],
        "certified_C_to_I": total["L_golden_C_to_I_fb"],
        "union": total["L_union_fb"],
        "per_era": dict(sorted(eff.items())),
        "per_era_in_datasets": dict(sorted(cert.items())),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", nargs="+", type=Path,
                    help="result directories (default: every directory in <campaign>/results)")
    ap.add_argument("--expect-samples", type=int, default=16)
    ap.add_argument("--no-lumi", action="store_true",
                    help="no luminosity products (smoke test): figures carry no luminosity")
    ap.add_argument("--out", type=Path, default=CAMPAIGN / "plots")
    args = ap.parse_args()

    dirs = args.results or sorted(p for p in (CAMPAIGN / "results").iterdir() if p.is_dir())
    files = sorted(f for d in dirs for f in glob.glob(str(d / "*.result")))
    res = loadResults(files)  # raises ResultIntegrityError on overlapping chunks
    check("load: all result files load together without overlapping chunks", True,
          f"{len(files)} files from {[d.name for d in dirs]}")

    samples = sorted(res[DATASET].results)
    check(f"samples: {args.expect_samples} samples", len(samples) == args.expect_samples, len(samples))
    eras = [e for e in ERAS if any(era_of(s) == e for s in samples)]
    vm = {}
    merged = {"all": defaultdict(dict), **{e: defaultdict(dict) for e in eras}}
    flows = {"all": {}, **{e: {} for e in eras}}
    processed = {"all": [0, 0], **{e: [0, 0] for e in eras}}
    partial_files = []
    per_sample = {}
    veto_map_payloads = set()

    for s in samples:
        sd = res[DATASET][s]
        era = era_of(s)
        info = sd.metadata["era"]["jet_veto_map"]
        veto_map_payloads.add((info["file"], info["name"]))
        done, want = int(sd["_provenance"].chunked_events), int(sd.metadata["n_events"])
        for key in ("all", era):
            processed[key][0] += done
            processed[key][1] += want
        # Entry ranges per logical file, united over replica URLs (redirector
        # patch rounds record the same file under a second URL).
        by_lfn = {}
        for url, info in sd["_provenance"].file_set.files.items():
            lfn = "/store" + url.split("/store", 1)[1]
            nev, chunks = by_lfn.get(lfn, (info.nevents, []))
            if nev != info.nevents:
                check(f"{s}: {lfn}: same event count for every replica", False, f"{nev} vs {info.nevents}")
            by_lfn[lfn] = (nev, chunks + sorted(info.chunks or ()))
        doubled = {lfn: overlappingPairs(chunks) for lfn, (_, chunks) in by_lfn.items()}
        doubled = {k: v for k, v in doubled.items() if v}
        check(f"{s}: no entry range processed twice across replica URLs", not doubled,
              {k: v[:3] for k, v in list(doubled.items())[:3]} or "")
        for lfn, (nev, chunks) in by_lfn.items():
            gaps = uncovered(nev, chunks)
            if gaps:
                partial_files.append({"sample": s, "file": lfn,
                                      "nevents": nev,
                                      "unprocessed_entry_ranges": gaps,
                                      "unprocessed_events": int(sum(b - a for a, b in gaps))})
        per_sample[s] = {"era": era, "processed": done, "n_events": want}
        pipes = sd["pipelines"]
        for p in PIPELINES:
            check(f"{s}:{p}: pipeline present", p in pipes.results)
            pipe = pipes[p]
            names = set(pipe.results)
            miss = [h for h in CRD + NOMINAL[p] + ["selection"] if h not in names]
            check(f"{s}:{p}: expected histograms present", not miss, miss or "")
            flow = pipe["selection"]
            cons = pipe["CRD_Consistency"].histogram
            check(f"{s}:{p}: diagnostic saw every processed event",
                  int(cons["events"]) == done == int(flow.cutflow["initial"]),
                  f"{int(cons['events'])} / {done} / {int(flow.cutflow['initial'])}")
            check(f"{s}:{p}: jet-veto-map flag mismatches == 0", int(cons["jvm_flag_mismatch"]) == 0,
                  int(cons["jvm_flag_mismatch"]))
            check(f"{s}:{p}: bad-jet flag mismatches == 0", int(cons["bjv_flag_mismatch"]) == 0,
                  int(cons["bjv_flag_mismatch"]))

            for key in ("all", era):
                for name in CRD + NOMINAL[p]:
                    h = pipe[name].histogram
                    if name in NOMINAL[p]:
                        if "central" in list(h.axes["variation"]):
                            h = h[{"variation": "central"}]
                        else:  # no event reached this histogram in this sample
                            h = h.project(*[a.name for a in h.axes if a.name != "variation"])
                            h.reset()
                    tgt = merged[key][p]
                    tgt[name] = h.copy() if name not in tgt else tgt[name] + h
                fk = flows[key].setdefault(p, {"cuts": list(flow.cuts), "cutflow": defaultdict(int),
                                               "n_minus_one": defaultdict(int)})
                if fk["cuts"] != list(flow.cuts):
                    check(f"{s}:{p}: cut list identical across samples", False)
                for c, v in flow.cutflow.items():
                    fk["cutflow"][c] += int(v)
                for c, v in flow.n_minus_one.items():
                    fk["n_minus_one"][c] += int(v)

    for key in ["all"] + eras:
        frac = processed[key][0] / processed[key][1]
        lines.append(f"processed {key}: {processed[key][0]} / {processed[key][1]} ({100 * frac:.4f}%)")
    complete = processed["all"][0] == processed["all"][1]
    lines.append(f"COMPLETE={complete}; partially processed files: {len(partial_files)}")

    # ---- per-key consistency of merged histograms ---------------------------
    stage_table = {}
    check("jet veto map: one payload for all samples", len(veto_map_payloads) == 1,
          sorted(veto_map_payloads))
    ((vm_file, vm_name),) = sorted(veto_map_payloads)[:1]
    for key in ["all"] + eras:
        for p in PIPELINES:
            H = merged[key][p]
            flow = flows[key][p]
            jn = H["CRD_JetN"]
            n = {st: float(jn[st, :].values(flow=True).sum()) for st in STAGES}
            last = flow["cuts"][-1]
            exp = {"nom": flow["cutflow"][last], "jvmN1": flow["n_minus_one"]["jet_veto_map"],
                   "bjvN1": flow["n_minus_one"]["bad_jet_veto"]}
            exp["jvmRemoved"] = exp["jvmN1"] - exp["nom"]
            exp["bjvRemoved"] = exp["bjvN1"] - exp["nom"]
            for st, v in exp.items():
                check(f"{key}:{p}: N({st}) == SelectOnColumns", n[st] == v, f"{n[st]:.0f} vs {v}")
            check(f"{key}:{p}: pre >= N-1 stages and failing-both >= 0",
                  n["pre"] >= max(n["jvmN1"], n["bjvN1"]) and n["pre"] - n["jvmN1"] - n["bjvN1"] + n["nom"] >= 0)
            check(f"{key}:{p}: CRD_JetN[nom] == nominal JetN",
                  np.array_equal(jn["nom", :].values(flow=True), H["JetN"].values(flow=True)))
            stage_table[(key, p)] = n

            nhit = H["CRD_NVetoHitJets"]
            check(f"{key}:{p}: every jvmRemoved event has >= 1 veto-hit jet", nhit["jvmRemoved", 0] == 0)
            hit = H["CRD_JetEtaPhiVetoHit"]
            for st in ("nom", "bjvN1", "bjvRemoved"):
                check(f"{key}:{p}: no veto-hit jets at {st}", hit[st, :, :].values(flow=True).sum() == 0)
            em = H["CRD_JetEtaPhi"]
            if "vetoed" not in vm:
                corr = correctionlib.CorrectionSet.from_file(vm_file)[vm_name]
                ee, pp = np.meshgrid(em.axes["eta"].centers, em.axes["phi"].centers, indexing="ij")
                vm["vetoed"] = corr.evaluate("jetvetomap", ee.ravel(), pp.ravel()).reshape(ee.shape) != 0
                vm["eta_edges"], vm["phi_edges"] = em.axes["eta"].edges, em.axes["phi"].edges
            vetoed = vm["vetoed"]
            for st in ("nom", "bjvN1", "bjvRemoved"):
                v = em[st, "vetoCandidate", :, :].values()
                check(f"{key}:{p}: veto-candidate jets in vetoed cells at {st} == 0", v[vetoed].sum() == 0,
                      f"{v[vetoed].sum():.0f}")
            rem = hit["jvmRemoved", :, :]
            cells, eta_flow = fold_phi_edges(rem.values(flow=True))
            check(f"{key}:{p}: veto-hit jets only in vetoed cells (phi flow folded into edge cells, no eta flow)",
                  cells[~vetoed].sum() == 0 and eta_flow == 0,
                  f"{cells.sum():.0f} jets, {cells.sum() - rem.values().sum():.0f} at stored |phi| > pi")

            hr, hinv = H["CRD_METRatio"], H["CRD_METRatioInvalid"]
            for r in hr.axes["ratio"]:
                for st in STAGES:
                    vals = hr[r, st, :].values(flow=True)
                    inv = float(hinv[r, st])
                    check(f"{key}:{p}: {r} {st}: no underflow; entries + invalid == events",
                          vals[0] == 0 and vals.sum() + inv == n[st], f"{vals.sum():.0f}+{inv:.0f} vs {n[st]:.0f}")
            mag = H["CRD_METMagnitude"]
            for pair in mag.axes["pair"]:
                for st in STAGES:
                    check(f"{key}:{p}: {pair} {st}: 2D entries (incl. flow) == events",
                          mag[pair, st, :, :].values(flow=True).sum() == n[st])

            nominal = {x: H[x] for x in ("HTMiss", "JetHT", "PFMET") if x in H}
            run_checks(check, f"{key}:{p}", H.__getitem__, n, p, nominal)

    lumi = None if args.no_lumi else per_era_lumi()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    completeness = {"all": processed["all"][0] / processed["all"][1],
                    "per_era": {e: processed[e][0] / processed[e][1] for e in eras}}
    payload = {
        "hists": {k: dict(v) for k, v in merged.items()},
        "flows": {k: {p: {"cuts": f["cuts"], "cutflow": dict(f["cutflow"]), "n_minus_one": dict(f["n_minus_one"])}
                      for p, f in v.items()} for k, v in flows.items()},
        "lumi": lumi,
        "completeness": completeness,
        "processed": processed,
        "samples": per_sample,
        "partial_files": partial_files,
        "veto_map": {"vetoed": vm["vetoed"], "eta_edges": vm["eta_edges"], "phi_edges": vm["phi_edges"]},
        "result_files": files,
    }
    with open(out / "merged_histograms.pkl", "wb") as handle:
        pickle.dump(payload, handle)
    summary = {
        "complete": complete,
        "processed": processed,
        "completeness": completeness,
        "lumi": lumi,
        "partial_files": partial_files,
        "stage_counts": {f"{k}|{p}": v for (k, p), v in stage_table.items()},
        "n_checks": len(lines),
        "failures": failures,
        "result_files": files,
    }
    (out / "verification.json").write_text(json.dumps(summary, indent=1, default=float))
    (out / "verification.txt").write_text("\n".join(lines) + "\n")
    n_pass = sum(1 for x in lines if x.startswith("[PASS]"))
    print(f"{n_pass} checks passed, {len(failures)} failed; complete={complete}; "
          f"partial files {len(partial_files)}; "
          + (f"L_eff {lumi['effective']:.3f} fb^-1" if lumi else "no luminosity (--no-lumi)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
