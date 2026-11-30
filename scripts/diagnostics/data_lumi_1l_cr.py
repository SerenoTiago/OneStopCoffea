#!/usr/bin/env python3
"""Luminosity of the lumisections actually processed in the 1L CR JetMET data run.

JetMET0 and JetMET1 are event-split halves of the same stream, so for every
certified lumisection the fraction of its events present in the results is
    w = sum over streams s of f_s * (fraction of lumisection processed in s),
where f_s is the stream's share of the events (from the DAS totals of the
paired datasets, ~0.5).  The effective luminosity normalizing the data is
L_eff = sum_LS w * L_LS.  The union and both-streams masks are also written:
with complete data all three coincide.

Coverage is reconstructed at file level: the result provenance gives the
processed entry ranges of every file, DBS gives the (run, lumi) content of
every valid file.  A lumisection is "full" in a stream if every valid file
containing it was fully processed, "none" if none was, otherwise "partial"
(counted with weight 0.5 in that stream and reported separately).

Stages (run "masks" inside the analysis container, "brilcalc" with a
brilws installation, then "lumi"):
    data_lumi_1l_cr.py masks --results-dir R --golden G --output-dir O
    brilcalc lumi -c web --normtag normtag_PHYSICS.json -u /fb --byls --output-style csv -i G -o O/brilcalc_byls_golden_full.csv
    data_lumi_1l_cr.py lumi --output-dir O
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import urllib.parse
from collections import defaultdict
from pathlib import Path

DBS = "https://cmsweb.cern.ch/dbs/prod/global/DBSReader"
DATASET = "data_JetMET_2024"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    masks = sub.add_parser("masks")
    masks.add_argument("--results-dir", type=Path, nargs="+", required=True, help="Data .result directories (original and patches).")
    masks.add_argument("--golden", type=Path, required=True, help="Golden JSON snapshot saved with the data production.")
    masks.add_argument("--output-dir", type=Path, required=True)
    masks.add_argument("--cache-dir", type=Path, default=None, help="DBS/DAS query cache (default: <output-dir>/das_cache).")
    lumi = sub.add_parser("lumi")
    lumi.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


# ----------------------------------------------------------------------------
# DBS / DAS inputs (cached)
# ----------------------------------------------------------------------------

def dbs_get(api, **params):
    proxy = os.environ["X509_USER_PROXY"]
    url = f"{DBS}/{api}?" + urllib.parse.urlencode(params)
    out = subprocess.run(
        ["curl", "-sf", "--retry", "3", "--cert", proxy, "--key", proxy, "--capath", "/etc/grid-security/certificates", url],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)


def to_ranges(numbers):
    out = []
    for n in sorted(set(numbers)):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return out


def expand(ranges):
    return {n for a, b in ranges for n in range(a, b + 1)}


def file_lumis(das_path, cache):
    """{lfn: {run: [[first, last], ...]}} for every file of the dataset (valid or not)."""
    target = cache / ("filelumis__" + das_path.strip("/").replace("/", "__") + ".json")
    if not target.exists():
        files = defaultdict(lambda: defaultdict(list))
        for block in dbs_get("blocks", dataset=das_path):
            for row in dbs_get("filelumis", block_name=block["block_name"]):
                lumis = row["lumi_section_num"]
                files[row["logical_file_name"]][str(row["run_num"])].extend(lumis if isinstance(lumis, list) else [lumis])
        target.write_text(json.dumps({f: {r: to_ranges(l) for r, l in runs.items()} for f, runs in files.items()}))
    return json.loads(target.read_text())


def valid_files(das_path, cache):
    target = cache / ("validfiles__" + das_path.strip("/").replace("/", "__") + ".txt")
    if not target.exists():
        out = subprocess.run(["dasgoclient", f"-query=file dataset={das_path}"], capture_output=True, text=True, check=True).stdout
        target.write_text(out)
    return set(target.read_text().split())


# ----------------------------------------------------------------------------
# Stage 1: masks
# ----------------------------------------------------------------------------

def processed_files(results_dirs):
    """Per sample: DAS path, n_events, and {lfn: fully processed?} from provenance."""
    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.append(str(repo))
    from analyzer.core.results import loadResults

    paths = sorted(p for d in results_dirs for p in glob.glob(str(d / "*.result")))
    results = loadResults(paths)  # merges original and patch results; raises on overlapping chunks
    samples = {}
    for sample in results[DATASET]:
        data = results[DATASET][sample]
        meta = data.metadata
        if meta["sample_type"] != "Data":
            raise ValueError(f"{sample} is not Data")
        das_path = meta.get("source", {}).get("das_path") if isinstance(meta.get("source"), dict) else None
        # A file can appear under several replica URLs (e.g. a redirector
        # patch round): sum its processed entries over all of them.  Entry
        # ranges never overlap across replicas (verify_cr_campaign.py and the
        # completeness evaluation check it), so the sum is the file's count.
        done, nevents = defaultdict(int), {}
        for key, info in data["_provenance"].file_set.files.items():
            lfn = "/store" + key.split("/store", 1)[1]
            done[lfn] += sum(b - a for a, b in (info.chunks or []))
            nevents[lfn] = info.nevents
        files = {lfn: "full" if nevents[lfn] is not None and n == nevents[lfn] else ("none" if n == 0 else "partial")
                 for lfn, n in done.items()}
        samples[sample] = {"das_path": das_path, "n_events": meta["n_events"], "processed": data["_provenance"].chunked_events, "files": files}
    return samples, len(paths)


def das_path_of(sample, dataset_yaml):
    import yaml
    for entry in yaml.safe_load(dataset_yaml.read_text()):
        for s in entry["samples"]:
            if s["name"] == sample:
                return s["das_path"]
    raise KeyError(sample)


def pair_key(das_path):
    """Datasets of the two streams covering the same runs share this key, e.g. ('C', 'v1prompt')."""
    process = das_path.split("/")[2]  # Run2024I-MINIv6NANOv15_v2-v1
    era = process[len("Run2024")]
    return era, "v2" if "NANOv15_v2" in process else "v1"


def stage_masks(args):
    out = args.output_dir
    cache = args.cache_dir or out / "das_cache"
    cache.mkdir(parents=True, exist_ok=True)
    golden_json = json.loads(args.golden.read_text())
    golden = {int(r): expand(v) for r, v in golden_json.items()}

    samples, n_files = processed_files(args.results_dir)
    dataset_yaml = Path("analyzer_resources/datasets/2024/data_JetMET_2024.yaml")
    report = [f"Data results: {n_files} files from {[str(d) for d in args.results_dir]}; {len(samples)} samples"]

    # Per stream: lumisection -> list of file states of the valid files containing it.
    states = {"JetMET0": defaultdict(list), "JetMET1": defaultdict(list)}
    events = defaultdict(dict)  # pair key -> stream -> DAS n_events
    for sample, info in sorted(samples.items()):
        das_path = info["das_path"] or das_path_of(sample, dataset_yaml)
        stream = das_path.split("/")[1]
        events[pair_key(das_path)][stream] = info["n_events"]
        valid = valid_files(das_path, cache)
        lumis = file_lumis(das_path, cache)
        unknown = set(info["files"]) - valid
        if unknown:
            raise ValueError(f"{sample}: processed files not valid in DAS: {sorted(unknown)[:3]}")
        missing = sorted(valid - set(info["files"]))
        partial = [f for f, s in info["files"].items() if s != "full"]
        report.append(f"{sample}: processed {info['processed']}/{info['n_events']} events; valid files {len(valid)}, "
                      f"fully processed {sum(s == 'full' for s in info['files'].values())}, partial {len(partial)}, missing {len(missing)}")
        for lfn in valid:
            state = info["files"].get(lfn, "none")
            for run, ranges in lumis[lfn].items():
                for ls in expand(ranges):
                    states[stream][(int(run), ls)].append(state)
        (out / "missing_files").mkdir(parents=True, exist_ok=True)
        (out / "missing_files" / f"{sample}.txt").write_text("".join(f + "\n" for f in missing))

    def status(file_states):
        if all(s == "full" for s in file_states):
            return "full"
        if all(s == "none" for s in file_states):
            return "none"
        return "partial"

    stream_status = {s: {key: status(v) for key, v in states[s].items()} for s in states}
    certified = lambda key: key[1] in golden.get(key[0], ())  # noqa: E731
    all_keys = set(stream_status["JetMET0"]) | set(stream_status["JetMET1"])

    # Stream event fractions per paired dataset, assigned to runs.
    run_pair = {}
    for sample, info in samples.items():
        das_path = info["das_path"] or das_path_of(sample, dataset_yaml)
        for lfn in valid_files(das_path, cache):
            for run in file_lumis(das_path, cache)[lfn]:
                run_pair[int(run)] = pair_key(das_path)
    fractions = {key: {s: n / sum(v.values()) for s, n in v.items()} for key, v in events.items()}
    if any(len(v) != 2 for v in events.values()):
        raise ValueError(f"Unpaired stream datasets: {dict(events)}")

    weight_of = {"full": 1.0, "partial": 0.5, "none": 0.0}
    rows = []
    for key in sorted(all_keys):
        if not certified(key):
            continue
        s0 = stream_status["JetMET0"].get(key, "absent")
        s1 = stream_status["JetMET1"].get(key, "absent")
        f = fractions[run_pair[key[0]]]
        w = f["JetMET0"] * weight_of.get(s0, 0.0) + f["JetMET1"] * weight_of.get(s1, 0.0)
        rows.append((key[0], key[1], s0, s1, w))

    def mask(select):
        runs = defaultdict(list)
        for run, ls, s0, s1, _ in rows:
            if select(s0, s1):
                runs[run].append(ls)
        return {str(r): to_ranges(l) for r, l in sorted(runs.items())}

    seen = lambda s: s in ("full", "partial")  # noqa: E731
    masks = {
        "mask_certified_union.json": mask(lambda a, b: seen(a) or seen(b)),
        "mask_certified_both_full.json": mask(lambda a, b: a == "full" and b == "full"),
        "mask_certified_JetMET0.json": mask(lambda a, b: seen(a)),
        "mask_certified_JetMET1.json": mask(lambda a, b: seen(b)),
    }
    for name, content in masks.items():
        (out / name).write_text(json.dumps(content))
    with (out / "lumisection_weights.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "lumi", "JetMET0", "JetMET1", "event_fraction_weight"])
        writer.writerows(rows)
    (out / "stream_fractions.json").write_text(json.dumps({"_".join(k): v for k, v in fractions.items()}, indent=1))

    golden_total = sum(len(v) for v in golden.values())
    combos = defaultdict(int)
    for _, _, s0, s1, _ in rows:
        combos[(s0, s1)] += 1
    uncovered = sum(1 for r, lss in golden.items() for ls in lss if (r, ls) not in all_keys)
    report += [
        f"Golden JSON {args.golden}: {golden_total} lumisections; in data C-I datasets: {len(rows)}; not in any dataset: {uncovered}",
        "Certified lumisections by (JetMET0, JetMET1) status: " + ", ".join(f"{k}: {v}" for k, v in sorted(combos.items())),
        "Stream event fractions: " + json.dumps({"_".join(k): {s: round(x, 5) for s, x in v.items()} for k, v in fractions.items()}),
    ]
    (out / "masks_summary.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


# ----------------------------------------------------------------------------
# Stage 2: luminosity from brilcalc --byls
# ----------------------------------------------------------------------------

def stage_lumi(args):
    out = args.output_dir
    recorded = {}
    with (out / "brilcalc_byls_golden_full.csv").open() as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.strip().split(",")
            run = int(fields[0].split(":")[0])
            ls = int(fields[1].split(":")[0])
            recorded[(run, ls)] = float(fields[6])  # recorded, in the unit requested (/fb)
    rows = list(csv.DictReader((out / "lumisection_weights.csv").open()))
    missing = [(r["run"], r["lumi"]) for r in rows if (int(r["run"]), int(r["lumi"])) not in recorded]
    union = sum(recorded.get((int(r["run"]), int(r["lumi"])), 0.0) for r in rows if r["JetMET0"] in ("full", "partial") or r["JetMET1"] in ("full", "partial"))
    both = sum(recorded.get((int(r["run"]), int(r["lumi"])), 0.0) for r in rows if r["JetMET0"] == "full" and r["JetMET1"] == "full")
    effective = sum(float(r["event_fraction_weight"]) * recorded.get((int(r["run"]), int(r["lumi"])), 0.0) for r in rows)
    golden_all = sum(recorded.values())
    golden_c_to_i = sum(v for (run, _), v in recorded.items() if run >= 379413)  # first Run2024C run
    result = {
        "L_effective_fb": effective,
        "L_union_fb": union,
        "L_both_streams_full_fb": both,
        "n_certified_lumisections": len(rows),
        "n_lumisections_without_brilcalc_value": len(missing),
        "L_golden_all_fb (B-I, cross-check of eras/2024.yaml)": golden_all,
        "L_golden_C_to_I_fb": golden_c_to_i,
        "definition": "L_effective = sum over certified LS of recorded lumi * (f_JetMET0*p0 + f_JetMET1*p1), "
                      "p = 1 full / 0.5 partial / 0 not processed; brilcalc recorded lumi with the normtag in brilcalc_command.sh (normtag_PHYSICS)",
    }
    (out / "luminosity.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    {"masks": stage_masks, "lumi": stage_lumi}[args.stage](args)


if __name__ == "__main__":
    main()
