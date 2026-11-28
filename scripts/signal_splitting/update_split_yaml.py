"""Validate the split T2tt files of one stop-mass group and update its
2stop_split YAML definition.

For every point of the YAML (plus any ``--add`` point) the split outputs in
``--split-dir`` are checked against the source files they were split from:

* every output opens, has an ``Events`` tree and all its branches are readable;
* entries summed over the outputs == the summed source ``GenModel_T2tt_<m>_<lsp>`` flag;
* every event has last-copy (isLastCopy) GenPart stop/LSP masses equal to the point label;
* branch names and types equal those of the files currently in the YAML
  (run before the old local files are removed);
* existing points keep the event count of the current YAML.

The YAML is written only with ``--write`` and only if every existing point
passes.  An ``--add`` point is added only if it passes.
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import awkward as ak
import numpy as np
import uproot
import yaml


def branchTypes(tree):
    return {k: tree[k].typename for k in tree.keys()}


def checkOutput(path, mstop, mlsp):
    """Return (entries, branch types, problems) for one split output file."""
    tree = uproot.open(path)["Events"]
    for key in tree.keys():
        tree[key].array()  # raises on unreadable baskets
    gen = tree.arrays(["GenPart_pdgId", "GenPart_mass", "GenPart_statusFlags"])
    last = ((gen.GenPart_statusFlags >> 13) & 1) == 1  # isLastCopy: earlier stop copies can differ (1052 for 1050, old and new campaigns)
    problems = []
    for pdg, mass in ((1000006, mstop), (1000022, mlsp)):
        m = ak.max(gen.GenPart_mass[(abs(gen.GenPart_pdgId) == pdg) & last], axis=1)
        if ak.any(ak.is_none(m)) or not np.allclose(ak.to_numpy(m), mass, atol=0.5):
            problems.append(f"GenPart {pdg} masses not all {mass}")
    return tree.num_entries, branchTypes(tree), problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yaml", required=True, type=Path)
    parser.add_argument("--split-dir", required=True, type=Path, help="new mStop-<m> split directory")
    parser.add_argument("--sources", required=True, nargs="+", help="source NanoAOD files that were split")
    parser.add_argument("--add", nargs="*", default=[], help="extra points, e.g. T2tt_1250_1000")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    (dataset,) = yaml.safe_load(args.yaml.read_text())
    samples = {s["name"]: s for s in dataset["samples"]}
    points = [re.fullmatch(r"signal_(T2tt_\d+_\d+)", n).group(1) for n in samples] + list(args.add)

    flags = defaultdict(int)
    for src in args.sources:
        tree = uproot.open(src)["Events"]
        for p in points:
            if f"GenModel_{p}" in tree:
                flags[p] += int(np.sum(tree[f"GenModel_{p}"].array(library="np")))

    ref = next(iter(samples.values()))["files"][0]
    ref_types = branchTypes(uproot.open(ref)["Events"])

    failed, updated = [], {}
    for p in points:
        _, mstop, mlsp = p.split("_")
        files = sorted(str(f) for f in args.split_dir.glob(f"*/signal_{p}.root"))
        problems, entries = [], 0
        for f in files:
            n, types, probs = checkOutput(f, int(mstop), int(mlsp))
            entries += n
            problems += [f"{f}: {x}" for x in probs]
            if types != ref_types:
                problems.append(f"{f}: branch names or types differ from {ref}")
        if not files:
            problems.append("no split outputs")
        if entries != flags[p]:
            problems.append(f"entries {entries} != source GenModel_{p} count {flags[p]}")
        name = f"signal_{p}"
        if name in samples and entries != samples[name]["n_events"]:
            problems.append(f"entries {entries} != current YAML n_events {samples[name]['n_events']}")
        print(f"{p}: {len(files)} files, {entries} entries: " + ("OK" if not problems else "FAILED"))
        for x in problems:
            print(f"    {x}")
        if problems:
            failed.append(p)
        else:
            updated[name] = (files, entries)

    existing_failed = [p for p in failed if f"signal_{p}" in samples]
    if existing_failed:
        print(f"Not writing: existing points failed {existing_failed}")
        return 1
    if not args.write:
        print("All existing points passed (dry run; use --write to update the YAML).")
        return 0
    x_sec = next(iter(samples.values()))["x_sec"]
    for name, (files, entries) in updated.items():
        sample = samples.setdefault(name, {"name": name, "n_events": 0, "x_sec": x_sec, "files": []})
        sample["n_events"], sample["files"] = entries, files
    dataset["samples"] = sorted(samples.values(), key=lambda s: int(s["name"].split("_")[-1]))
    args.yaml.write_text(yaml.dump([dataset], sort_keys=False, width=1000, allow_unicode=True))
    print(f"Wrote {args.yaml} ({len(updated)} points updated or added; skipped {failed})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
