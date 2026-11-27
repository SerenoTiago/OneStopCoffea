#!/usr/bin/env python3
"""Processed-event completeness of .result files (original + patch dirs).

For every sample: processed events (provenance chunked_events) vs the dataset
n_events, and the number of files and chunks in the provenance.  Loading all
directories together raises if any chunk was processed twice (overlapping
provenance), so a clean exit also proves there is no double counting.

Writes a JSON summary.  Exit status: 0 complete, 2 incomplete, 1 error.
Completeness here is about processed events only; certified luminosity must
be validated separately (scripts/diagnostics/data_lumi_1l_cr.py).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from analyzer.core.results import loadResults  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json", required=True)
    ap.add_argument("--expect-samples", type=int, default=None)
    args = ap.parse_args()

    files = sorted(f for d in args.dirs for f in glob.glob(str(Path(d) / "*.result")))
    if not files:
        print("no .result files found")
        Path(args.json).write_text(json.dumps({"complete": False, "samples": {}, "files": []}))
        return 2
    results = loadResults(files)
    rows, missing_total, want_total, done_total = {}, 0, 0, 0
    for ds in sorted(results.results):
        for s in sorted(results[ds].results):
            sd = results[ds][s]
            done = int(sd["_provenance"].chunked_events)
            want = int(sd.metadata["n_events"])
            fs = sd["_provenance"].file_set.files
            rows[f"{ds}/{s}"] = {
                "processed": done,
                "n_events": want,
                "missing": want - done,
                "files_in_provenance": len(fs),
                "chunks": sum(len(v.chunks or []) for v in fs.values()),
                "complete": done == want,
            }
            missing_total += want - done
            want_total += want
            done_total += done
    complete = all(r["complete"] for r in rows.values())
    if args.expect_samples is not None and len(rows) != args.expect_samples:
        complete = False
    summary = {
        "complete": complete,
        "n_samples": len(rows),
        "expected_samples": args.expect_samples,
        "processed_events": done_total,
        "expected_events": want_total,
        "missing_events": missing_total,
        "samples": rows,
        "files": files,
    }
    Path(args.json).write_text(json.dumps(summary, indent=1))
    for name, r in rows.items():
        flag = "OK" if r["complete"] else f"SHORT {r['missing']}"
        print(f"{name:70s} {r['processed']:>11d} / {r['n_events']:>11d} {flag}")
    print(f"samples {len(rows)} (expected {args.expect_samples}); processed {done_total} / {want_total}; "
          f"missing {missing_total}; complete={complete}")
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main())
