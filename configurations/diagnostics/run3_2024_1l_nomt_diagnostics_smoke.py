"""Smoke-test variant of run3_2024_1l_nomt_diagnostics.py (local, few events).

Identical ``susy_1l_cr`` and ``susy_1l_cr_noMT`` pipelines plus, test only,
``SaveCols`` after ``SelectOnColumns`` in both: run, lumi, event and MT of
the selected (``nom``) events, used by
scripts/diagnostics/validate_1l_nomt_smoke.py for the event-level subset
check.  Run with the local executor on Run2024[CI]-MINIv6NANOv15-v1_JetMET1
and --max-sample-events 400000 (the 2026-11-18 smoke-test inputs).
"""

import runpy
from pathlib import Path

main = runpy.run_path(str(Path(__file__).with_name("run3_2024_1l_nomt_diagnostics.py")))

SAVE = {
    "module_name": "SaveCols",
    "save_name": "smoke_events",
    "to_save": {"run": "run", "lumi": "luminosityBlock", "event": "event", "MT": "MT"},
}


def with_save(pipeline):
    pipeline = list(pipeline)
    at = [i for i, x in enumerate(pipeline) if x.get("module_name") == "SelectOnColumns"]
    assert len(at) == 1
    pipeline.insert(at[0] + 1, dict(SAVE))
    return pipeline


ANALYSIS = main["build"]()
for name in (main["REFERENCE"], main["NOMT"]):
    ANALYSIS["analyzer"][name] = with_save(ANALYSIS["analyzer"][name])
ANALYSIS["extra_executors"] = {}
