"""Smoke-test variant of run3_2024_cr_diagnostics.py (local, few events).

Identical ``susy_1l_cr`` and ``qcd_cr_ldp`` pipelines, plus test-only
additions used by scripts/diagnostics/validate_cr_diagnostics_smoke.py:

* ``susy_0l_check``: the production 0L pipeline adapted to data (no
  genWeight, golden JSON) with the NOMINAL Delta-phi cut, to test that the
  inverted-Delta-phi selection partitions the events passing the other cuts.
* ``SaveCols`` after ``SelectOnColumns`` in all three pipelines: run, lumi,
  event, the MET magnitudes (incl. the stored NanoAOD PUPPI MET), HT, HTmiss
  and the four production Delta-phi columns of the selected (``nom``) events,
  to test exclusivity event by event and to re-histogram the MET ratios, the
  event minDelta-phi and the kinematic correlations independently.
"""

import runpy
from pathlib import Path

main = runpy.run_path(str(Path(__file__).with_name("run3_2024_cr_diagnostics.py")))

SAVE = {
    "module_name": "SaveCols",
    "save_name": "smoke_events",
    "to_save": {
        "run": "run",
        "lumi": "luminosityBlock",
        "event": "event",
        "PFMET": "PFMET.pt",
        "PuppiMET": "PuppiMET.pt",
        "CaloMET": "CaloMET.pt",
        "PuppiMET_nano": "PuppiMET.pt_nano",
        "HT": "HT",
        "HTMiss": "HTMiss",
        **{f"dphi{i}": f"DeltaPhiHTMissJet{i}" for i in range(1, 5)},
    },
}


def with_save(pipeline):
    pipeline = list(pipeline)
    at = main["_index"](pipeline, "SelectOnColumns")
    pipeline.insert(at + 1, dict(SAVE))
    return pipeline


ANALYSIS = main["build"]()
ANALYSIS["analyzer"]["susy_1l_cr"] = with_save(ANALYSIS["analyzer"]["susy_1l_cr"])
ANALYSIS["analyzer"]["qcd_cr_ldp"] = with_save(ANALYSIS["analyzer"]["qcd_cr_ldp"])
ANALYSIS["analyzer"]["susy_0l_check"] = with_save(main["zero_lepton_data_pipeline"]())
ANALYSIS["event_collections"] = [
    {"dataset": main["DATASET"], "pipelines": ["susy_1l_cr", "qcd_cr_ldp", "susy_0l_check"]}
]
ANALYSIS["extra_executors"] = {}
