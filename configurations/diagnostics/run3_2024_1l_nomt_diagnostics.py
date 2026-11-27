"""Run-3 2024 JetMET data: 1L control-region detector diagnostics with and
without the lepton transverse-mass requirement, one pass (2026-11-21).

Follow-up of ``run3_2024_cr_diagnostics.py`` (campaign
2026-11-18_072324_run3_2024_cr_diagnostics_INCOMPLETE-99_979).  Production
configurations and the diagnostic module are used unchanged; only in-memory
copies are built here.

Pipelines (both run on every chunk, so their event coverage is identical by
construction: one ``_provenance`` per chunk, shared by all pipelines):

* ``susy_1l_cr``: exactly the ``susy_1l_cr`` pipeline of the 2026-11-18
  campaign (production ``1LCR_data.yaml`` + ``JetVetoMapJetFlags`` +
  ``CRDetectorDiagnostic`` before ``SelectOnColumns``).  Reference.
* ``susy_1l_cr_noMT``: the same list with the single ``ScalarFilter``
  ``mt_lt_100`` item removed.  Nothing else differs: in particular
  ``TransverseMass`` (MT is still computed and histogrammed),
  ``IsoTrackMaker max_mt: 100`` (isolated-track definition, used by the jet-ID
  exemption) and every other object and selection are untouched.  Because
  ``CRDetectorDiagnostic`` builds its stages from all pipeline selections,
  every stage (pre, jvmN1, bjvN1, nom, jvmRemoved, bjvRemoved) of this
  pipeline is the reference stage without the MT cut.

The QCD pipeline is not run.

File access: the three files that failed in every round of the 2026-11-18
campaign at T1_US_FNAL_Disk ("[FATAL] Invalid address" / socket timeout;
re-tested 2026-11-21: still failing intermittently) are read from another
Rucio replica (T2_US_Vanderbilt, else T3_US_Rutgers; both read the
previously failing entry ranges correctly from an LPC node in the worker
container environment, adler32 identical in DAS).  This changes only which
replica of those three LFNs is opened; every other file keeps the FNAL-first
priorities.  Set ``CRDIAG_NO_REPLICA_OVERRIDE=1`` to disable.
"""

import copy
import json
import logging
import os
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
main = runpy.run_path(str(HERE / "run3_2024_cr_diagnostics.py"))

REFERENCE = "susy_1l_cr"
NOMT = "susy_1l_cr_noMT"
REMOVED = "mt_lt_100"
DATASET = main["DATASET"]
EXECUTOR = main["EXECUTOR"]  # lpc-dask-condor-6G-100000-fixed250-crdiag
LOCATION_PRIORITIES = list(main["LOCATION_PRIORITIES"])

# Resolved pipeline of the 2026-11-18 campaign, recorded at its launch.
ORIGINAL_CAMPAIGN = (
    REPO / "analysis_products" / "diagnostics"
    / "2026-11-18_072324_run3_2024_cr_diagnostics_INCOMPLETE-99_979"
)

logger = logging.getLogger("analyzer")


def _selection_names(pipeline):
    return [x["selection_name"] for x in pipeline if "selection_name" in x]


def reference_pipeline():
    pipeline = main["with_diagnostics"](main["one_lepton_pipeline"]())
    # Same pipeline as the 2026-11-18 campaign (built by the same code)...
    if pipeline != main["ANALYSIS"]["analyzer"]["susy_1l_cr"]:
        raise RuntimeError("reference pipeline differs from run3_2024_cr_diagnostics susy_1l_cr")
    # ...and as recorded in its provenance at launch.
    recorded = ORIGINAL_CAMPAIGN / "provenance" / "resolved_analysis.json"
    if recorded.exists():
        old = json.loads(recorded.read_text())["analyzer"]["susy_1l_cr"]
        if json.loads(json.dumps(pipeline, default=str)) != old:
            raise RuntimeError(f"reference pipeline differs from {recorded}")
    return pipeline


def remove_mt_cut(pipeline):
    """Copy of ``pipeline`` without the mt_lt_100 ScalarFilter; asserts that
    this is the only difference."""
    hits = [i for i, x in enumerate(pipeline) if x.get("selection_name") == REMOVED]
    if len(hits) != 1:
        raise RuntimeError(f"expected exactly one {REMOVED} item, found {len(hits)}")
    (at,) = hits
    item = pipeline[at]
    expected = {"module_name": "ScalarFilter", "input_col": "MT",
                "selection_name": REMOVED, "max_value": 100}
    if item != expected:
        raise RuntimeError(f"unexpected {REMOVED} item: {item}")
    out = copy.deepcopy(pipeline[:at] + pipeline[at + 1:])

    # Exactly one item removed, all others identical and in the same order.
    if len(out) != len(pipeline) - 1 or out != [x for i, x in enumerate(pipeline) if i != at]:
        raise RuntimeError("noMT pipeline differs from the reference by more than mt_lt_100")
    ref_sel, new_sel = _selection_names(pipeline), _selection_names(out)
    if [x for x in ref_sel if x != REMOVED] != new_sel or len(ref_sel) != len(new_sel) + 1:
        raise RuntimeError(f"selection lists differ by more than {REMOVED}: {ref_sel} vs {new_sel}")
    if any("MT" == str(x.get("input_col")) for x in out if "selection_name" in x):
        raise RuntimeError("a selection on MT remains in the noMT pipeline")
    # Objects that must be untouched.
    for name in ("TransverseMass", "IsoTrackMaker", "JetIDExemption", "VetoMap", "BadJetVeto",
                 "JetVetoMapJetFlags", "CRDetectorDiagnostic", "SimpleHLT", "GoldenLumi"):
        a = [x for x in pipeline if x.get("module_name") == name]
        b = [x for x in out if x.get("module_name") == name]
        if not a or a != b:
            raise RuntimeError(f"{name} differs or missing")
    (iso,) = [x for x in out if x.get("module_name") == "IsoTrackMaker"]
    if iso.get("max_mt") != 100:
        raise RuntimeError(f"IsoTrackMaker max_mt changed: {iso}")
    return out


# ---------------------------------------------------------------------------
# Replica preference for the three systematically failing FNAL files.
ALTERNATIVE_REPLICAS = {
    "/store/data/Run2024E/JetMET1/NANOAOD/MINIv6NANOv15-v1/2540000/e4d27c0b-9b41-41da-a8dd-1dd651ce4b91.root",
    "/store/data/Run2024G/JetMET0/NANOAOD/MINIv6NANOv15-v2/2520000/2e14e2d6-a264-4250-921a-72063976478b.root",
    "/store/data/Run2024G/JetMET1/NANOAOD/MINIv6NANOv15-v2/2810000/06554ce1-dbc2-4060-aa06-1494647f31fb.root",
}
ALTERNATIVE_SITES = ["T2_US_Vanderbilt", "T3_US_Rutgers"]
REPLICA_LOG = os.environ.get("CRDIAG_REPLICA_LOG")


def _install_replica_override():
    import analyzer.core.event_collection as ec

    if getattr(ec.decideFile, "_nomt_override", False):
        return
    original = ec.decideFile

    def decideFile(possible_files, location_priorities=None):
        lfns = {("/store/" + p.split("/store/", 1)[1]) for p in possible_files if "/store/" in p}
        if lfns & ALTERNATIVE_REPLICAS:
            chosen = original(possible_files, location_priorities=ALTERNATIVE_SITES + list(location_priorities or []))
            site = possible_files[chosen]
            logger.warning(f"replica override: {sorted(lfns)[0]} -> {site} {chosen}")
            if REPLICA_LOG:
                with open(REPLICA_LOG, "a") as fh:
                    fh.write(f"{sorted(lfns)[0]} {site} {chosen}\n")
            return chosen
        return original(possible_files, location_priorities=location_priorities)

    decideFile._nomt_override = True
    ec.decideFile = decideFile


if os.environ.get("CRDIAG_NO_REPLICA_OVERRIDE") != "1":
    _install_replica_override()


# ---------------------------------------------------------------------------
def executor():
    ex = main["executor"]()  # 250 workers, 6 GB, 100k-event chunks
    ex["log_path"] = os.environ.get(
        "CRDIAG_CONDOR_LOG", str(REPO / "logs" / "condor" / "run3_2024_1l_nomt_diagnostics")
    )
    return ex


def build():
    ref = reference_pipeline()
    nomt = remove_mt_cut(ref)
    return {
        "analyzer": {
            "default_run_builder": main["ANALYSIS"]["analyzer"]["default_run_builder"],
            REFERENCE: ref,
            NOMT: nomt,
        },
        "event_collections": [{"dataset": DATASET, "pipelines": [REFERENCE, NOMT]}],
        "location_priorities": LOCATION_PRIORITIES,
        "extra_executors": {EXECUTOR: executor()},
    }


ANALYSIS = build()
