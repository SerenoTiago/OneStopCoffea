"""Run-3 2024 JetMET data: QCD (inverted-Delta-phi) and 1L control-region
detector diagnostics, one pass over data_JetMET_2024 (2026-11-18).

The production configurations are loaded verbatim; only in-memory copies are
changed, so production behaviour and outputs are untouched.

Pipelines (both run on every chunk of every data_JetMET_2024 sample):

* ``susy_1l_cr``: the ``susy_1l_cr`` pipeline of
  ``configurations/production/hadronic_susy/1LCR_data.yaml`` unchanged, plus
  ``JetVetoMapJetFlags`` and ``CRDetectorDiagnostic`` inserted immediately
  before ``SelectOnColumns`` (they add no selection).  Nominal histograms and
  the cutflow after ``SelectOnColumns`` are therefore the production ones.
* ``qcd_cr_ldp``: the 0L ``susy_full_validation`` pipeline of
  ``backgrounds_corrected.yaml`` with exactly three changes for data:
  ``PosNegGenWeight`` removed (data have no genWeight); ``GoldenLumi`` added
  as the first selection (as in 1LCR_data.yaml); ``htmiss_dphi`` replaced by
  ``htmiss_dphi_inverted`` (InvertedHTMissDeltaPhiSelection, the logical NOT
  of the production Delta-phi decision).  Same diagnostics inserted.

Set CRDIAG_CONDOR_LOG to choose the Condor log directory (the launcher puts
it inside the campaign directory).
"""

import copy
import os
from pathlib import Path

from analyzer.utils.yamlload import loadTemplateYaml

REPO = Path(__file__).resolve().parents[2]
PRODUCTION = REPO / "configurations" / "production" / "hadronic_susy"

DATASET = "data_JetMET_2024"
EXECUTOR = "lpc-dask-condor-6G-100000-fixed250-crdiag"
# FNAL first: every file missing from the 2026-10-26 data run has a FNAL disk
# replica and none at T2_US_Wisconsin.
LOCATION_PRIORITIES = ["T1_US_FNAL_Disk", "T2_US_Wisconsin", "T2_BE_IIHE"]


def flatten(items):
    out = []
    for item in items:
        if isinstance(item, list):
            out.extend(flatten(item))
        else:
            out.append(copy.deepcopy(item))
    return out


def _index(pipeline, module_name):
    found = [i for i, x in enumerate(pipeline) if x.get("module_name") == module_name]
    if len(found) != 1:
        raise RuntimeError(f"expected one {module_name}, found {len(found)}")
    return found[0]


def _diagnostics(pipeline):
    """Diagnostic modules configured from the pipeline's own production items."""
    veto = pipeline[_index(pipeline, "VetoMap")]
    if veto.get("input_col") != "Jet" or veto.get("max_abs_eta", 2.4) is not None:
        raise RuntimeError(f"JetVetoMapJetFlags assumes VetoMap on Jet at any |eta|: {veto}")
    if veto.get("selection_name") != "jet_veto_map":
        raise RuntimeError(f"unexpected veto map selection name: {veto}")
    bjv = pipeline[_index(pipeline, "BadJetVeto")]
    if bjv.get("input_col") != "Jet" or bjv.get("selection_name") != "bad_jet_veto":
        raise RuntimeError(f"unexpected BadJetVeto: {bjv}")
    hlt = pipeline[_index(pipeline, "SimpleHLT")]
    if hlt.get("triggers") != ["METMHT"] or hlt.get("selection_name") != "met_mht_trigger":
        raise RuntimeError(f"unexpected trigger: {hlt}")
    return [
        {"module_name": "JetVetoMapJetFlags", "input_col": "Jet"},
        {
            "module_name": "CRDetectorDiagnostic",
            "jvm_selection": "jet_veto_map",
            "bjv_selection": "bad_jet_veto",
            "trigger_selection": "met_mht_trigger",
            "bad_jet_min_pt": float(bjv.get("min_pt", 30.0)),
            "bad_jet_max_abs_eta": float(bjv.get("max_abs_eta", 5.0)),
            "pass_field": bjv.get("pass_field", "passIDOrExempt"),
        },
    ]


def with_diagnostics(pipeline):
    pipeline = list(pipeline)
    at = _index(pipeline, "SelectOnColumns")
    pipeline[at:at] = _diagnostics(pipeline)
    return pipeline


def one_lepton_pipeline():
    data = loadTemplateYaml(PRODUCTION / "1LCR_data.yaml")
    return flatten(data["analyzer"]["susy_1l_cr"])


def zero_lepton_data_pipeline():
    """Production 0L pipeline adapted to data (no genWeight, golden JSON)."""
    data = loadTemplateYaml(PRODUCTION / "backgrounds_corrected.yaml")
    pipeline = flatten(data["analyzer"]["susy_full_validation"])
    del pipeline[_index(pipeline, "PosNegGenWeight")]
    noise = _index(pipeline, "NoiseFilter")
    pipeline.insert(noise, {"module_name": "GoldenLumi"})
    return pipeline


def qcd_pipeline():
    pipeline = zero_lepton_data_pipeline()
    at = _index(pipeline, "HTMissDeltaPhiSelection")
    item = dict(pipeline[at])
    if item.get("selection_name", "htmiss_dphi") != "htmiss_dphi":
        raise RuntimeError(f"unexpected Delta-phi selection: {item}")
    item["module_name"] = "InvertedHTMissDeltaPhiSelection"
    item["selection_name"] = "htmiss_dphi_inverted"
    pipeline[at] = item
    return pipeline


def executor():
    data = loadTemplateYaml(PRODUCTION / "1LCR_data.yaml")
    (base,) = data["extra_executors"].values()
    ex = copy.deepcopy(base)
    ex.update(
        worker_memory="6GB",
        min_workers=250,
        max_workers=250,
        chunk_size=100000,
        dashboard_address="localhost:8796",
        log_path=os.environ.get(
            "CRDIAG_CONDOR_LOG", str(REPO / "logs" / "condor" / "run3_2024_cr_diagnostics")
        ),
    )
    return ex


def build():
    l1 = loadTemplateYaml(PRODUCTION / "1LCR_data.yaml")
    return {
        "analyzer": {
            "default_run_builder": l1["analyzer"]["default_run_builder"],
            "susy_1l_cr": with_diagnostics(one_lepton_pipeline()),
            "qcd_cr_ldp": with_diagnostics(qcd_pipeline()),
        },
        "event_collections": [
            {"dataset": DATASET, "pipelines": ["susy_1l_cr", "qcd_cr_ldp"]}
        ],
        "location_priorities": LOCATION_PRIORITIES,
        "extra_executors": {EXECUTOR: executor()},
    }


ANALYSIS = build()
