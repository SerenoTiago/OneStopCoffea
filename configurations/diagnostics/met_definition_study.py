"""MET-definition study (PF vs PUPPI vs Calo) on the hadronic-SUSY selection.

The production configurations are loaded verbatim; only the in-memory copy is
changed:

* ``METDefinitionDiagnostic`` is inserted after the selection modules and
  before ``SelectOnColumns``.  It adds no selection, so the production cutflow
  and histograms that follow are unchanged and can be checked against
  production results.
* Pipelines are renamed (``met_definition_backgrounds`` /
  ``met_definition_signals``) so outputs cannot be confused with
  ``susy_full_validation`` results.

Backgrounds: every production background collection.  Signals: the T2tt
stop-mass datasets in SIGNAL_DATASETS; choose mass points at run time with
``--filter-sample`` (see the study README).
"""

import copy
from pathlib import Path

from analyzer.utils.yamlload import loadTemplateYaml

REPO = Path(__file__).resolve().parents[2]
PRODUCTION = REPO / "configurations" / "production" / "hadronic_susy"

SIGNAL_DATASETS = ["2stop_700_2024_splitLSP", "2stop_1250_2024_splitLSP"]

DIAGNOSTIC = {"module_name": "METDefinitionDiagnostic"}


def _with_diagnostic(pipeline):
    pipeline = copy.deepcopy(pipeline)
    index = [
        i
        for i, item in enumerate(pipeline)
        if isinstance(item, dict) and item.get("module_name") == "SelectOnColumns"
    ]
    if len(index) != 1:
        raise RuntimeError(f"Expected one top-level SelectOnColumns, found {len(index)}")
    pipeline.insert(index[0], copy.deepcopy(DIAGNOSTIC))
    return pipeline


def build():
    backgrounds = loadTemplateYaml(PRODUCTION / "backgrounds.yaml")
    signals = loadTemplateYaml(PRODUCTION / "split_signals.yaml")

    analysis = copy.deepcopy(backgrounds)
    analysis["analyzer"] = {
        "default_run_builder": backgrounds["analyzer"]["default_run_builder"],
        "met_definition_backgrounds": _with_diagnostic(
            backgrounds["analyzer"]["susy_full_validation"]
        ),
        "met_definition_signals": _with_diagnostic(
            signals["analyzer"]["susy_full_validation"]
        ),
    }
    collections = []
    for item in backgrounds["event_collections"]:
        item = dict(item)
        item["pipelines"] = ["met_definition_backgrounds"]
        collections.append(item)
    signal_names = {item["dataset"] for item in signals["event_collections"]}
    for name in SIGNAL_DATASETS:
        if name not in signal_names:
            raise RuntimeError(f"{name} is not a production signal collection")
        collections.append({"dataset": name, "pipelines": ["met_definition_signals"]})
    analysis["event_collections"] = collections
    # Same pinned executor as production, with its own Condor log directory.
    for executor in analysis.get("extra_executors", {}).values():
        executor["log_path"] = "logs/condor/met_definition_study"
    return analysis


ANALYSIS = build()
