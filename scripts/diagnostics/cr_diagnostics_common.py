"""Shared helpers for the Run-3 2024 CR detector-diagnostic plots.

The plotting scripts read ``merged_histograms.pkl`` written by
``verify_cr_campaign.py`` (validated, main + patch results merged, per era
and combined) instead of reloading the .result files.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep  # noqa: E402

# Campaign and pipeline set.  Defaults: the 2026-11-18 campaign (QCD + 1L).
# Other campaigns are selected with environment variables, e.g.
#   CRDIAG_CAMPAIGN=<campaign dir> CRDIAG_PIPELINE_SET=1l_nomt
CAMPAIGN = Path(os.environ.get(
    "CRDIAG_CAMPAIGN",
    "/uscms_data/d3/tsereno/OneStopCoffea/analysis_products/diagnostics/"
    "2026-11-18_072324_run3_2024_cr_diagnostics_INCOMPLETE-99_979",
))
MERGED = CAMPAIGN / "plots" / "merged_histograms.pkl"
DATASET = "data_JetMET_2024"
PIPELINE_SETS = {
    "cr2024": {
        "qcd_cr_ldp": ("QCD CR (inverted $\\Delta\\phi$)", "qcd"),
        "susy_1l_cr": ("1L CR", "1l"),
    },
    "1l_nomt": {
        "susy_1l_cr": ("1L CR ($m_T$<100 GeV)", "1l"),
        "susy_1l_cr_noMT": ("1L CR (inclusive $m_T$)", "1l_noMT"),
    },
}
PIPELINE_SET = os.environ.get("CRDIAG_PIPELINE_SET", "cr2024")
PIPELINES = {p: v[0] for p, v in PIPELINE_SETS[PIPELINE_SET].items()}
SHORT = {p: v[1] for p, v in PIPELINE_SETS[PIPELINE_SET].items()}
ERAS = ["C", "D", "E", "F", "G", "H", "I"]
STAGES = ["pre", "jvmN1", "bjvN1", "nom", "jvmRemoved", "bjvRemoved"]
STAGE_TEXT = {
    "pre": "before jet veto map and bad-jet veto",
    "jvmN1": "before jet veto map (N$-$1)",
    "bjvN1": "before bad-jet veto (N$-$1)",
    "nom": "nominal (all cuts)",
    "jvmRemoved": "events removed by jet veto map",
    "bjvRemoved": "events removed by bad-jet veto",
}
CMS_TEXT = "Private Work"  # internal, not an approved CMS result


def era_of(sample: str) -> str:
    # e.g. Run2024E-MINIv6NANOv15-v1_JetMET1 -> "E"
    return sample[len("Run2024")]


def load_merged(path: Path = MERGED) -> dict:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def cms_label(ax, merged, era="all", loc=0, fontsize=13):
    lumi = merged["lumi"]["per_era"][era] if era != "all" else merged["lumi"]["effective"]
    mplhep.cms.label(CMS_TEXT, data=True, lumi=f"{lumi:.1f}", com=13.6, ax=ax, loc=loc, fontsize=fontsize)


def status_note(merged, era="all"):
    """Data description for figure annotations.  Processing completeness is
    recorded in the campaign folder name and plots/README.md, not on figures."""
    tag = "2024C$-$I" if era == "all" else f"2024{era}"
    return f"{tag} JetMET data"


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def style():
    plt.style.use(mplhep.style.CMS)
