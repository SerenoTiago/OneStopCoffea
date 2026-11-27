"""Compare MET definitions (PF, PUPPI, Calo) event by event.

Diagnostic only: this module adds no selection and no columns.  It must be
placed after the production selection modules and before ``SelectOnColumns``,
so that it can evaluate two cumulative stages from the same events:

* ``preselection``: every production selection except the HTmiss-based cuts
  (``preselection_exclude``).  This keeps the fake-MET-rich QCD region that
  the delta-phi cut later removes.
* ``baseline``: every production selection, i.e. the analysis baseline.

For each pair of MET definitions (x, y) it fills, per stage:

* ``METPairMagnitude``: y magnitude versus x magnitude.
* ``METPairRatio``: y / x versus x.
* ``METPairDeltaPhi``: |delta phi(x, y)| versus x.

HTmiss (the search variable) and, for MC, GenMET are included as extra
definitions so the reconstructed MET can be compared with both.
"""

from __future__ import annotations

import awkward as ak
import hist
import numpy as np
from attrs import define, field

from analyzer.core.analysis_modules import AnalyzerModule
from analyzer.core.columns import Column
from analyzer.core.results import Histogram, UnscaledHistogram
from analyzer.modules.common.hadronic_susy import delta_phi


# name -> (magnitude column, phi column)
DEFINITIONS = {
    "PFMET": ("PFMET.pt", "PFMET.phi"),
    "PuppiMET": ("PuppiMET.pt", "PuppiMET.phi"),
    "CaloMET": ("CaloMET.pt", "CaloMET.phi"),
    "HTMiss": ("HTMiss", "HTMissPhi"),
    "GenMET": ("GenMET.pt", "GenMET.phi"),
}

# (x, y) pairs.  Pairs involving GenMET are filled for MC only.
PAIRS = (
    ("PFMET", "CaloMET"),
    ("PFMET", "PuppiMET"),
    ("PuppiMET", "CaloMET"),
    ("HTMiss", "PFMET"),
    ("HTMiss", "PuppiMET"),
    ("GenMET", "PFMET"),
    ("GenMET", "PuppiMET"),
    ("GenMET", "CaloMET"),
)

STAGES = ("preselection", "baseline")

MAGNITUDE_EDGES = np.arange(0.0, 2000.0 + 1e-9, 25.0)
RATIO_EDGES = np.linspace(0.0, 5.0, 101)
DPHI_EDGES = np.linspace(0.0, np.pi, 33)


def _pair_label(x, y):
    return f"{x}__{y}"


def _is_mc(metadata):
    # sample_type is a SampleType enum at run time and a string once serialized.
    sample_type = metadata.get("sample_type")
    return getattr(sample_type, "value", sample_type) == "MC"


def _active_definitions(metadata):
    names = list(DEFINITIONS)
    if not _is_mc(metadata):
        names.remove("GenMET")
    return names


def _active_pairs(metadata):
    names = set(_active_definitions(metadata))
    return [(x, y) for x, y in PAIRS if x in names and y in names]


def _total_weight(columns, template):
    if "Weights" not in columns.fields or not columns["Weights"].fields:
        return ak.ones_like(template, dtype=float)
    weights = columns["Weights"]
    fields = iter(weights.fields)
    result = weights[next(fields)]
    for name in fields:
        result = result * weights[name]
    return result


def _make_hist(pairs, y_edges, y_name, storage):
    return hist.Hist(
        hist.axis.StrCategory([_pair_label(x, y) for x, y in pairs], name="pair"),
        hist.axis.StrCategory(STAGES, name="stage"),
        hist.axis.Variable(MAGNITUDE_EDGES, name="x", label="x MET [GeV]"),
        hist.axis.Variable(y_edges, name=y_name),
        storage=storage,
    )


@define
class METDefinitionDiagnostic(AnalyzerModule):
    """Fill paired MET-definition histograms without changing the selection."""

    preselection_exclude: list[str] = field(
        factory=lambda: [
            "htmiss_gt_300",
            "htmiss_lt_ht",
            "htmiss_dphi",
            "search_bin_valid",
        ]
    )

    def inputs(self, metadata):
        cols = [Column("Selection"), Column("Weights")]
        for name in _active_definitions(metadata):
            mag, phi = DEFINITIONS[name]
            cols += [Column(mag), Column(phi)]
        return cols

    def outputs(self, metadata):
        return []

    def run(self, columns, params):
        selection_names = list(columns.pipeline_data.get("Selections", {}))
        if not selection_names:
            raise RuntimeError("METDefinitionDiagnostic found no selection columns")
        missing = [x for x in self.preselection_exclude if x not in selection_names]
        if missing:
            raise RuntimeError(
                f"preselection_exclude names not in the pipeline: {missing}; "
                f"available: {selection_names}"
            )

        def sel(name):
            return columns[Column(("Selection", name))]

        template = sel(selection_names[0])
        preselection = ak.ones_like(template, dtype=bool)
        for name in selection_names:
            if name not in self.preselection_exclude:
                preselection = preselection & sel(name)
        baseline = preselection
        for name in self.preselection_exclude:
            baseline = baseline & sel(name)
        stage_masks = {
            "preselection": ak.to_numpy(preselection),
            "baseline": ak.to_numpy(baseline),
        }

        weights = ak.to_numpy(_total_weight(columns, template)).astype(float)
        metadata = columns.metadata
        values = {}
        for name in _active_definitions(metadata):
            mag, phi = DEFINITIONS[name]
            values[name] = (
                ak.to_numpy(columns[Column(mag)]).astype(float),
                ak.to_numpy(columns[Column(phi)]).astype(float),
            )

        pairs = _active_pairs(metadata)
        magnitude_w = _make_hist(pairs, MAGNITUDE_EDGES, "y", hist.storage.Weight())
        ratio_w = _make_hist(pairs, RATIO_EDGES, "ratio", hist.storage.Weight())
        dphi_w = _make_hist(pairs, DPHI_EDGES, "dphi", hist.storage.Weight())
        magnitude_raw = _make_hist(pairs, MAGNITUDE_EDGES, "y", hist.storage.Double())

        for x_name, y_name in pairs:
            label = _pair_label(x_name, y_name)
            x_mag, x_phi = values[x_name]
            y_mag, y_phi = values[y_name]
            # Ratio is undefined for x = 0; such events go to the ratio
            # histogram's overflow so they stay counted.
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(x_mag > 0, y_mag / x_mag, np.inf)
            dphi = np.abs(np.asarray(delta_phi(y_phi, x_phi), dtype=float))
            for stage, mask in stage_masks.items():
                w = weights[mask]
                common = dict(pair=label, stage=stage, x=x_mag[mask])
                magnitude_w.fill(**common, y=y_mag[mask], weight=w)
                magnitude_raw.fill(**common, y=y_mag[mask])
                ratio_w.fill(**common, ratio=ratio[mask], weight=w)
                dphi_w.fill(**common, dphi=dphi[mask], weight=w)

        return columns, [
            Histogram("METPairMagnitude", axes=[], histogram=magnitude_w),
            UnscaledHistogram("METPairMagnitudeRaw", axes=[], histogram=magnitude_raw),
            Histogram("METPairRatio", axes=[], histogram=ratio_w),
            Histogram("METPairDeltaPhi", axes=[], histogram=dphi_w),
        ]
