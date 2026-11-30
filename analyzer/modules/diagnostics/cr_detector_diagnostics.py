"""Detector diagnostics for the hadronic-SUSY QCD (inverted-Delta-phi) and 1L
control regions (Run-3 2024 data campaign, 2026-11-18).

Diagnostic only.  Nothing here changes a production selection:

* ``InvertedHTMissDeltaPhiSelection`` adds the selection
  ``htmiss_dphi_inverted``: the exact logical NOT of the production
  ``HTMissDeltaPhiSelection`` (it reuses that class's computation).  Used in
  place of ``htmiss_dphi`` by the QCD control-region pipeline only.
* ``JetVetoMapJetFlags`` writes two per-jet flags, reproducing the jet
  selection and map evaluation of the production ``VetoMap`` module
  (``analyzer/modules/common/jets.py``, ``max_abs_eta: null``):
  ``Jet.vetoMapCandidate`` (pT > 15, TightLepVeto bit of the recomputed
  ``jetId``, chEmEF + neEmEF < 0.9, any |eta|) and ``Jet.vetoMapHit``
  (candidate lying in a vetoed (eta, phi) cell).
* ``CRDetectorDiagnostic`` is placed after every selection module and before
  ``SelectOnColumns``.  It adds no selection and no columns; it builds the
  stage masks below from the pipeline's selection columns and fills
  histograms for each stage.

Stages (each comparison differs only in the cut under study):

    pre         all selections except jet_veto_map and bad_jet_veto
    jvmN1       all selections except jet_veto_map
    bjvN1       all selections except bad_jet_veto   (MC N-1 definition)
    nom         all selections
    jvmRemoved  jvmN1 and failing jet_veto_map
    bjvRemoved  bjvN1 and failing bad_jet_veto

The bad-jet veto N-1 reproduces the existing MC definition
(``JetN_nminus1_badjetveto``): N_jets counts ``goodJet``, which already
excludes jets failing ``passIDOrExempt``; the bad-jet veto rejects the whole
event.

Histograms (Double storage for data = unweighted counts, Weight for MC):

* ``CRD_JetEtaPhi``         [stage, jetset, eta, phi] jets; eta/phi edges are
                            the jet veto map's own cells.  jetset:
                            ``vetoCandidate`` (Jet.vetoMapCandidate) and
                            ``htmissJet``.
* ``CRD_JetEtaPhiVetoHit``  [stage, eta, phi] jets with Jet.vetoMapHit.
* ``CRD_NVetoHitJets``      [stage, n] events by number of veto-hit jets.
* ``CRD_JetN``              [stage, NJet] events (same NJet axis as the MC
                            N-1 study).
* ``CRD_BadJetPt/Eta/DPhiHTMiss`` [stage, x] bad jets (pT > 30, |eta| < 5,
                            failing passIDOrExempt: the BadJetVeto definition).
* ``CRD_NBadJets``          [stage, n] events by number of bad jets.
* ``CRD_METRatio``          [ratio, stage, value] PFMET/CaloMET and
                            PuppiMET/CaloMET filled directly (no inversion).
                            Events with CaloMET <= 0 or a non-finite ratio are
                            NOT filled here; they are counted in
                            ``CRD_METRatioInvalid``.  Ratios above the last
                            edge (50) land in the overflow bin.
* ``CRD_METRatioInvalid``   [ratio, stage] count of invalid-denominator events.
* ``CRD_METMagnitude``      [pair, stage, CaloMET, other] event-matched 2D
                            magnitudes (PF vs Calo, Puppi vs Calo).
* ``CRD_TrigEff``           [ref, num, stage, HTMiss, HT] trigger efficiency:
                            ``num`` = all (denominator: reference fired),
                            ``nominal`` (Selection.met_mht_trigger) and
                            ``or`` (nominal OR alternative MET paths), for
                            stages ``trigN1`` (all selections except the
                            trigger) and ``trigN1_noHTMiss`` (also without
                            htmiss_gt_300 and search_bin_valid).
* ``CRD_HLTAvailable``      [path] events in chunks where the HLT branch
                            exists (missing paths are treated as not fired).
* ``CRD_Consistency``       [check] built-in cross-checks; the mismatch bins
                            must be zero:
                            ``jvm_flag_mismatch`` (any(vetoMapHit) != not
                            jet_veto_map), ``bjv_flag_mismatch`` (production
                            ``bad_jet_veto_mask``, including its malformed-jet
                            check, != bad_jet_veto), ``mindphi_mismatch``
                            (event minDelta-phi != min of the production
                            DeltaPhiHTMissJet1-4 columns), ``mindphi_jet_mismatch``
                            (Delta-phi of the selected minimum-Delta-phi jet !=
                            event minDelta-phi), ``events`` (all events).

Minimum-Delta-phi study (2026-11-29).  minDelta-phi is the event-level
minimum |Delta-phi(jet, HTmiss)| over the (up to) four leading goodJets of
the production Delta-phi selection, ordered by calibrated pT
(``leading_jets``); the jet attaining it is the "minimum-Delta-phi jet".
Every jet is filled at its EVENT's minDelta-phi, not at its own Delta-phi.
Axis: 63 bins of 0.05 over [0, 3.15) (the whole physical range [0, pi]).

* ``CRD_JetEtaPhiMinDPhi``  [stage, jetset, eta, phi, mindphi] jets, stages
                            jvmN1 / nom / jvmRemoved; jetset ``htmissJet``,
                            ``minDPhiJet`` (exactly one per event),
                            ``vetoHit`` (Jet.vetoMapHit) and
                            ``vetoCandidate``.  Summed over mindphi it equals
                            CRD_JetEtaPhi / CRD_JetEtaPhiVetoHit.  Dense
                            Double storage: 12 x 84 x 74 x 65 bins (flow
                            included; the category axes have no overflow
                            bin), ~39 MB per pipeline and chunk.  Unlimited
                            storage is not used: any view() (e.g. the
                            framework's approxSize) converts it to double.
* ``CRD_MinDPhi``           [stage, mindphi] events, same stages.

Kinematic correlations at the nominal stage only (2026-11-29), 25 GeV bins
over [0, 1500) GeV with flow bins.  MET definitions: ``PuppiMET_Type1``
(PuppiMET.pt, the recomputed Type-1 PUPPI MET of the analysis),
``PuppiMET_NanoAOD`` (PuppiMET.pt_nano, as stored), ``PFMET``, ``CaloMET``.

* ``CRD_METvsHTMiss``       [met, htmiss, met_pt] events.
* ``CRD_METvsHT``           [met, ht, met_pt] events.
* ``CRD_HTMissVsHT``        [ht, htmiss] events.
"""

from __future__ import annotations

import gzip
import json

import awkward as ak
import hist
import numpy as np
from attrs import define, field

from analyzer.core.analysis_modules import AnalyzerModule
from analyzer.core.columns import Column, addSelection
from analyzer.core.results import Histogram
from analyzer.modules.common.hadronic_susy import (
    HTMissDeltaPhiSelection,
    bad_jet_veto_mask,
    delta_phi,
    leading_jets,
)
from analyzer.modules.common.jets import (
    jet_veto_map_candidates,
    jet_veto_map_hits,
    load_correction,
)

STAGES = ("pre", "jvmN1", "bjvN1", "nom", "jvmRemoved", "bjvRemoved")
TRIG_STAGES = ("trigN1", "trigN1_noHTMiss")

# Ratio binning: 0.02 up to 2, 0.1 up to 5 (edge exactly at 5, the Run-2
# PFMET/CaloMET cut), 0.5 up to 10, 5 up to 50; overflow above 50.
RATIO_EDGES = np.unique(
    np.round(
        np.concatenate(
            [
                np.arange(0.0, 2.0, 0.02),
                np.arange(2.0, 5.0, 0.1),
                np.arange(5.0, 10.0, 0.5),
                np.arange(10.0, 50.0 + 1e-9, 5.0),
            ]
        ),
        6,
    )
)
MAGNITUDE_EDGES = np.arange(0.0, 2000.0 + 1e-9, 25.0)
NJET_EDGES = np.arange(-0.5, 13.5 + 1e-9, 1.0)
BADJET_PT_EDGES = np.array(
    [30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 300, 400, 500, 700, 1000, 1500, 2500],
    dtype=float,
)
BADJET_ETA_EDGES = np.linspace(-5.0, 5.0, 51)
DPHI_EDGES = np.linspace(0.0, np.pi, 33)
COUNT_EDGES = np.arange(-0.5, 10.5 + 1e-9, 1.0)
TRIG_HTMISS_EDGES = np.concatenate(
    [np.arange(0.0, 600.0, 25.0), np.arange(600.0, 1000.0 + 1e-9, 100.0)]
)
TRIG_HT_EDGES = np.array([0, 300, 500, 750, 1000, 1250, 1500, 2000, 3000], dtype=float)

# minDelta-phi study.  Explicit edges (not Regular) so that an edge value such
# as 0.50 falls deterministically into the bin starting at it.
MINDPHI_STAGES = ("jvmN1", "nom", "jvmRemoved")
MINDPHI_JETSETS = ("htmissJet", "minDPhiJet", "vetoHit", "vetoCandidate")
MINDPHI_EDGES = np.round(np.arange(64) * 0.05, 2)  # 0, 0.05, ..., 3.15
MAX_DPHI_JETS = 4  # leading goodJets of the production Delta-phi selection

# Kinematic correlations (nominal stage).
KIN_EDGES = np.arange(0.0, 1500.0 + 1e-9, 25.0)
KIN_MET = {
    "PuppiMET_Type1": "PuppiMET.pt",
    "PuppiMET_NanoAOD": "PuppiMET.pt_nano",
    "PFMET": "PFMET.pt",
    "CaloMET": "CaloMET.pt",
}

MET_COLUMNS = {
    "PFMET": "PFMET.pt",
    "PuppiMET": "PuppiMET.pt",
    "CaloMET": "CaloMET.pt",
}
RATIOS = (("PFMET_over_CaloMET", "PFMET"), ("PuppiMET_over_CaloMET", "PuppiMET"))
MAG_PAIRS = (("PFMET_vs_CaloMET", "PFMET"), ("PuppiMET_vs_CaloMET", "PuppiMET"))

REFERENCE_PATHS = ("PFHT1050", "PFHT890", "PFHT780")
ALTERNATIVE_MET_PATHS = (
    "PFMET120_PFMHT120_IDTight",
    "PFMET120_PFMHT120_IDTight_PFHT60",
    "PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60",
    "PFMETNoMu120_PFMHTNoMu120_IDTight_FilterHF",
    "PFMETNoMu110_PFMHTNoMu110_IDTight_FilterHF",
)

_MAP_CACHE: dict = {}


def _veto_map(metadata):
    """(correctionlib correction, eta edges, phi edges) for the era's map."""
    info = metadata["era"]["jet_veto_map"]
    key = (info["file"], info["name"])
    if key not in _MAP_CACHE:
        corr = load_correction(info["file"], info["name"])
        opener = gzip.open if info["file"].endswith(".gz") else open
        with opener(info["file"], "rt") as handle:
            payload = json.load(handle)
        (entry,) = [c for c in payload["corrections"] if c["name"] == info["name"]]
        (node,) = [x["value"] for x in entry["data"]["content"] if x["key"] == "jetvetomap"]
        if node["inputs"] != ["eta", "phi"]:
            raise RuntimeError(f"Unexpected veto map inputs {node['inputs']}")
        eta_edges, phi_edges = (np.asarray(e, dtype=float) for e in node["edges"])
        _MAP_CACHE[key] = (corr, eta_edges, phi_edges)
    return _MAP_CACHE[key]


def _is_mc(metadata):
    sample_type = metadata.get("sample_type")
    return getattr(sample_type, "value", sample_type) == "MC"


def min_delta_phi_jet(jets, htmiss_phi, max_jets=MAX_DPHI_JETS):
    """(minDelta-phi per event as float64 numpy, the jet attaining it).

    Same jets, order and Delta-phi expression as the production
    ``leading_jet_delta_phi`` (``leading_jets`` + ``delta_phi(htmiss_phi,
    jet phi)``); events with fewer than ``max_jets`` jets use the jets they
    have.  Events without jets give NaN and a None jet.
    """
    lead = leading_jets(jets, max_jets)
    dphi = delta_phi(htmiss_phi, lead.phi)
    at = ak.argmin(dphi, axis=1, keepdims=True)
    mindphi = ak.to_numpy(ak.fill_none(ak.firsts(dphi[at]), np.nan)).astype(float)
    return mindphi, ak.firsts(lead[at])


def _total_weight(columns, n):
    if "Weights" not in columns.fields or not columns["Weights"].fields:
        return np.ones(n, dtype=float)
    weights = columns["Weights"]
    fields = iter(weights.fields)
    result = weights[next(fields)]
    for name in fields:
        result = result * weights[name]
    return ak.to_numpy(result).astype(float)


@define
class InvertedHTMissDeltaPhiSelection(HTMissDeltaPhiSelection):
    """``htmiss_dphi_inverted`` = NOT(production htmiss_dphi).

    The expression is the production ``HTMissDeltaPhiSelection.run`` one,
    line for line, negated (the framework does not allow reading back the
    parent's output column).  The smoke test checks event by event that this
    selection and the production ``htmiss_dphi`` partition the events passing
    every other cut.  With N_jets >= 2 this is the SUS-19-006 inversion: at
    least one of the two (N_jets = 2), three (3) or four (>= 4) leading
    goodJets fails its Delta-phi requirement (missing jets have NaN
    Delta-phi, which never passes).
    """

    selection_name: str = "htmiss_dphi_inverted"

    def run(self, columns, params):
        njet = columns[self.njet_col]
        dphi1 = columns[Column(f"{self.dphi_prefix}1")]
        dphi2 = columns[Column(f"{self.dphi_prefix}2")]
        dphi3 = columns[Column(f"{self.dphi_prefix}3")]
        dphi4 = columns[Column(f"{self.dphi_prefix}4")]
        sel = (dphi1 > 0.5) & (dphi2 > 0.5)
        sel = sel & ((njet < 3) | (dphi3 > 0.3))
        sel = sel & ((njet < 4) | (dphi4 > 0.3))
        addSelection(columns, self.selection_name, ~sel)
        return columns, []


@define
class JetVetoMapJetFlags(AnalyzerModule):
    """Per-jet flags reproducing the production ``VetoMap`` decision.

    Uses the same functions as the production module
    (``jet_veto_map_candidates`` / ``jet_veto_map_hits`` in
    ``analyzer/modules/common/jets.py``) with ``max_abs_eta=None`` (production
    ``max_abs_eta: null``), so the two cannot diverge.
    ``Jet.vetoMapCandidate``: pT > 15, TightLepVeto bit (0b100) of the
    recomputed ``jetId``, chEmEF + neEmEF < 0.9, any |eta|.
    ``Jet.vetoMapHit``: candidate in a vetoed cell of the era's
    ``jetvetomap`` (or with malformed eta/phi).  The event-level production
    decision is ``jet_veto_map = not any(Jet.vetoMapHit)``;
    ``CRDetectorDiagnostic`` counts any disagreement.
    """

    input_col: Column = field(factory=lambda: Column("Jet"))
    veto_type: str = "jetvetomap"

    def run(self, columns, params):
        corr, _, _ = _veto_map(columns.metadata)
        jets = columns[self.input_col]
        candidate = jet_veto_map_candidates(jets, max_abs_eta=None)
        columns[self.input_col + "vetoMapCandidate"] = candidate
        columns[self.input_col + "vetoMapHit"] = jet_veto_map_hits(
            corr, self.veto_type, jets, candidate
        )
        return columns, []

    def preloadForMeta(self, metadata):
        _veto_map(metadata)

    def inputs(self, metadata):
        return [self.input_col]

    def outputs(self, metadata):
        return [self.input_col + "vetoMapCandidate", self.input_col + "vetoMapHit"]


@define
class CRDetectorDiagnostic(AnalyzerModule):
    """Stage histograms for jet veto map, bad-jet veto, MET ratios, trigger,
    minDelta-phi-binned jet maps and nominal kinematic correlations."""

    jvm_selection: str = "jet_veto_map"
    bjv_selection: str = "bad_jet_veto"
    trigger_selection: str = "met_mht_trigger"
    htmiss_selections: list[str] = field(
        factory=lambda: ["htmiss_gt_300", "search_bin_valid"]
    )
    jet_col: Column = field(factory=lambda: Column("Jet"))
    htmiss_jet_col: Column = field(factory=lambda: Column("htmissJet"))
    njet_col: Column = field(factory=lambda: Column("NJet"))
    ht_col: Column = field(factory=lambda: Column("HT"))
    htmiss_col: Column = field(factory=lambda: Column("HTMiss"))
    htmiss_phi_col: Column = field(factory=lambda: Column("HTMissPhi"))
    # Jets and production columns of the Delta-phi selection (HTMissDeltaPhi).
    dphi_jet_col: Column = field(factory=lambda: Column("goodJet"))
    dphi_prefix: str = "DeltaPhiHTMissJet"
    pass_field: str = "passIDOrExempt"
    bad_jet_min_pt: float = 30.0
    bad_jet_max_abs_eta: float = 5.0

    def _dphi_cols(self):
        return [Column(f"{self.dphi_prefix}{i}") for i in range(1, MAX_DPHI_JETS + 1)]

    def inputs(self, metadata):
        met = dict.fromkeys([*MET_COLUMNS.values(), *KIN_MET.values()])
        return [
            Column("Selection"),
            Column("Weights"),
            Column("HLT"),
            self.jet_col,
            self.htmiss_jet_col,
            self.dphi_jet_col,
            self.njet_col,
            self.ht_col,
            self.htmiss_col,
            self.htmiss_phi_col,
            *self._dphi_cols(),
            *[Column(c) for c in met],
        ]

    def outputs(self, metadata):
        return []

    # ------------------------------------------------------------------
    def _stage_masks(self, columns):
        names = list(columns.pipeline_data.get("Selections", {}))
        required = [self.jvm_selection, self.bjv_selection, self.trigger_selection]
        required += list(self.htmiss_selections)
        missing = [x for x in required if x not in names]
        if missing:
            raise RuntimeError(
                f"CRDetectorDiagnostic: selections {missing} not in pipeline {names}"
            )

        def sel(name):
            return ak.to_numpy(columns[Column(("Selection", name))]).astype(bool)

        values = {name: sel(name) for name in names}
        n = len(values[names[0]])

        def all_except(excluded):
            mask = np.ones(n, dtype=bool)
            for name in names:
                if name not in excluded:
                    mask &= values[name]
            return mask

        jvm, bjv = values[self.jvm_selection], values[self.bjv_selection]
        stages = {
            "pre": all_except({self.jvm_selection, self.bjv_selection}),
            "jvmN1": all_except({self.jvm_selection}),
            "bjvN1": all_except({self.bjv_selection}),
            "nom": all_except(set()),
        }
        stages["jvmRemoved"] = stages["jvmN1"] & ~jvm
        stages["bjvRemoved"] = stages["bjvN1"] & ~bjv
        trig = {
            "trigN1": all_except({self.trigger_selection}),
            "trigN1_noHTMiss": all_except(
                {self.trigger_selection, *self.htmiss_selections}
            ),
        }
        return n, stages, trig, values

    # ------------------------------------------------------------------
    def run(self, columns, params):
        metadata = columns.metadata
        storage = hist.storage.Weight() if _is_mc(metadata) else hist.storage.Double()
        _, eta_edges, phi_edges = _veto_map(metadata)

        n, stages, trig_stages, sel_values = self._stage_masks(columns)
        weights = _total_weight(columns, n)

        stage_ax = hist.axis.StrCategory(list(STAGES), name="stage")
        eta_ax = hist.axis.Variable(eta_edges, name="eta", label=r"Jet $\eta$")
        phi_ax = hist.axis.Variable(phi_edges, name="phi", label=r"Jet $\phi$")

        h_etaphi = hist.Hist(
            stage_ax,
            hist.axis.StrCategory(["vetoCandidate", "htmissJet"], name="jetset"),
            eta_ax,
            phi_ax,
            storage=storage,
        )
        h_hit = hist.Hist(stage_ax, eta_ax, phi_ax, storage=storage)
        h_nhit = hist.Hist(stage_ax, hist.axis.Variable(COUNT_EDGES, name="n"), storage=storage)
        h_njet = hist.Hist(
            stage_ax, hist.axis.Variable(NJET_EDGES, name="njet", label="$N_{jets}$"), storage=storage
        )
        h_bad_pt = hist.Hist(stage_ax, hist.axis.Variable(BADJET_PT_EDGES, name="pt"), storage=storage)
        h_bad_eta = hist.Hist(stage_ax, hist.axis.Variable(BADJET_ETA_EDGES, name="eta"), storage=storage)
        h_bad_dphi = hist.Hist(stage_ax, hist.axis.Variable(DPHI_EDGES, name="dphi"), storage=storage)
        h_nbad = hist.Hist(stage_ax, hist.axis.Variable(COUNT_EDGES, name="n"), storage=storage)
        h_ratio = hist.Hist(
            hist.axis.StrCategory([r for r, _ in RATIOS], name="ratio"),
            stage_ax,
            hist.axis.Variable(RATIO_EDGES, name="value"),
            storage=storage,
        )
        h_ratio_invalid = hist.Hist(
            hist.axis.StrCategory([r for r, _ in RATIOS], name="ratio"), stage_ax, storage=storage
        )
        h_mag = hist.Hist(
            hist.axis.StrCategory([p for p, _ in MAG_PAIRS], name="pair"),
            stage_ax,
            hist.axis.Variable(MAGNITUDE_EDGES, name="calomet", label="CaloMET [GeV]"),
            hist.axis.Variable(MAGNITUDE_EDGES, name="other", label="PF or PUPPI MET [GeV]"),
            storage=storage,
        )
        h_trig = hist.Hist(
            hist.axis.StrCategory(list(REFERENCE_PATHS), name="ref"),
            hist.axis.StrCategory(["all", "nominal", "or"], name="num"),
            hist.axis.StrCategory(list(TRIG_STAGES), name="stage"),
            hist.axis.Variable(TRIG_HTMISS_EDGES, name="htmiss"),
            hist.axis.Variable(TRIG_HT_EDGES, name="ht"),
            storage=storage,
        )
        h_hlt = hist.Hist(
            hist.axis.StrCategory(list(REFERENCE_PATHS + ALTERNATIVE_MET_PATHS), name="path"),
            storage=hist.storage.Double(),
        )
        h_check = hist.Hist(
            hist.axis.StrCategory(
                ["events", "jvm_flag_mismatch", "bjv_flag_mismatch",
                 "mindphi_mismatch", "mindphi_jet_mismatch"],
                name="check",
            ),
            storage=hist.storage.Double(),
        )

        # minDelta-phi study.  Category axes without overflow bins: the
        # 5D jet histogram is the largest output of the module.
        md_stage_ax = hist.axis.StrCategory(list(MINDPHI_STAGES), name="stage", overflow=False)
        md_ax = hist.axis.Variable(MINDPHI_EDGES, name="mindphi", label=r"Event min$\Delta\phi$")
        h_md_jets = hist.Hist(
            md_stage_ax,
            hist.axis.StrCategory(list(MINDPHI_JETSETS), name="jetset", overflow=False),
            eta_ax,
            phi_ax,
            md_ax,
            storage=storage,
        )
        h_md_events = hist.Hist(md_stage_ax, md_ax, storage=storage)

        # Kinematic correlations (nominal stage).
        met_def_ax = hist.axis.StrCategory(list(KIN_MET), name="met", overflow=False)
        kin = {
            name: hist.axis.Variable(KIN_EDGES, name=name, label=label)
            for name, label in (
                ("htmiss", r"$H_T^{miss}$ [GeV]"),
                ("ht", r"$H_T$ [GeV]"),
                ("met_pt", r"$p_T^{miss}$ [GeV]"),
            )
        }
        h_met_htmiss = hist.Hist(met_def_ax, kin["htmiss"], kin["met_pt"], storage=storage)
        h_met_ht = hist.Hist(met_def_ax, kin["ht"], kin["met_pt"], storage=storage)
        h_htmiss_ht = hist.Hist(kin["ht"], kin["htmiss"], storage=storage)

        # --- per-jet quantities -------------------------------------------
        jets = columns[self.jet_col]
        htmiss_jets = columns[self.htmiss_jet_col]
        candidate = jets.vetoMapCandidate
        hit = jets.vetoMapHit
        bad = (
            (jets.pt > self.bad_jet_min_pt)
            & (abs(jets.eta) < self.bad_jet_max_abs_eta)
            & ~jets[self.pass_field]
        )
        n_hit = ak.to_numpy(ak.sum(hit, axis=1))
        n_bad = ak.to_numpy(ak.sum(bad, axis=1))
        htmiss_phi = columns[self.htmiss_phi_col]
        mindphi, min_jet = min_delta_phi_jet(columns[self.dphi_jet_col], htmiss_phi)

        # Built-in consistency with the production event-level decisions.
        # The bad-jet veto is re-evaluated with the production function
        # itself (it also rejects malformed jets, which ``bad`` cannot see).
        jvm = sel_values[self.jvm_selection]
        bjv = sel_values[self.bjv_selection]
        bjv_ref = ak.to_numpy(
            bad_jet_veto_mask(jets, self.pass_field, self.bad_jet_min_pt, self.bad_jet_max_abs_eta)
        )
        production_min = np.fmin.reduce(
            np.stack([ak.to_numpy(columns[c]).astype(float) for c in self._dphi_cols()]), axis=0
        )
        # NaN-filled only after the (float32) arithmetic, as in production.
        min_jet_dphi = ak.to_numpy(
            ak.fill_none(delta_phi(htmiss_phi, min_jet.phi), np.nan)
        ).astype(float)

        def n_differ(a, b):
            """Events where a != b, NaN == NaN."""
            return float(np.sum(~((a == b) | (np.isnan(a) & np.isnan(b)))))

        h_check.fill(check="events", weight=float(n))
        h_check.fill(check="jvm_flag_mismatch", weight=float(np.sum((n_hit > 0) == jvm)))
        h_check.fill(check="bjv_flag_mismatch", weight=float(np.sum(bjv_ref != bjv)))
        h_check.fill(check="mindphi_mismatch", weight=n_differ(mindphi, production_min))
        h_check.fill(check="mindphi_jet_mismatch", weight=n_differ(min_jet_dphi, mindphi))

        njet = ak.to_numpy(columns[self.njet_col]).astype(float)
        ht = ak.to_numpy(columns[self.ht_col]).astype(float)
        htmiss = ak.to_numpy(columns[self.htmiss_col]).astype(float)

        met = {k: ak.to_numpy(columns[Column(v)]).astype(float) for k, v in MET_COLUMNS.items()}
        calo = met["CaloMET"]
        valid_den = np.isfinite(calo) & (calo > 0)

        def jet_fill(mask, selected, *getters):
            """Flatten jet quantities of events in mask, jets in selected."""
            sub = selected[mask]
            counts = ak.to_numpy(ak.sum(sub, axis=1))
            w = np.repeat(weights[mask], counts)
            return [ak.to_numpy(ak.flatten(g[mask][sub])) for g in getters] + [w]

        for stage in STAGES:
            mask = stages[stage]
            if not mask.any():
                continue
            w_evt = weights[mask]

            eta, phi, w = jet_fill(mask, candidate, jets.eta, jets.phi)
            h_etaphi.fill(stage=stage, jetset="vetoCandidate", eta=eta, phi=phi, weight=w)
            hj = htmiss_jets[mask]
            counts = ak.to_numpy(ak.num(hj, axis=1))
            h_etaphi.fill(
                stage=stage,
                jetset="htmissJet",
                eta=ak.to_numpy(ak.flatten(hj.eta)),
                phi=ak.to_numpy(ak.flatten(hj.phi)),
                weight=np.repeat(w_evt, counts),
            )
            eta, phi, w = jet_fill(mask, hit, jets.eta, jets.phi)
            h_hit.fill(stage=stage, eta=eta, phi=phi, weight=w)
            h_nhit.fill(stage=stage, n=n_hit[mask], weight=w_evt)

            h_njet.fill(stage=stage, njet=njet[mask], weight=w_evt)

            bad_dphi = delta_phi(jets.phi, htmiss_phi)
            pt, beta, dphi, w = jet_fill(mask, bad, jets.pt, jets.eta, bad_dphi)
            h_bad_pt.fill(stage=stage, pt=pt, weight=w)
            h_bad_eta.fill(stage=stage, eta=beta, weight=w)
            h_bad_dphi.fill(stage=stage, dphi=dphi, weight=w)
            h_nbad.fill(stage=stage, n=n_bad[mask], weight=w_evt)

            for ratio_name, num in RATIOS:
                with np.errstate(divide="ignore", invalid="ignore"):
                    value = np.where(valid_den, met[num] / np.where(valid_den, calo, 1.0), np.nan)
                good = mask & np.isfinite(value)
                invalid = mask & ~np.isfinite(value)
                h_ratio.fill(ratio=ratio_name, stage=stage, value=value[good], weight=weights[good])
                if invalid.any():
                    h_ratio_invalid.fill(
                        ratio=ratio_name, stage=stage, weight=float(np.sum(weights[invalid]))
                    )
            for pair_name, other in MAG_PAIRS:
                h_mag.fill(
                    pair=pair_name, stage=stage, calomet=calo[mask], other=met[other][mask], weight=w_evt
                )

        # --- minDelta-phi study -------------------------------------------
        # Every jet is filled at its event's minDelta-phi.
        jet_mindphi = ak.broadcast_arrays(mindphi, jets.pt)[0]
        htmiss_mindphi = ak.broadcast_arrays(mindphi, htmiss_jets.pt)[0]
        all_htmiss = ak.ones_like(htmiss_jets.pt, dtype=bool)
        min_jet_eta = ak.to_numpy(ak.fill_none(min_jet.eta, np.nan)).astype(float)
        min_jet_phi = ak.to_numpy(ak.fill_none(min_jet.phi, np.nan)).astype(float)
        has_min_jet = ~np.isnan(mindphi)
        for stage in MINDPHI_STAGES:
            mask = stages[stage]
            if not mask.any():
                continue
            h_md_events.fill(stage=stage, mindphi=mindphi[mask], weight=weights[mask])
            for jetset, collection, selected, md in (
                ("htmissJet", htmiss_jets, all_htmiss, htmiss_mindphi),
                ("vetoHit", jets, hit, jet_mindphi),
                ("vetoCandidate", jets, candidate, jet_mindphi),
            ):
                eta, phi, md_j, w = jet_fill(mask, selected, collection.eta, collection.phi, md)
                h_md_jets.fill(stage=stage, jetset=jetset, eta=eta, phi=phi, mindphi=md_j, weight=w)
            one = mask & has_min_jet
            h_md_jets.fill(stage=stage, jetset="minDPhiJet", eta=min_jet_eta[one],
                           phi=min_jet_phi[one], mindphi=mindphi[one], weight=weights[one])

        # --- kinematic correlations (nominal stage) ------------------------
        nom = stages["nom"]
        w_nom = weights[nom]
        met_kin = {k: ak.to_numpy(columns[Column(v)]).astype(float) for k, v in KIN_MET.items()}
        for name, values in met_kin.items():
            h_met_htmiss.fill(met=name, htmiss=htmiss[nom], met_pt=values[nom], weight=w_nom)
            h_met_ht.fill(met=name, ht=ht[nom], met_pt=values[nom], weight=w_nom)
        h_htmiss_ht.fill(ht=ht[nom], htmiss=htmiss[nom], weight=w_nom)

        # --- trigger efficiency -------------------------------------------
        hlt = columns["HLT"]
        hlt_fields = set(hlt.fields)

        def path(name):
            if name in hlt_fields:
                h_hlt.fill(path=name, weight=float(n))
                return ak.to_numpy(hlt[name]).astype(bool)
            return np.zeros(n, dtype=bool)

        nominal = sel_values[self.trigger_selection]
        alternative = np.zeros(n, dtype=bool)
        for name in ALTERNATIVE_MET_PATHS:
            alternative |= path(name)
        trig_or = nominal | alternative
        for ref_name in REFERENCE_PATHS:
            ref = path(ref_name)
            for stage, smask in trig_stages.items():
                base = smask & ref
                for num, nmask in (("all", base), ("nominal", base & nominal), ("or", base & trig_or)):
                    if nmask.any():
                        h_trig.fill(
                            ref=ref_name, num=num, stage=stage,
                            htmiss=htmiss[nmask], ht=ht[nmask], weight=weights[nmask],
                        )

        return columns, [
            Histogram("CRD_JetEtaPhi", axes=[], histogram=h_etaphi),
            Histogram("CRD_JetEtaPhiVetoHit", axes=[], histogram=h_hit),
            Histogram("CRD_NVetoHitJets", axes=[], histogram=h_nhit),
            Histogram("CRD_JetN", axes=[], histogram=h_njet),
            Histogram("CRD_BadJetPt", axes=[], histogram=h_bad_pt),
            Histogram("CRD_BadJetEta", axes=[], histogram=h_bad_eta),
            Histogram("CRD_BadJetDPhiHTMiss", axes=[], histogram=h_bad_dphi),
            Histogram("CRD_NBadJets", axes=[], histogram=h_nbad),
            Histogram("CRD_METRatio", axes=[], histogram=h_ratio),
            Histogram("CRD_METRatioInvalid", axes=[], histogram=h_ratio_invalid),
            Histogram("CRD_METMagnitude", axes=[], histogram=h_mag),
            Histogram("CRD_TrigEff", axes=[], histogram=h_trig),
            Histogram("CRD_HLTAvailable", axes=[], histogram=h_hlt),
            Histogram("CRD_Consistency", axes=[], histogram=h_check),
            Histogram("CRD_JetEtaPhiMinDPhi", axes=[], histogram=h_md_jets),
            Histogram("CRD_MinDPhi", axes=[], histogram=h_md_events),
            Histogram("CRD_METvsHTMiss", axes=[], histogram=h_met_htmiss),
            Histogram("CRD_METvsHT", axes=[], histogram=h_met_ht),
            Histogram("CRD_HTMissVsHT", axes=[], histogram=h_htmiss_ht),
        ]
