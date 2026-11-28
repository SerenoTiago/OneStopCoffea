"""Nominal Type-1 PUPPI MET from raw PUPPI MET and the recalibrated AK4 jets.

Prescriptions (2026-11-27; details and sources in the local investigation
report ``docs/investigations/type1_met_calibration_2026-11-27.md``):

* JMAR MET corrections: Type-1 propagation of the jet energy corrections is
  mandatory; it must use the same JEC as the jets; on NanoAOD it starts from
  raw MET and uses both ``Jet`` and ``CorrT1METJet``.  JER propagation is
  optional: **not done here** (analysis decision; see below).
* JERC Type-1 worked example: per jet, muon-subtracted raw pT
  ``pt_raw * (1 - muonSubtrFactor)``, L1 and the full chain evaluated on it,
  selection ``pT(full) > 15``, ``abs(eta) < 5.2``, EM fraction cut, and
  ``MET -= (pT(full) - pT(L1)) * (cos, sin)(phi + muonSubtrDeltaPhi)``.
* CMSSW_15_0_2 (``PFJetMETcorrInputProducerT``, ``JetCleanerForType1METT``,
  NanoAOD ``jetsAK4_Puppi_cff``): muons passing ``isGlobalMuon |
  isStandAloneMuon`` are subtracted from the raw jet four-momentum, so the
  correction is projected on the muon-subtracted direction; jets with EM
  fraction > 0.9 are skipped; the corrected muon-subtracted pT must exceed
  15 GeV.  ``Jet`` (corrected pT > 15 with the production JEC) and
  ``CorrT1METJet`` (``pt < 15 && abs(eta) < 9.9``) partition one collection.

Implementation, per jet of ``Jet`` (all jets, before any analysis selection;
raw pT from the NanoAOD values preserved by ``NominalJetCalibration``) and of
``CorrT1METJet`` (stored raw pT):

    pt_nomu   = pt_raw * (1 - muonSubtrFactor)
    c, c1     = compound JEC and L1FastJet factors (E1 payloads, rho and
                event-by-event data run) of the full jet: JetPt = pt_raw,
                original eta / phi / area (``jec_evaluation="full_jet"``)
    pt_corr   = c * pt_nomu,  pt_l1 = c1 * pt_nomu
    pass      = pt_corr > 15 and abs(eta) < 5.2 and EM fraction <= 0.9
    phi_nomu  = wrap(phi + muonSubtrDeltaPhi)
    MET_xy    = RawPuppiMET_xy - sum_pass (pt_corr - pt_l1) * (cos, sin)(phi_nomu)

JEC evaluation point (analysis choice, 2026-11-27): ``full_jet`` (default,
nominal) is the verified CMSSW central-production convention -- MiniAOD's
``PFJetMETcorrInputProducerT`` with ``PATJetCorrExtractor`` scales the
muon-subtracted raw four-momentum by the full jet's correction factor --
so only the payload is updated while the central Type-1 algorithm is kept;
the embedded-calibration closure supports it.  For ``Jet`` this factor
equals ``NominalJetCalibration``'s ``jecFactor``.  ``muon_subtracted`` is the
JERC NanoAOD worked example (factors evaluated at JetPt = pt_nomu); it is kept
as a tested alternative pending JERC clarification.

The EM-fraction cut follows CMSSW (skip if > 0.9); the JERC text writes
"< 0.9".  NanoAOD stores the fractions with ~10 mantissa bits, so jets at
0.9 are ambiguous either way (closure note in the report).  The payload's
eta range ends at 5.191 (factor 1.0 beyond, i.e. zero correction); no
extra acceptance is imposed.

No JER: the realised JER smearing of the ordinary jets is not propagated
(``jer_propagation`` must stay False).  The threshold uses the JEC-only
muon-subtracted pT.

Zero hadronic momentum (``muonSubtrFactor == 1``) contributes nothing.
Malformed inputs (non-finite values, negative muon-subtracted or raw pT,
phi beyond +-pi) make the event's MET NaN (counted, logged); the
``FiniteMETFilter`` selection rejects such events.  Non-finite raw MET
likewise gives NaN.

Outputs: ``PuppiMET.pt``/``phi`` (recomputed; ``pt_nano``/``phi_nano`` are the
stored values, set aside by ``NominalJetCalibration``), and per-jet
``TYPE1_FIELDS`` on ``Jet`` and ``CorrT1METJet`` (same jet order, so object
identity and provenance are kept).  ``RawPuppiMET``, ``PFMET`` and
``CaloMET`` are not touched.

FastSim (``fastsim: true``): NN-refined jets and PUPPI MET are left unchanged,
like ``NominalJetCalibration``.
"""

from __future__ import annotations

import logging

import awkward as ak
import numpy as np
from attrs import define, field

from analyzer.core.analysis_modules import AnalyzerModule
from analyzer.core.columns import Column, addSelection
from analyzer.modules.common.jet_calibration import (
    CALIBRATION_FIELDS,
    PHI_TOLERANCE,
    _flat,
    _is_data,
    jec_factors,
    jec_keys,
    load_corrections,
)

logger = logging.getLogger("analyzer.modules")

TYPE1_MIN_PT = 15.0
TYPE1_MAX_ABS_ETA = 5.2
TYPE1_MAX_EM_FRACTION = 0.9
JEC_EVALUATION = ("muon_subtracted", "full_jet")

# Per-jet fields written on Jet and CorrT1METJet.
TYPE1_FIELDS = (
    "type1PtRawNoMu",  # muon-subtracted raw pT
    "type1JecFactor",  # full JEC factor applied to it
    "type1JecL1Factor",  # L1FastJet factor
    "type1PtCorr",  # corrected muon-subtracted pT (threshold quantity)
    "type1PtL1",  # L1-corrected muon-subtracted pT
    "type1PhiNoMu",  # projection azimuth
    "type1Pass",  # enters the Type-1 sum
    "type1DeltaPt",  # pt_corr - pt_l1 if pass else 0 (NaN if malformed)
)


def wrap_phi(phi):
    return (np.asarray(phi, dtype=np.float64) + np.pi) % (2 * np.pi) - np.pi


def type1_jet_terms(
    cset, keys, pt_raw, eta, phi, area, rho, em_fraction, muon_subtr_factor,
    muon_subtr_dphi, run=None, jec_evaluation="full_jet",
    min_pt=TYPE1_MIN_PT, max_abs_eta=TYPE1_MAX_ABS_ETA, max_em=TYPE1_MAX_EM_FRACTION,
):
    """Per-jet Type-1 quantities (dict of flat float64 arrays, ``TYPE1_FIELDS``
    names) and the malformed-input mask, for flat input arrays."""
    if jec_evaluation not in JEC_EVALUATION:
        raise ValueError(f"jec_evaluation must be one of {JEC_EVALUATION}, got {jec_evaluation!r}")
    f64 = lambda x: np.asarray(x, dtype=np.float64)  # noqa: E731
    pt_raw, eta, phi, area, rho = map(f64, (pt_raw, eta, phi, area, rho))
    em, msf, dphi = map(f64, (em_fraction, muon_subtr_factor, muon_subtr_dphi))
    pt_nomu = pt_raw * (1.0 - msf)
    finite = np.logical_and.reduce([np.isfinite(x) for x in (pt_raw, eta, phi, area, rho, em, msf, dphi)])
    malformed = ~finite | (pt_raw < 0) | (pt_nomu < 0) | (np.abs(phi) > np.pi + PHI_TOLERANCE)
    good = ~malformed
    zero = good & (pt_nomu == 0)  # legitimate: the jet is entirely muons
    evaluate = good & ~zero
    pt_eval = pt_nomu if jec_evaluation == "muon_subtracted" else pt_raw
    n = len(pt_raw)
    full, l1 = np.ones(n), np.ones(n)
    if n:
        sel = evaluate
        f, c1, ok = jec_factors(
            cset, keys, np.where(sel, eta, 0.0), np.where(sel, phi, 0.0),
            np.where(sel, pt_eval, 1.0), np.where(sel, area, 0.0), np.where(sel, rho, 0.0),
            run, max_abs_eta=np.inf,
        )
        bad = sel & (~ok | ~np.isfinite(f) | ~np.isfinite(c1))
        malformed |= bad
        full = np.where(evaluate & ~bad, f, np.where(zero, 1.0, np.nan))
        l1 = np.where(evaluate & ~bad, c1, np.where(zero, 1.0, np.nan))
    pt_corr = full * pt_nomu
    pt_l1 = l1 * pt_nomu
    passed = ~malformed & ~zero & (pt_corr > min_pt) & (np.abs(eta) < max_abs_eta) & ~(em > max_em)
    delta = np.where(malformed, np.nan, np.where(passed, pt_corr - pt_l1, 0.0))
    out = dict(
        type1PtRawNoMu=pt_nomu, type1JecFactor=full, type1JecL1Factor=l1,
        type1PtCorr=pt_corr, type1PtL1=pt_l1, type1PhiNoMu=wrap_phi(np.where(finite, phi + dphi, np.nan)),
        type1Pass=passed, type1DeltaPt=delta,
    )
    return out, malformed


def type1_met(raw_pt, raw_phi, delta_per_event, phi_per_event):
    """(pt, phi) of RawMET - sum(delta * (cos, sin)(phi)) per event (float64).

    ``delta_per_event``/``phi_per_event``: lists of jagged arrays (one per jet
    collection).  A NaN contribution or a non-finite raw MET gives NaN pt and
    phi."""
    raw_pt = np.asarray(raw_pt, dtype=np.float64)
    raw_phi = np.asarray(raw_phi, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        mx = raw_pt * np.cos(raw_phi)
        my = raw_pt * np.sin(raw_phi)
    for d, ph in zip(delta_per_event, phi_per_event):
        mx = mx - ak.to_numpy(ak.sum(d * np.cos(ph), axis=1))
        my = my - ak.to_numpy(ak.sum(d * np.sin(ph), axis=1))
    ok = np.isfinite(mx) & np.isfinite(my)
    return np.where(ok, np.hypot(mx, my), np.nan), np.where(ok, np.arctan2(my, mx), np.nan)


@define
class Type1PuppiMET(AnalyzerModule):
    """Recompute Type-1 PUPPI MET with the jet calibration of
    ``NominalJetCalibration``; see the module docstring.

    ``enabled`` must equal the preceding ``NominalJetCalibration`` switch and
    ``fastsim`` its FastSim flag: a mismatch raises.  ``jer_propagation`` is a
    placeholder for a future correlated JER propagation (not implemented).
    """

    jet_col: Column = field(factory=lambda: Column("Jet"))
    lowpt_jet_col: Column = field(factory=lambda: Column("CorrT1METJet"))
    raw_met_col: Column = field(factory=lambda: Column("RawPuppiMET"))
    met_col: Column = field(factory=lambda: Column("PuppiMET"))
    enabled: bool = False
    fastsim: bool = False
    jer_propagation: bool = False
    jec_evaluation: str = "full_jet"
    jet_type: str = "AK4"

    def _active(self, metadata):
        return self.enabled and not self.fastsim

    def run(self, columns, params):
        metadata = columns.metadata
        if self.jer_propagation:
            raise NotImplementedError(
                "Type1PuppiMET: JER propagation to MET is deferred (jer_propagation must be False)"
            )
        if self.jec_evaluation not in JEC_EVALUATION:
            raise ValueError(f"jec_evaluation must be one of {JEC_EVALUATION}")
        jets = columns[self.jet_col]
        met = columns[self.met_col]
        recalibrated = "pt_raw" in jets.fields
        superseded = "pt" not in met.fields
        if not self.enabled or self.fastsim:
            if recalibrated or superseded:
                raise RuntimeError(
                    "Type1PuppiMET: the jets were recalibrated by NominalJetCalibration "
                    "but Type-1 MET propagation is disabled (or fastsim=True); enable it "
                    "consistently with NominalJetCalibration"
                )
            if self.fastsim and (_is_data(metadata) or "pt_unrefined" not in jets.fields):
                raise RuntimeError(
                    "Type1PuppiMET: fastsim=True but the sample is data or has no "
                    "NN-refined jets (Jet_pt_unrefined)"
                )
            return columns, []
        if "pt_unrefined" in jets.fields:
            raise RuntimeError(
                "Type1PuppiMET: NN-refined (FastSim) jets found but fastsim=False"
            )
        if not (recalibrated and superseded):
            raise RuntimeError(
                "Type1PuppiMET is enabled but the jets were not recalibrated by an "
                "enabled NominalJetCalibration (missing Jet.pt_raw / stored PuppiMET "
                "not superseded)"
            )
        missing = [c for c in CALIBRATION_FIELDS if c not in jets.fields]
        if missing:
            raise RuntimeError(f"Type1PuppiMET: jets lack calibration fields {missing}")
        is_data = _is_data(metadata)
        p = metadata["era"]["jet_corrections"]
        rho = columns[Column(p["rho_col"])]
        run = columns[Column("run")] if is_data else None
        lowpt = columns[self.lowpt_jet_col]
        raw = columns[self.raw_met_col]
        cset = load_corrections(p["files"][self.jet_type])
        keys = jec_keys(metadata, is_data, self.jet_type)

        jet_inputs = dict(
            pt_raw=jets.pt_raw, eta=jets.eta, phi=jets.phi, area=jets.area,
            em_fraction=ak.values_astype(jets.chEmEF, np.float64) + ak.values_astype(jets.neEmEF, np.float64),
            muon_subtr_factor=jets.muonSubtrFactor, muon_subtr_dphi=jets.muonSubtrDeltaPhi,
        )
        low_inputs = dict(
            pt_raw=lowpt.rawPt, eta=lowpt.eta, phi=lowpt.phi, area=lowpt.area,
            em_fraction=lowpt.EmEF, muon_subtr_factor=lowpt.muonSubtrFactor,
            muon_subtr_dphi=lowpt.muonSubtrDeltaPhi,
        )
        outs, deltas, phis, n_bad = {}, [], [], 0
        for name, coll, inp in (("jets", jets, jet_inputs), ("lowpt", lowpt, low_inputs)):
            counts = ak.num(coll.eta, axis=1)
            per_jet = lambda evt: _flat(ak.broadcast_arrays(evt, coll.eta)[0])  # noqa: E731
            terms, bad = type1_jet_terms(
                cset, keys, **{k: _flat(v) for k, v in inp.items()}, rho=per_jet(rho),
                run=per_jet(run) if is_data else None, jec_evaluation=self.jec_evaluation,
            )
            n_bad += int(bad.sum())
            jag = {k: ak.unflatten(v, counts) for k, v in terms.items()}
            out = coll
            for k in TYPE1_FIELDS:
                out = ak.with_field(out, jag[k], k)
            outs[name] = out
            deltas.append(jag["type1DeltaPt"])
            phis.append(jag["type1PhiNoMu"])
        pt, phi = type1_met(raw.pt, raw.phi, deltas, phis)
        n_raw_bad = int((~np.isfinite(np.asarray(raw.pt, np.float64)) | ~np.isfinite(np.asarray(raw.phi, np.float64))).sum())
        if n_bad:
            logger.warning(f"Type1PuppiMET: {n_bad} malformed Type-1 jet(s); their events get NaN MET.")
        if n_raw_bad:
            logger.warning(f"Type1PuppiMET: {n_raw_bad} event(s) with non-finite raw PUPPI MET; NaN MET.")
        from coffea.nanoevents.methods import nanoaod

        met = ak.zip({**{f: met[f] for f in met.fields}, "pt": pt, "phi": phi}, depth_limit=1,
                     with_name="MissingET", behavior=nanoaod.behavior)
        columns[self.jet_col] = outs["jets"]
        columns[self.lowpt_jet_col] = outs["lowpt"]
        columns[self.met_col] = met
        return columns, []

    def preloadForMeta(self, metadata):
        if self._active(metadata):
            load_corrections(metadata["era"]["jet_corrections"]["files"][self.jet_type])

    def preflight(self, metadata):
        if self.jer_propagation:
            raise NotImplementedError("Type1PuppiMET: JER propagation to MET is deferred")
        if self.jec_evaluation not in JEC_EVALUATION:
            raise ValueError(f"jec_evaluation must be one of {JEC_EVALUATION}")
        if not self._active(metadata):
            return
        from analyzer.modules.common.jet_calibration import checkJecPayload

        cset = load_corrections(metadata["era"]["jet_corrections"]["files"][self.jet_type])
        checkJecPayload(cset, jec_keys(metadata, _is_data(metadata), self.jet_type), True if _is_data(metadata) else False)

    def preflightSchema(self, metadata, fields):
        from analyzer.modules.common.jet_calibration import fastsimSchemaProblems

        required = {
            "Jet": ("eta", "phi", "area", "chEmEF", "neEmEF", "muonSubtrFactor", "muonSubtrDeltaPhi"),
            "CorrT1METJet": ("rawPt", "eta", "phi", "area", "EmEF", "muonSubtrFactor", "muonSubtrDeltaPhi"),
            "RawPuppiMET": ("pt", "phi"),
            "PuppiMET": ("pt", "phi"),
        }
        return fastsimSchemaProblems("Type1PuppiMET", self.enabled, self.fastsim, metadata, fields, required)

    def inputs(self, metadata):
        cols = [self.jet_col, self.met_col]
        if not self._active(metadata):
            return cols
        cols += [self.lowpt_jet_col, self.raw_met_col, Column(metadata["era"]["jet_corrections"]["rho_col"])]
        if _is_data(metadata):
            cols.append(Column("run"))
        return cols

    def outputs(self, metadata):
        if not self._active(metadata):
            return []
        return [self.jet_col, self.lowpt_jet_col, self.met_col]


def finite_met_mask(met_pt, met_phi):
    return np.isfinite(np.asarray(met_pt, dtype=np.float64)) & np.isfinite(np.asarray(met_phi, dtype=np.float64))


@define
class FiniteMETFilter(AnalyzerModule):
    """Event selection: the analysis MET (``met_col``.pt/phi) is finite.

    Defensive data-integrity requirement (2026-11-27), not a CMS or SUS-19-006
    selection: a NaN MET (malformed Type-1 input, non-finite raw MET) fails
    every comparison and would otherwise silently pass MET-based vetoes such as
    the isolated-track mT requirement."""

    met_col: Column = field(factory=lambda: Column("PuppiMET"))
    selection_name: str = "finite_met"

    def run(self, columns, params):
        met = columns[self.met_col]
        mask = finite_met_mask(met.pt, met.phi)
        n = int((~mask).sum())
        if n:
            logger.warning(f"FiniteMETFilter: {n} event(s) with non-finite {self.met_col}; rejected.")
        addSelection(columns, self.selection_name, mask)
        return columns, []

    def inputs(self, metadata):
        return [self.met_col]

    def outputs(self, metadata):
        return [Column(("Selection", self.selection_name))]
