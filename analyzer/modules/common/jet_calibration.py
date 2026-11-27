"""Nominal AK4 jet energy corrections (JEC) and resolution smearing (JER).

Official prescription (JME JERC, 2024): AK4PFPuppi jets, Summer24Prompt24_V5
JEC (MC / DATA, the DATA L2L3Residual run-dependent), Summer24Prompt24_JRV2
JER for FullSim MC, hybrid smearing with the official ``JERSmear`` tool.

Implementation (this module), per jet:

1. raw four-momentum from the stored NanoAOD values:
   ``pt_raw = pt * (1 - rawFactor)``, ``mass_raw = mass * (1 - rawFactor)``;
2. JEC: the payload's compound correction ``<campaign>_<version>_{MC,DATA}_
   L1L2L3Res_<jet>`` (L1FastJet -> L2Relative -> L3Absolute -> L2L3Residual,
   each level fed the momentum after the previous one) evaluated at the raw
   pT; ``pt_jec = pt_raw * f``, ``mass_jec = mass_raw * f``.  The individual
   L1FastJet factor is stored for Type-1 MET;
3. JER (FullSim MC only, after JEC): relative resolution and nominal SF at
   ``pt_jec``; generator match as in CMSSW ``SmearedJetProducerT``
   ``GenJetMatcher`` (smallest dR among GenJets with dR < 0.2 and
   abs(pt_jec - pt_gen) < 3 * resolution * pt_jec), recomputed here with the
   new momentum rather than taken from ``Jet_genJetIdx``; factor from
   ``JERSmear(JetPt=pt_jec, JetEta, GenPt (or -1), Rho, EventID=event, JER,
   JERSF)``; finite non-positive factors reset to 1 (counted);
4. ``pt``/``mass`` are replaced by the calibrated values; the inputs and
   every intermediate quantity are kept as extra fields (see
   ``CALIBRATION_FIELDS``).  The jet array is not reordered, so index-based
   associations (``Electron_jetIdx``, ``genJetIdx``, ...) stay valid;
   consumers that need ordering sort by ``pt`` themselves.  Energy
   fractions, multiplicities, eta, phi and b-tag scores are untouched.

Jets whose calibration is undefined (non-finite or non-physical inputs,
abs(eta) outside the payload range, non-finite factors) get NaN ``pt``, so the
bad-jet veto's malformed-jet safeguard rejects the event; counts are logged.
Configuration errors (missing payload, key, checksum, data run outside the
residual intervals) raise.

FastSim (``fastsim: true``) is left exactly unchanged: its ``Jet_pt`` is
NN-refined while ``rawFactor`` refers to the unrefined pT, so the raw
recovery above does not apply.  The FastSim calibration is deferred.
"""

from __future__ import annotations

import hashlib
import logging

import awkward as ak
import correctionlib
import numpy as np
from attrs import define, field

from analyzer.core.analysis_modules import AnalyzerModule
from analyzer.core.columns import Column

logger = logging.getLogger("analyzer.modules")

# Fields added to the calibrated jets (inputs and intermediates, for MET
# propagation and variations).
CALIBRATION_FIELDS = (
    "pt_nano",  # stored NanoAOD pt (embedded JEC)
    "mass_nano",
    "pt_raw",
    "mass_raw",
    "jecFactor",  # full L1L2L3(Res) factor w.r.t. raw
    "jecL1Factor",  # L1FastJet factor alone (Type-1 MET)
    "pt_jec",
    "mass_jec",
    "jerResolution",  # relative pT resolution at pt_jec
    "jerSF",  # nominal JER scale factor at pt_jec
    "jerGenIdx",  # index into GenJet of the JER match, -1 if none
    "jerGenPt",  # matched GenJet pt, -1 if none (JERSmear GenPt input)
    "jerFactor",  # applied smearing factor (1 for data)
)

# Payload phi domain of L2Relative (edges are +-3.1416, not +-pi).  NanoAOD
# stores phi with reduced precision (e.g. +-3.1416016), which falls in the
# payload overflow (factor 1.0): such values are clamped into the edge bin.
PAYLOAD_PHI_EDGE = 3.1416
PHI_TOLERANCE = 1e-3
# Calibration eta domain of the Summer24 AK4 payloads (overflow -> 1.0).
PAYLOAD_MAX_ABS_ETA = 5.191

_CACHE: dict = {}


def _file_md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_corrections(path, md5=None):
    """CorrectionSet for ``path``, cached per process; verifies ``md5`` if
    given (version pinning for files outside a versioned directory)."""
    key = ("cset", path)
    if key not in _CACHE:
        if md5 is not None and _file_md5(path) != md5:
            raise RuntimeError(f"{path}: md5 differs from the pinned {md5}")
        _CACHE[key] = correctionlib.CorrectionSet.from_file(path)
    return _CACHE[key]


def jec_keys(metadata, is_data, jet_type="AK4"):
    p = metadata["era"]["jet_corrections"]
    tag = f"{p['jec']['campaign']}_{p['jec']['version']}_{'DATA' if is_data else 'MC'}"
    jet = p["jet_names"][jet_type]
    return {
        "compound": f"{tag}_{p['jec']['compound']}_{jet}",
        "L1": f"{tag}_L1FastJet_{jet}",
        "res": f"{p['jer']['campaign']}_{p['jer']['version']}_MC_PtResolution_{jet}",
        "sf": f"{p['jer']['campaign']}_{p['jer']['version']}_MC_ScaleFactor_{jet}",
    }


def _flat(x, dtype=np.float64):
    return ak.to_numpy(ak.flatten(x, axis=None)).astype(dtype)


def payload_phi(phi):
    """(clamped phi, valid mask) for the L2Relative phi binning."""
    phi = np.asarray(phi, dtype=np.float64)
    valid = np.isfinite(phi) & (np.abs(phi) <= np.pi + PHI_TOLERANCE)
    clamped = np.clip(
        np.where(valid, phi, 0.0),
        -PAYLOAD_PHI_EDGE,
        np.nextafter(PAYLOAD_PHI_EDGE, -np.inf),
    )
    return clamped, valid


def _evaluate(corr, values):
    """Evaluate ``corr`` with inputs taken by name from ``values``."""
    missing = [i.name for i in corr.inputs if i.name not in values]
    if missing:
        raise RuntimeError(f"{corr.name}: unsupported inputs {missing}")
    return np.asarray(corr.evaluate(*(values[i.name] for i in corr.inputs)), dtype=np.float64)


def jec_factors(cset, keys, eta, phi, pt_raw, area, rho, run=None):
    """(full compound factor, L1FastJet factor, valid mask) for flat arrays."""
    phi_c, phi_ok = payload_phi(phi)
    valid = (
        phi_ok
        & np.isfinite(eta)
        & (np.abs(eta) < PAYLOAD_MAX_ABS_ETA)
        & np.isfinite(pt_raw)
        & (pt_raw > 0)
        & np.isfinite(area)
        & np.isfinite(rho)
    )
    n = len(pt_raw)
    if n == 0:
        return np.ones(0), np.ones(0), valid
    values = dict(
        JetEta=np.where(valid, eta, 0.0),
        JetPhi=phi_c,
        JetPt=np.where(valid, pt_raw, 1.0),
        JetA=np.where(valid, area, 0.0),
        Rho=np.where(valid, rho, 0.0),
    )
    if run is not None:
        values["run"] = np.asarray(run, dtype=np.float64)
    full = _evaluate(cset.compound[keys["compound"]], values)
    l1 = _evaluate(cset[keys["L1"]], values)
    return full, l1, valid


def match_gen_jets(jets, gen_jets, resolution, dr_max=0.2, dpt_factor=3.0):
    """Index into ``gen_jets`` of the JER generator match, -1 if none.

    CMSSW ``GenJetMatcher``: among gen jets with dR < dr_max and
    abs(pt - pt_gen) < dpt_factor * resolution * pt, take the smallest dR.
    ``jets.pt`` is the JEC-corrected pT; ``resolution`` is relative (jagged
    like ``jets``).
    """
    pairs = ak.cartesian({"j": jets, "g": gen_jets}, axis=1, nested=True)
    deta = pairs.j.eta - pairs.g.eta
    dphi = (pairs.j.phi - pairs.g.phi + np.pi) % (2 * np.pi) - np.pi
    dr = np.sqrt(deta * deta + dphi * dphi)
    res = ak.broadcast_arrays(resolution[:, :, None], dr)[0]
    ok = (dr < dr_max) & (np.abs(pairs.j.pt - pairs.g.pt) < dpt_factor * res * pairs.j.pt)
    masked = ak.where(ok, dr, np.inf)
    best = ak.argmin(masked, axis=2, keepdims=False)
    best_dr = ak.min(masked, axis=2)
    has = ak.fill_none(best_dr < np.inf, False)
    return ak.where(has, ak.fill_none(best, -1), -1)


def jer_factors(smear, pt_jec, eta, gen_pt, rho, event, resolution, sf):
    """Raw JERSmear output (flat arrays)."""
    if len(pt_jec) == 0:
        return np.ones(0)
    values = dict(
        JetPt=pt_jec, JetEta=eta, GenPt=gen_pt, Rho=rho,
        EventID=np.asarray(event, dtype=np.int64), JER=resolution, JERSF=sf,
    )
    return _evaluate(smear, values)


def sanitize_jer(factor):
    """Finite non-positive factors -> 1 (JER.pdf / JecApplication.cpp
    convention); returns (factor, n_reset, n_nonfinite).  Non-finite values
    are left non-finite (not hidden)."""
    nonpos = np.isfinite(factor) & (factor <= 0)
    return np.where(nonpos, 1.0, factor), int(nonpos.sum()), int((~np.isfinite(factor)).sum())


def _is_data(metadata):
    st = metadata["sample_type"]
    return getattr(st, "value", st) == "Data"


@define
class NominalJetCalibration(AnalyzerModule):
    """Nominal JEC (data and FullSim) and JER smearing (FullSim) for AK4 PUPPI
    jets; see the module docstring.

    ``enabled`` (default False) is the switch: when False the jets are passed
    through unchanged, so the production behaviour does not change until
    Type-1 MET propagation (which must use the same JEC) is implemented.
    ``fastsim`` must be True for FastSim samples (jets left unchanged); it is
    cross-checked against the NN-refinement branch ``pt_unrefined``.
    """

    input_col: Column = field(factory=lambda: Column("Jet"))
    output_col: Column = field(factory=lambda: Column("Jet"))
    genjet_col: Column = field(factory=lambda: Column("GenJet"))
    enabled: bool = False
    fastsim: bool = False
    jet_type: str = "AK4"
    dr_max: float = 0.2
    dpt_max_factor: float = 3.0

    def _active(self, metadata):
        return self.enabled and not self.fastsim

    def run(self, columns, params):
        metadata = columns.metadata
        jets = columns[self.input_col]
        if not self.enabled:
            if self.output_col != self.input_col:
                columns[self.output_col] = jets
            return columns, []
        is_data = _is_data(metadata)
        refined = "pt_unrefined" in jets.fields
        if self.fastsim:
            if is_data or not refined:
                raise RuntimeError(
                    "NominalJetCalibration: fastsim=True but the sample is data or "
                    "has no NN-refined jets (Jet_pt_unrefined)"
                )
            columns[self.output_col] = jets
            return columns, []
        if refined:
            raise RuntimeError(
                "NominalJetCalibration: NN-refined (FastSim) jets found but "
                "fastsim=False; the FullSim chain must not be applied to FastSim"
            )
        columns[self.output_col] = self.calibrate(
            metadata,
            jets,
            columns[Column(metadata["era"]["jet_corrections"]["rho_col"])],
            columns[Column("event")],
            columns[Column("run")] if is_data else None,
            None if is_data else columns[self.genjet_col],
            is_data,
        )
        return columns, []

    def calibrate(self, metadata, jets, rho_evt, event_evt, run_evt, gen_jets, is_data):
        p = metadata["era"]["jet_corrections"]
        cset = load_corrections(p["files"][self.jet_type])
        keys = jec_keys(metadata, is_data, self.jet_type)
        counts = ak.num(jets.pt, axis=1)

        def per_jet(evt, dtype=np.float64):
            return _flat(ak.broadcast_arrays(evt, jets.pt)[0], dtype)

        pt, mass, rf = _flat(jets.pt), _flat(jets.mass), _flat(jets.rawFactor)
        eta, phi, area = _flat(jets.eta), _flat(jets.phi), _flat(jets.area)
        rho = per_jet(rho_evt)
        pt_raw, mass_raw = pt * (1.0 - rf), mass * (1.0 - rf)
        run = per_jet(run_evt) if is_data else None
        full, l1, valid = jec_factors(cset, keys, eta, phi, pt_raw, area, rho, run)
        valid &= np.isfinite(full) & (full > 0) & np.isfinite(l1)
        pt_jec = np.where(valid, pt_raw * full, np.nan)
        mass_jec = np.where(valid, mass_raw * full, np.nan)

        n = len(pt)
        res = np.full(n, np.nan)
        sf = np.full(n, np.nan)
        gen_idx = np.full(n, -1, dtype=np.int64)
        gen_pt = np.full(n, -1.0)
        jer = np.ones(n)
        if not is_data:
            values = dict(JetEta=np.where(valid, eta, 0.0), JetPt=np.where(valid, pt_jec, 1.0), Rho=rho)
            res = np.where(valid, _evaluate(cset[keys["res"]], values), np.nan) if n else res
            sf = np.where(valid, _evaluate(cset[keys["sf"]], values), np.nan) if n else sf
            jets_jec = ak.zip(
                {
                    "pt": ak.unflatten(np.where(valid, pt_jec, 0.0), counts),
                    "eta": jets.eta,
                    "phi": jets.phi,
                }
            )
            idx = match_gen_jets(
                jets_jec, gen_jets, ak.unflatten(np.nan_to_num(res, nan=0.0), counts),
                self.dr_max, self.dpt_max_factor,
            )
            gen_idx = _flat(idx, np.int64)
            gpt_all = _flat(gen_jets.pt)
            ngen = ak.to_numpy(ak.num(gen_jets.pt, axis=1)).astype(np.int64)
            starts = np.cumsum(ngen) - ngen
            offsets = np.repeat(starts, ak.to_numpy(counts).astype(np.int64))
            has = gen_idx >= 0
            flat_idx = np.where(has, offsets + gen_idx, 0)
            gen_pt = np.where(has, gpt_all[flat_idx], -1.0) if len(gpt_all) else np.full(n, -1.0)
            event = per_jet(event_evt, np.uint64)
            if n and event.max(initial=0) >= 2**63:
                raise RuntimeError("event number does not fit int64 (JERSmear EventID)")
            raw = jer_factors(
                load_corrections(p["files"]["smear"], p.get("smear_md5"))["JERSmear"],
                np.where(valid, pt_jec, 1.0), np.where(valid, eta, 0.0), gen_pt, rho,
                event.astype(np.int64), np.where(valid, res, 0.0), np.where(valid, sf, 1.0),
            )
            jer, n_reset, n_bad = sanitize_jer(raw)
            jer = np.where(valid, jer, np.nan)
            if n_reset:
                logger.warning(f"JER: {n_reset} non-positive smearing factor(s) reset to 1.")
            if n_bad:
                logger.warning(f"JER: {n_bad} non-finite smearing factor(s); jets set to NaN pT.")
        n_invalid = int((~np.isfinite(pt_jec * jer)).sum())
        if n_invalid:
            logger.warning(
                f"Jet calibration: {n_invalid} jet(s) with undefined calibration; pT set "
                "to NaN (the bad-jet veto rejects their events)."
            )

        def jag(x):
            return ak.unflatten(x, counts)

        extra = dict(
            pt_nano=pt, mass_nano=mass, pt_raw=pt_raw, mass_raw=mass_raw,
            jecFactor=np.where(valid, full, np.nan), jecL1Factor=np.where(valid, l1, np.nan),
            pt_jec=pt_jec, mass_jec=mass_jec, jerResolution=res, jerSF=sf,
            jerGenIdx=gen_idx, jerGenPt=gen_pt, jerFactor=jer,
        )
        out = jets
        for name in CALIBRATION_FIELDS:
            out = ak.with_field(out, jag(extra[name]), name)
        out = ak.with_field(out, jag(pt_jec * jer), "pt")
        out = ak.with_field(out, jag(mass_jec * jer), "mass")
        return out

    def preloadForMeta(self, metadata):
        if self._active(metadata):
            p = metadata["era"]["jet_corrections"]
            load_corrections(p["files"][self.jet_type])
            if not _is_data(metadata):
                load_corrections(p["files"]["smear"], p.get("smear_md5"))

    def inputs(self, metadata):
        if not self._active(metadata):
            return [self.input_col]
        cols = [self.input_col, Column(metadata["era"]["jet_corrections"]["rho_col"]), Column("event")]
        if _is_data(metadata):
            cols.append(Column("run"))
        else:
            cols.append(self.genjet_col)
        return cols

    def outputs(self, metadata):
        return [self.output_col]
