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

Type-1 MET (2026-11-27, ``type1_met.Type1PuppiMET``): the stored NanoAOD
Type-1 PUPPI MET was computed with the production JEC, so whenever this
module recalibrates the jets it also marks ``PuppiMET`` as superseded: the
stored ``pt``/``phi`` are moved to ``pt_nano``/``phi_nano`` and removed.
``Type1PuppiMET`` (next in every pipeline) recomputes them from raw PUPPI MET
with the same JEC; without it, any use of ``PuppiMET.pt`` fails explicitly
instead of silently pairing new jets with the old MET.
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
    if md5 is not None:
        # the file's checksum is computed once per process, but every call is
        # checked against the pin it asks for (a cached set never bypasses it)
        actual = _CACHE.get(("md5", path))
        if actual is None:
            actual = _CACHE[("md5", path)] = _file_md5(path)
        if actual != md5:
            raise RuntimeError(f"{path}: md5 differs from the pinned {md5}")
    if key not in _CACHE:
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


def jec_factors(cset, keys, eta, phi, pt_raw, area, rho, run=None, max_abs_eta=PAYLOAD_MAX_ABS_ETA):
    """(full compound factor, L1FastJet factor, valid mask) for flat arrays.

    ``max_abs_eta`` limits the valid domain (default: the payload calibration
    range, so jets beyond it are flagged rather than given the payload's
    out-of-range value 1.0); ``np.inf`` uses the payload's own behaviour there.
    """
    phi_c, phi_ok = payload_phi(phi)
    valid = (
        phi_ok
        & np.isfinite(eta)
        & (np.abs(eta) < max_abs_eta)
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


def smear_event_id(event):
    """JERSmear ``EventID`` input from the (uint64) event number.

    The payload input is a correctionlib ``int``, i.e. a signed 32-bit integer:
    correctionlib (2.7, vectorised) silently reduces an int64 input modulo 2**32
    to int32, as the JERC tutorial's ``static_cast<int>`` does.  The reduction is
    made explicit here (same values, independent of that implicit cast): event
    numbers >= 2**31 map to negative IDs and numbers that differ by a multiple
    of 2**32 share a seed.  Deterministic, hence reproducible; 2024 FullSim MC
    event numbers are < 2**31 in the files inspected (max 4.9e8).
    """
    return np.asarray(event, dtype=np.uint64).astype(np.uint32).view(np.int32)


def jer_factors(smear, pt_jec, eta, gen_pt, rho, event, resolution, sf):
    """Raw JERSmear output (flat arrays); ``event`` is the event number."""
    if len(pt_jec) == 0:
        return np.ones(0)
    values = dict(
        JetPt=pt_jec, JetEta=eta, GenPt=gen_pt, Rho=rho,
        EventID=smear_event_id(event), JER=resolution, JERSF=sf,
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

    ``enabled`` (default False) is the switch: when False the jets (and MET)
    are passed through unchanged.  When enabled it must be followed by an
    enabled ``Type1PuppiMET`` (see the module docstring: ``met_col`` is marked
    superseded).  ``fastsim`` must be True for FastSim samples (jets and MET
    left unchanged); it is cross-checked against the NN-refinement branch
    ``pt_unrefined``.
    """

    input_col: Column = field(factory=lambda: Column("Jet"))
    output_col: Column = field(factory=lambda: Column("Jet"))
    genjet_col: Column = field(factory=lambda: Column("GenJet"))
    met_col: Column = field(factory=lambda: Column("PuppiMET"))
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
        columns[self.met_col] = supersede_stored_met(columns[self.met_col])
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
            raw = jer_factors(
                load_corrections(p["files"]["smear"], p.get("smear_md5"))["JERSmear"],
                np.where(valid, pt_jec, 1.0), np.where(valid, eta, 0.0), gen_pt, rho,
                event, np.where(valid, res, 0.0), np.where(valid, sf, 1.0),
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

    def preflight(self, metadata):
        """Payloads, keys, signatures, the pinned smearing checksum and a
        representative MC evaluation; nothing for disabled / FastSim
        configurations, no JER payloads for data."""
        if not self._active(metadata):
            return
        is_data = _is_data(metadata)
        p = metadata["era"]["jet_corrections"]
        cset = load_corrections(p["files"][self.jet_type])
        keys = jec_keys(metadata, is_data, self.jet_type)
        checkJecPayload(cset, keys, is_data)
        if is_data:
            return
        if not p.get("smear_md5"):
            raise RuntimeError("jet_corrections.smear_md5 (pinned JERSmear checksum) is not configured")
        smear = load_corrections(p["files"]["smear"], p["smear_md5"])["JERSmear"]
        checkInputs(smear, ("JetPt", "JetEta", "GenPt", "Rho", "EventID", "JER", "JERSF"))
        for k, names in ((keys["res"], ("JetEta", "JetPt", "Rho")), (keys["sf"], ("JetEta", "JetPt"))):
            checkInputs(cset[k], names)
        v = dict(JetA=0.5, JetEta=0.5, JetPt=30.0, Rho=20.0, JetPhi=0.3)
        values = [
            float(_evaluate(cset.compound[keys["compound"]], {k: np.array([x]) for k, x in v.items()})[0]),
            float(_evaluate(cset[keys["res"]], {k: np.array([x]) for k, x in v.items()})[0]),
            float(_evaluate(cset[keys["sf"]], {k: np.array([x]) for k, x in v.items()})[0]),
            float(jer_factors(smear, np.array([30.0]), np.array([0.5]), np.array([-1.0]), np.array([20.0]),
                              np.array([1], np.uint64), np.array([0.15]), np.array([1.1]))[0]),
        ]
        if not all(np.isfinite(values)):
            raise RuntimeError(f"non-finite representative JEC/JER evaluation {values}")

    def preflightSchema(self, metadata, fields):
        required = {"Jet": ("pt", "mass", "eta", "phi", "area", "rawFactor")}
        if not _is_data(metadata):
            required["GenJet"] = ("pt", "eta", "phi")
        return fastsimSchemaProblems("NominalJetCalibration", self.enabled, self.fastsim, metadata, fields,
                                     required)

    def inputs(self, metadata):
        if not self._active(metadata):
            return [self.input_col]
        cols = [self.input_col, Column(metadata["era"]["jet_corrections"]["rho_col"]), Column("event"), self.met_col]
        if _is_data(metadata):
            cols.append(Column("run"))
        else:
            cols.append(self.genjet_col)
        return cols

    def outputs(self, metadata):
        if not self._active(metadata):
            return [self.output_col]
        return [self.output_col, self.met_col]


def checkInputs(corr, names):
    got = tuple(i.name for i in corr.inputs)
    if sorted(got) != sorted(names):
        raise RuntimeError(f"correction {corr.name} has inputs {got}, expected {tuple(names)}")


def checkJecPayload(cset, keys, is_data):
    """Required compound and L1 keys with their input signatures."""
    if keys["compound"] not in cset.compound:
        raise KeyError(f"compound correction {keys['compound']} not in the JEC payload")
    if keys["L1"] not in cset:
        raise KeyError(f"correction {keys['L1']} not in the JEC payload")
    expected = ("JetA", "JetEta", "JetPt", "Rho", "JetPhi") + (("run",) if is_data else ())
    checkInputs(cset.compound[keys["compound"]], expected)
    if not is_data:
        for k in ("res", "sf"):
            if keys[k] not in cset:
                raise KeyError(f"correction {keys[k]} not in the JER payload")


def missingFields(name, fields, required):
    """``required``: {collection: (fields...)}."""
    out = []
    for coll, names in required.items():
        have = fields.get(coll)
        if have is None:
            out.append(f"{name}: collection {coll} not in the input")
            continue
        miss = [n for n in names if n not in have]
        if miss:
            out.append(f"{name}: {coll} lacks {miss}")
    return out


def fastsimSchemaProblems(name, enabled, fastsim, metadata, fields, required=None):
    """The runtime FastSim cross-check (Jet_pt_unrefined) on a representative
    input, before processing, plus the fields an active FullSim
    configuration reads (``required``)."""
    if not enabled:
        return []
    if required and not fastsim:
        problems = missingFields(name, fields, required)
        if problems:
            return problems
    refined = "pt_unrefined" in fields.get("Jet", set())
    if fastsim and (_is_data(metadata) or not refined):
        return [f"{name}: fastsim=True but the input is data or has no Jet_pt_unrefined"]
    if not fastsim and refined:
        return [f"{name}: Jet_pt_unrefined (FastSim NN refinement) present but fastsim=False"]
    return []


# Stored-MET fields moved aside when the jets are recalibrated.
STORED_MET_FIELDS = {"pt": "pt_nano", "phi": "phi_nano"}


def supersede_stored_met(met):
    """Move the stored Type-1 MET ``pt``/``phi`` to ``pt_nano``/``phi_nano``
    and drop ``pt``/``phi`` (see the module docstring)."""
    if not all(f in met.fields for f in STORED_MET_FIELDS):
        raise RuntimeError(
            f"stored MET has no {sorted(STORED_MET_FIELDS)} (fields {met.fields}); "
            "was it already superseded?"
        )
    # A plain record: coffea's MissingET behaviour requires pt/phi, so the name
    # is restored by Type1PuppiMET once the recomputed pt/phi are set.
    fields = {f: met[f] for f in met.fields if f not in STORED_MET_FIELDS}
    fields.update({new: met[old] for old, new in STORED_MET_FIELDS.items()})
    return ak.zip(fields, depth_limit=1)
