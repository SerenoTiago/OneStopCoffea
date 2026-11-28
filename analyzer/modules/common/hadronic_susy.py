from __future__ import annotations

import logging

import awkward as ak
import numpy as np
from attrs import define, field

from analyzer.core.analysis_modules import AnalyzerModule
from analyzer.core.columns import Column, addSelection


logger = logging.getLogger("analyzer.modules")

INVALID_SEARCH_BIN = -1

KINEMATIC_BINS = (
    (300.0, 350.0, 300.0, 600.0),
    (300.0, 350.0, 600.0, 1200.0),
    (300.0, 350.0, 1200.0, None),
    (350.0, 600.0, 350.0, 600.0),
    (350.0, 600.0, 600.0, 1200.0),
    (350.0, 600.0, 1200.0, None),
    (600.0, 850.0, 600.0, 1200.0),
    (600.0, 850.0, 1200.0, None),
    (850.0, None, 850.0, 1700.0),
    (850.0, None, 1700.0, None),
)

NJET_BINS = (
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
    (10, None),
)


def _in_range(values, low, high):
    passed = values >= low
    if high is not None:
        passed = passed & (values < high)
    return passed


def angle_to_minus_pi_pi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def htmiss_components(jet_pt, jet_phi):
    px = ak.sum(jet_pt * np.cos(jet_phi), axis=1)
    py = ak.sum(jet_pt * np.sin(jet_phi), axis=1)
    return -px, -py


def htmiss_pt_phi(jets):
    htmiss_x, htmiss_y = htmiss_components(jets.pt, jets.phi)
    htmiss = np.hypot(htmiss_x, htmiss_y)
    phi = np.arctan2(htmiss_y, htmiss_x)
    return htmiss, phi


def delta_phi(phi_1, phi_2):
    return np.abs(angle_to_minus_pi_pi(phi_1 - phi_2))


def transverse_mass(pt, phi, met_pt, met_phi):
    """mT = sqrt(2 pT MET (1 - cos(dphi))), dphi wrapped to [0, pi].

    Shared by the isolated-track mT (``IsoTrackMaker``) and the 1L-CR lepton
    mT (``TransverseMass``) so both use the same estimator and convention.
    Evaluated as 2 sqrt(pT MET) |sin(dphi/2)|, algebraically identical to
    sqrt(2 pT MET (1 - cos dphi)) but free of the float32 cancellation in
    1 - cos(dphi) at small dphi.
    """
    return 2.0 * np.sqrt(pt * met_pt) * np.abs(np.sin(0.5 * delta_phi(phi, met_phi)))


def leading_jet_delta_phi(htmiss_phi, jets, max_jets=4):
    jets = jets[ak.argsort(jets.pt, axis=1, ascending=False)]
    padded = ak.pad_none(jets.phi, max_jets, axis=1)
    ret = []
    for idx in range(max_jets):
        dphi = delta_phi(htmiss_phi, padded[:, idx])
        ret.append(ak.fill_none(dphi, np.nan))
    return ret


def njet_bin_index(njet):
    ret = np.full(len(njet), INVALID_SEARCH_BIN, dtype=np.int64)
    for idx, (low, high) in enumerate(NJET_BINS):
        # Jet counts have inclusive integer endpoints; kinematic ranges do not.
        exclusive_high = None if high is None else high + 1
        ret = np.where(_in_range(njet, low, exclusive_high), idx, ret)
    return ret


def nbjet_bin_index(njet, nbjet):
    ret = np.full(len(njet), INVALID_SEARCH_BIN, dtype=np.int64)

    low_njet = (njet >= 2) & (njet <= 3)
    ret = np.where(low_njet & (nbjet == 0), 0, ret)
    ret = np.where(low_njet & (nbjet == 1), 1, ret)
    ret = np.where(low_njet & (nbjet >= 2), 2, ret)

    high_njet = njet >= 4
    ret = np.where(high_njet & (nbjet == 0), 0, ret)
    ret = np.where(high_njet & (nbjet == 1), 1, ret)
    ret = np.where(high_njet & (nbjet == 2), 2, ret)
    ret = np.where(high_njet & (nbjet >= 3), 3, ret)
    return ret


def n_nbjet_bins_for_njet_index(njet_idx):
    return np.where(njet_idx == 0, 3, 4)


def kinematic_bin_index(htmiss, ht):
    ret = np.full(len(ht), INVALID_SEARCH_BIN, dtype=np.int64)
    for idx, (mht_low, mht_high, ht_low, ht_high) in enumerate(KINEMATIC_BINS):
        passed = _in_range(htmiss, mht_low, mht_high) & _in_range(ht, ht_low, ht_high)
        ret = np.where(passed, idx, ret)
    return ret


def search_bin_id(njet, nbjet, ht, htmiss):
    """
    Assign CMS-style hadronic SUSY search-region bins.

    Valid search bins are numbered 1 through 174. Events outside the published
    bin definitions are assigned INVALID_SEARCH_BIN (-1). The binning includes
    Njet, Nb, HT, HTmiss, the Njet >= 8 dropped kinematic bins, and the strict
    HTmiss < HT requirement. Lepton/photon/isolated-track vetoes and dPhi cuts
    are event preselection cuts and are intentionally not encoded here.
    """
    njet = np.asarray(njet)
    nbjet = np.asarray(nbjet)
    ht = np.asarray(ht)
    htmiss = np.asarray(htmiss)

    njet_idx = njet_bin_index(njet)
    nbjet_idx = nbjet_bin_index(njet, nbjet)
    kin_idx = kinematic_bin_index(htmiss, ht)

    valid = (
        (njet_idx >= 0)
        & (nbjet_idx >= 0)
        & (kin_idx >= 0)
        & (htmiss < ht)
        & ~((njet >= 8) & ((kin_idx == 0) | (kin_idx == 3)))
    )

    ret = np.full(len(njet), INVALID_SEARCH_BIN, dtype=np.int64)
    offset = 0
    for this_njet_idx in range(len(NJET_BINS)):
        n_b_bins = 3 if this_njet_idx == 0 else 4
        allowed_kin = [idx for idx in range(len(KINEMATIC_BINS))]
        if this_njet_idx >= 3:
            allowed_kin = [idx for idx in allowed_kin if idx not in (0, 3)]
        for this_nbjet_idx in range(n_b_bins):
            for this_kin_idx in allowed_kin:
                offset += 1
                in_bin = (
                    valid
                    & (njet_idx == this_njet_idx)
                    & (nbjet_idx == this_nbjet_idx)
                    & (kin_idx == this_kin_idx)
                )
                ret = np.where(in_bin, offset, ret)
    return ret


def allowed_search_bins():
    bins = []
    for njet in (2, 4, 6, 8, 10):
        nbjets = (0, 1, 2) if njet <= 3 else (0, 1, 2, 3)
        for nbjet in nbjets:
            for kin_idx, (mht_low, mht_high, ht_low, ht_high) in enumerate(
                KINEMATIC_BINS
            ):
                if njet >= 8 and kin_idx in (0, 3):
                    continue
                htmiss = mht_low + 1.0
                ht = ht_low + 1.0
                if htmiss >= ht:
                    ht = htmiss + 1.0
                bins.append(search_bin_id([njet], [nbjet], [ht], [htmiss])[0])
    return sorted(set(int(x) for x in bins if x != INVALID_SEARCH_BIN))


def get_metadata_btag_info(metadata, discriminator_col=None, wp_name=None):
    btag_meta = metadata["era"].get("btag_scale_factors", {})
    tagger = discriminator_col or btag_meta.get("tagger")
    correction_name = btag_meta.get("correction_name", "deepJet_wp_values")
    working_point = wp_name or "M"
    if tagger is None:
        tagger = "btagDeepFlavB"
    return tagger, correction_name, working_point


@define
class HTMiss(AnalyzerModule):
    input_col: Column
    output_col: Column = field(factory=lambda: Column("HTMiss"))
    output_phi_col: Column = field(factory=lambda: Column("HTMissPhi"))

    def run(self, columns, params):
        jets = columns[self.input_col]
        htmiss, phi = htmiss_pt_phi(jets)
        columns[self.output_col] = htmiss
        columns[self.output_phi_col] = phi
        return columns, []

    def inputs(self, metadata):
        return [self.input_col]

    def outputs(self, metadata):
        return [self.output_col, self.output_phi_col]


@define
class HTMissDeltaPhi(AnalyzerModule):
    jet_col: Column
    htmiss_phi_col: Column
    output_prefix: str = "DeltaPhiHTMissJet"
    max_jets: int = 4

    def run(self, columns, params):
        jets = columns[self.jet_col]
        htmiss_phi = columns[self.htmiss_phi_col]
        for idx, dphi in enumerate(
            leading_jet_delta_phi(htmiss_phi, jets, self.max_jets)
        ):
            columns[Column(f"{self.output_prefix}{idx + 1}")] = dphi
        return columns, []

    def inputs(self, metadata):
        return [self.jet_col, self.htmiss_phi_col]

    def outputs(self, metadata):
        return [
            Column(f"{self.output_prefix}{idx + 1}") for idx in range(self.max_jets)
        ]


@define
class TransverseMass(AnalyzerModule):
    """
    Transverse mass of the leading (highest-pT) object of a collection and MET:
    mT = sqrt(2 pT MET (1 - cos(dphi))).

    Events with an empty collection get ``fill_value`` (NaN by default)
    instead of None, so cuts such as ``ScalarFilter`` reject them.
    """

    input_col: Column
    output_col: Column = field(factory=lambda: Column("MT"))
    met_pt_col: Column = field(factory=lambda: Column("PFMET.pt"))
    met_phi_col: Column = field(factory=lambda: Column("PFMET.phi"))
    fill_value: float = float("nan")

    def run(self, columns, params):
        objs = columns[self.input_col]
        leading = ak.firsts(objs[ak.argsort(objs.pt, axis=1, ascending=False)])
        mt = transverse_mass(
            leading.pt, leading.phi, columns[self.met_pt_col], columns[self.met_phi_col]
        )
        columns[self.output_col] = ak.fill_none(mt, self.fill_value)
        return columns, []

    def inputs(self, metadata):
        return [self.input_col, self.met_pt_col, self.met_phi_col]

    def outputs(self, metadata):
        return [self.output_col]


@define
class BJetSelector(AnalyzerModule):
    input_col: Column
    output_col: Column
    discriminator_col: str | None = None
    working_point: str = "M"

    __corrections: dict = field(factory=dict)

    def run(self, columns, params):
        tagger, correction_name, wp_name = get_metadata_btag_info(
            columns.metadata, self.discriminator_col, self.working_point
        )
        jets = columns[self.input_col]
        threshold = self.getWP(columns.metadata, correction_name, wp_name)
        columns[self.output_col] = jets[jets[tagger] > threshold]
        return columns, []

    def preflight(self, metadata):
        _, correction_name, wp_name = get_metadata_btag_info(
            metadata, self.discriminator_col, self.working_point)
        if not np.isfinite(self.getWP(metadata, correction_name, wp_name)):
            raise RuntimeError(f"b-tag working point {correction_name}/{wp_name} is not finite")

    def preflightSchema(self, metadata, fields):
        tagger, _, _ = get_metadata_btag_info(metadata, self.discriminator_col, self.working_point)
        if "Jet" in fields and tagger not in fields["Jet"]:
            return [f"BJetSelector: b-tag discriminator Jet.{tagger} not in the input"]
        return []

    def getWP(self, metadata, correction_name, wp_name):
        file_path = metadata["era"]["btag_scale_factors"]["file"]
        key = (file_path, correction_name, wp_name)
        if key in self.__corrections:
            return self.__corrections[key]
        import correctionlib

        cset = correctionlib.CorrectionSet.from_file(file_path)
        threshold = cset[correction_name].evaluate(wp_name)
        self.__corrections[key] = threshold
        return threshold

    def inputs(self, metadata):
        tagger, _, _ = get_metadata_btag_info(
            metadata, self.discriminator_col, self.working_point
        )
        return [self.input_col, self.input_col + tagger]

    def outputs(self, metadata):
        return [self.output_col]


@define
class SearchBin(AnalyzerModule):
    """
    Add a 1-based hadronic SUSY search-bin column.

    Valid bins are 1..174 and invalid/unassigned events are -1. The assignment
    follows search_bin_id and therefore applies only the bin-definition parts of
    the selection, including strict HTmiss < HT. Other preselection cuts must be
    represented by separate selection modules before histogramming.
    """

    njet_col: Column
    nbjet_col: Column
    ht_col: Column
    htmiss_col: Column
    output_col: Column = field(factory=lambda: Column("SearchBin"))

    def run(self, columns, params):
        columns[self.output_col] = search_bin_id(
            ak.to_numpy(columns[self.njet_col]),
            ak.to_numpy(columns[self.nbjet_col]),
            ak.to_numpy(columns[self.ht_col]),
            ak.to_numpy(columns[self.htmiss_col]),
        )
        return columns, []

    def inputs(self, metadata):
        return [self.njet_col, self.nbjet_col, self.ht_col, self.htmiss_col]

    def outputs(self, metadata):
        return [self.output_col]


@define
class ScalarFilter(AnalyzerModule):
    selection_name: str
    input_col: Column
    min_value: float | None = None
    max_value: float | None = None

    def run(self, columns, params):
        values = columns[self.input_col]
        sel = ak.ones_like(values, dtype=bool)
        if self.min_value is not None:
            sel = sel & (values > self.min_value)
        if self.max_value is not None:
            sel = sel & (values < self.max_value)
        addSelection(columns, self.selection_name, sel)
        return columns, []

    def inputs(self, metadata):
        return [self.input_col]

    def outputs(self, metadata):
        return [Column(("Selection", self.selection_name))]


@define
class HTMissLessThanHT(AnalyzerModule):
    ht_col: Column
    htmiss_col: Column
    selection_name: str = "htmiss_lt_ht"

    def run(self, columns, params):
        addSelection(
            columns, self.selection_name, columns[self.htmiss_col] < columns[self.ht_col]
        )
        return columns, []

    def inputs(self, metadata):
        return [self.ht_col, self.htmiss_col]

    def outputs(self, metadata):
        return [Column(("Selection", self.selection_name))]


@define
class HTMissDeltaPhiSelection(AnalyzerModule):
    njet_col: Column
    dphi_prefix: str = "DeltaPhiHTMissJet"
    selection_name: str = "htmiss_dphi"

    def run(self, columns, params):
        njet = columns[self.njet_col]
        dphi1 = columns[Column(f"{self.dphi_prefix}1")]
        dphi2 = columns[Column(f"{self.dphi_prefix}2")]
        dphi3 = columns[Column(f"{self.dphi_prefix}3")]
        dphi4 = columns[Column(f"{self.dphi_prefix}4")]
        sel = (dphi1 > 0.5) & (dphi2 > 0.5)
        sel = sel & ((njet < 3) | (dphi3 > 0.3))
        sel = sel & ((njet < 4) | (dphi4 > 0.3))
        addSelection(columns, self.selection_name, sel)
        return columns, []

    def inputs(self, metadata):
        return [self.njet_col] + [
            Column(f"{self.dphi_prefix}{idx}") for idx in range(1, 5)
        ]

    def outputs(self, metadata):
        return [Column(("Selection", self.selection_name))]


# Single source for the internal Jet.jetId bitmap (written by JetID).
from .jets import JETID_TIGHT_BIT as JET_ID_TIGHT_BIT  # noqa: E402
from .jets import JETID_TIGHT_LEP_VETO_BIT as JET_ID_TIGHT_LEP_VETO_BIT  # noqa: E402


def jet_id_or_exempt(jets, exempt_collections, max_dr=0.4, require_lep_veto=False):
    """Per-jet bool: passes jet ID, or lies within ``max_dr`` of any object in
    ``exempt_collections`` (RA2b: jets matched to isolated leptons or photons
    are not subject to jet ID, since it can reject lepton/photon-dominated jets).
    """
    bits = JET_ID_TIGHT_BIT
    if require_lep_veto:
        bits |= JET_ID_TIGHT_LEP_VETO_BIT
    passed = (jets.jetId & bits) == bits
    for others in exempt_collections:
        nearest = jets.nearest(others, threshold=max_dr)
        passed = passed | ~ak.is_none(nearest, axis=1)
    return passed


@define
class JetIDExemption(AnalyzerModule):
    """
    Write a per-jet flag (``output_col``, e.g. ``Jet.passIDOrExempt``) that is
    True if the jet passes the tight jet ID (optionally also TightLepVeto), or
    lies within ``max_dr`` of an object in any of ``exempt_cols`` (isolated
    leptons, photons).  Used by ``CleanedJetFilter`` and ``BadJetVeto``.
    """

    input_col: Column
    output_col: Column
    exempt_cols: list[Column] = field(factory=list)
    max_dr: float = 0.4
    require_lep_veto: bool = False

    def run(self, columns, params):
        jets = columns[self.input_col]
        exempt = [columns[c] for c in self.exempt_cols]
        columns[self.output_col] = jet_id_or_exempt(
            jets, exempt, self.max_dr, self.require_lep_veto
        )
        return columns, []

    def inputs(self, metadata):
        return [self.input_col, *self.exempt_cols]

    def outputs(self, metadata):
        return [self.output_col]


@define
class CleanedJetFilter(AnalyzerModule):
    """
    Select jets with pT > ``min_pt``, |eta| < ``max_abs_eta`` and
    ``pass_field`` True (the flag written by ``JetIDExemption``).
    """

    input_col: Column
    output_col: Column
    pass_field: str = "passIDOrExempt"
    min_pt: float = 30.0
    max_abs_eta: float = 2.4

    def run(self, columns, params):
        jets = columns[self.input_col]
        mask = (
            (jets.pt > self.min_pt)
            & (abs(jets.eta) < self.max_abs_eta)
            & jets[self.pass_field]
        )
        columns[self.output_col] = jets[mask]
        return columns, []

    def inputs(self, metadata):
        return [self.input_col]

    def outputs(self, metadata):
        return [self.output_col]


def malformed_jet_mask(jets):
    """Per-jet bool: non-finite pT, eta or phi.

    Defensive data-integrity check, not a CMS or SUS-19-006 selection.  Such a
    jet fails every numerical comparison (pT/eta acceptance, Jet ID, JVM
    candidate selection), so without this check it would silently drop out
    of every collection and veto (2026-11-27 chain-level check).
    """
    return ~np.isfinite(jets.pt) | ~np.isfinite(jets.eta) | ~np.isfinite(jets.phi)


def bad_jet_veto_mask(jets, pass_field, min_pt=30.0, max_abs_eta=5.0):
    """Per-event bool: True if no jet with pT > min_pt and |eta| < max_abs_eta
    fails ``pass_field``, and no jet is malformed (``malformed_jet_mask``).

    The malformed-jet check is evaluated first and on every jet of ``jets``,
    independently of the acceptance, Jet ID and exemption.
    """
    malformed = ak.any(malformed_jet_mask(jets), axis=1)
    n = int(ak.sum(malformed))
    if n:
        logger.warning(
            f"bad_jet_veto: {n} event(s) with a non-finite jet pT/eta/phi; rejected."
        )
    in_acceptance = (jets.pt > min_pt) & (abs(jets.eta) < max_abs_eta)
    return ~malformed & ~ak.any(in_acceptance & ~jets[pass_field], axis=1)


@define
class BadJetVeto(AnalyzerModule):
    """
    RA2b event cleaning: reject the event if any jet with pT > ``min_pt`` and
    |eta| < ``max_abs_eta`` fails jet ID and is not exempt (``pass_field``,
    written by ``JetIDExemption``).

    Also rejects the event if any jet of ``input_col`` (the full NanoAOD
    ``Jet`` collection in the hadronic-SUSY configs) has non-finite pT, eta
    or phi, regardless of acceptance, Jet ID or exemption.  This is a
    defensive data-integrity requirement of ours, not an official CMS
    selection.
    """

    input_col: Column
    pass_field: str = "passIDOrExempt"
    min_pt: float = 30.0
    max_abs_eta: float = 5.0
    selection_name: str = "bad_jet_veto"

    def run(self, columns, params):
        jets = columns[self.input_col]
        addSelection(
            columns,
            self.selection_name,
            bad_jet_veto_mask(jets, self.pass_field, self.min_pt, self.max_abs_eta),
        )
        return columns, []

    def inputs(self, metadata):
        return [self.input_col]

    def outputs(self, metadata):
        return [Column(("Selection", self.selection_name))]


@define
class PassAllSelection(AnalyzerModule):
    selection_name: str
    warning: str | None = None

    def run(self, columns, params):
        if self.warning:
            logger.warning(self.warning)
        addSelection(
            columns,
            self.selection_name,
            ak.ones_like(columns[Column("event")], dtype=bool),
        )
        return columns, []

    def inputs(self, metadata):
        return [Column("event")]

    def outputs(self, metadata):
        return [Column(("Selection", self.selection_name))]


# ---------------------------------------------------------------------------
# SUS-19-006 analysis-specific event cleaning (AN-2018/271 v7, Sec. 5,
# "Event cleaning", l.444-462, p.23).  These are analysis choices restored to
# keep the physics intent of the reference analysis; they are NOT JME Run-3
# requirements (the JME noise filters are applied by ``NoiseFilter``).
#
# Each function returns a per-event bool "passes" array.  Inputs that make the
# decision undefined (non-finite values, negative MET, ...) FAIL the filter and
# are counted in a warning: a malformed event is never accepted silently.
# ---------------------------------------------------------------------------

# AN l.446-447: veto if any jet has pT > 200 GeV, muon energy fraction > 0.5
# and dphi(jet, ETmiss) > pi - 0.4.
MUON_JET_MIN_PT = 200.0
MUON_JET_MIN_MUEF = 0.5
MUON_JET_MIN_DPHI = np.pi - 0.4

# AN l.450-451: veto if the leading jet has neutral EM energy fraction < 0.03
# and dphi(j1, HTmiss) > pi - 0.4.
LEADING_JET_MAX_NEEMEF = 0.03
LEADING_JET_MIN_DPHI = np.pi - 0.4

# AN l.452: reject events with PFMET / CaloMET > 5.
MAX_PF_CALO_MET_RATIO = 5.0

# AN l.453-458, Eq. (4): pass if HT5/HT < 1.2 or dphi(j1, HTmiss) >=
# 5.3 HT5/HT - 4.78.
HT5_RATIO_THRESHOLD = 1.2
HT5_DPHI_SLOPE = 5.3
HT5_DPHI_OFFSET = -4.78


def _warn_invalid(name, invalid):
    n = int(np.count_nonzero(invalid))
    if n:
        logger.warning(f"{name}: {n} event(s) with undefined inputs; they fail the filter.")


def _np(x, dtype=np.float64):
    return np.asarray(ak.to_numpy(x), dtype=dtype)


def muon_jet_filter_mask(
    jets,
    met_phi,
    min_pt=MUON_JET_MIN_PT,
    min_muef=MUON_JET_MIN_MUEF,
    min_dphi=MUON_JET_MIN_DPHI,
):
    """Per-event pass: no jet with pT > min_pt, muEF > min_muef and
    dphi(jet, MET) > min_dphi.  ``jets`` must be the full jet collection (no
    ID, eta or cleaning requirement), so the mismeasured-muon jets the filter
    targets are not removed beforehand.  A jet above min_pt with a non-finite
    pT, phi or muEF, or a non-finite MET phi in an event with such a jet,
    fails the event."""
    met_phi_jets = ak.broadcast_arrays(met_phi, jets.pt)[0]
    dphi = delta_phi(jets.phi, met_phi_jets)
    bad = (jets.pt > min_pt) & (jets.muEF > min_muef) & (dphi > min_dphi)
    undefined = ~np.isfinite(jets.pt) | (
        (jets.pt > min_pt)
        & (~np.isfinite(jets.muEF) | ~np.isfinite(jets.phi) | ~np.isfinite(met_phi_jets))
    )
    invalid = _np(ak.any(undefined, axis=1), bool)
    _warn_invalid("muon_jet_filter", invalid)
    return ~_np(ak.any(bad, axis=1), bool) & ~invalid


def pf_calo_met_ratio_mask(pf_met, calo_met, max_ratio=MAX_PF_CALO_MET_RATIO):
    """Per-event pass: PFMET / CaloMET <= max_ratio (AN: reject if > 5).

    No denominator regularization: CaloMET = 0 with PFMET > 0 is an infinite
    ratio and fails; 0/0, negative or non-finite inputs are undefined and
    fail."""
    pf = _np(pf_met)
    calo = _np(calo_met)
    valid = (
        np.isfinite(pf) & np.isfinite(calo) & (pf >= 0) & (calo >= 0)
        & ~((pf == 0) & (calo == 0))
    )
    _warn_invalid("pfcalo_met_ratio", ~valid)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(calo > 0, pf / np.where(calo > 0, calo, 1.0), np.inf)
    return valid & (ratio <= max_ratio)


def leading_jet(jets):
    """Highest-pT jet per event (None for events without jets), the same
    ordering as ``leading_jet_delta_phi``."""
    return ak.firsts(jets[ak.argsort(jets.pt, axis=1, ascending=False)])


def leading_jet_nef_filter_mask(
    jets,
    htmiss_phi,
    max_neemef=LEADING_JET_MAX_NEEMEF,
    min_dphi=LEADING_JET_MIN_DPHI,
):
    """Per-event pass: NOT (leading jet neEmEF < max_neemef and
    dphi(j1, HTmiss) > min_dphi).  Events without a jet pass (no leading
    jet); a leading jet with non-finite neEmEF / phi or a non-finite HTmiss
    phi fails."""
    j1 = leading_jet(jets)
    has_j1 = _np(~ak.is_none(j1), bool)
    nef = _np(ak.fill_none(j1.neEmEF, np.nan))
    dphi = _np(ak.fill_none(delta_phi(j1.phi, htmiss_phi), np.nan))
    invalid = has_j1 & (~np.isfinite(nef) | ~np.isfinite(dphi))
    _warn_invalid("leading_jet_nef_filter", invalid)
    with np.errstate(invalid="ignore"):
        bad = has_j1 & (nef < max_neemef) & (dphi > min_dphi)
    return ~bad & ~invalid


def ht5_ratio_mask(
    ht,
    ht5,
    dphi_j1,
    ratio_threshold=HT5_RATIO_THRESHOLD,
    slope=HT5_DPHI_SLOPE,
    offset=HT5_DPHI_OFFSET,
):
    """Per-event pass of AN Eq. (4): R = HT5/HT < 1.2 or
    dphi(j1, HTmiss) >= 5.3 R - 4.78.

    HT = HT5 = 0 (no jets) passes: there is no forward activity.  HT = 0
    with HT5 > 0 is R = +inf, which fails (dphi(j1) cannot satisfy it).
    Non-finite or negative HT / HT5, or R >= 1.2 with a non-finite dphi(j1),
    fail."""
    ht = _np(ht)
    ht5 = _np(ht5)
    dphi = _np(dphi_j1)
    valid = np.isfinite(ht) & np.isfinite(ht5) & (ht >= 0) & (ht5 >= 0)
    no_jets = valid & (ht == 0) & (ht5 == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ht > 0, ht5 / np.where(ht > 0, ht, 1.0), np.inf)
        low_ratio = ratio < ratio_threshold
        needs_dphi = valid & ~no_jets & ~low_ratio & (ht > 0)
        valid = valid & ~(needs_dphi & ~np.isfinite(dphi))
        dphi_ok = dphi >= slope * ratio + offset
    _warn_invalid("forward_jet_ht5_filter", ~valid)
    return valid & (no_jets | low_ratio | ((ht > 0) & dphi_ok))


@define
class MuonJetFilter(AnalyzerModule):
    """SUS-19-006 muon-jet filter (AN-2018/271 l.444-447, p.23): reject the
    event if any jet has pT > 200 GeV, muon energy fraction > 0.5 and
    dphi(jet, MET) > pi - 0.4.  Event veto, no object removal.

    ``jet_col`` must be the full ``Jet`` collection (no Jet ID / eta /
    cleaning requirement).  MET is Type-1 PF MET (``PFMET``), the Run-2
    ETmiss of the reference analysis."""

    jet_col: Column = field(factory=lambda: Column("Jet"))
    met_phi_col: Column = field(factory=lambda: Column("PFMET.phi"))
    selection_name: str = "muon_jet_filter"
    min_pt: float = MUON_JET_MIN_PT
    min_muef: float = MUON_JET_MIN_MUEF
    min_dphi: float = MUON_JET_MIN_DPHI

    def run(self, columns, params):
        sel = muon_jet_filter_mask(
            columns[self.jet_col], columns[self.met_phi_col],
            self.min_pt, self.min_muef, self.min_dphi,
        )
        addSelection(columns, self.selection_name, sel)
        return columns, []

    def inputs(self, metadata):
        return [self.jet_col, self.met_phi_col]

    def outputs(self, metadata):
        return [Column(("Selection", self.selection_name))]


@define
class LeadingJetNeutralEMFilter(AnalyzerModule):
    """SUS-19-006 leading-jet filter (AN-2018/271 l.448-451, p.23): reject the
    event if the leading jet has neutral EM energy fraction < 0.03 and
    dphi(j1, HTmiss) > pi - 0.4.  j1 is the leading jet of ``jet_col``
    (``goodJet``, the jets of the analysis dphi variables)."""

    jet_col: Column = field(factory=lambda: Column("goodJet"))
    htmiss_phi_col: Column = field(factory=lambda: Column("HTMissPhi"))
    selection_name: str = "leading_jet_nef_filter"
    max_neemef: float = LEADING_JET_MAX_NEEMEF
    min_dphi: float = LEADING_JET_MIN_DPHI

    def run(self, columns, params):
        sel = leading_jet_nef_filter_mask(
            columns[self.jet_col], columns[self.htmiss_phi_col],
            self.max_neemef, self.min_dphi,
        )
        addSelection(columns, self.selection_name, sel)
        return columns, []

    def inputs(self, metadata):
        return [self.jet_col, self.htmiss_phi_col]

    def outputs(self, metadata):
        return [Column(("Selection", self.selection_name))]


@define
class PFCaloMETRatioFilter(AnalyzerModule):
    """SUS-19-006 particle-flow failure filter (AN-2018/271 l.452, p.23):
    reject the event if PFMET / CaloMET > 5.  Uses the stored Type-1 PF MET
    (deliberately not PUPPI MET: the filter tests PF vs calorimeter
    reconstruction) and CaloMET."""

    pf_met_col: Column = field(factory=lambda: Column("PFMET.pt"))
    calo_met_col: Column = field(factory=lambda: Column("CaloMET.pt"))
    selection_name: str = "pfcalo_met_ratio"
    max_ratio: float = MAX_PF_CALO_MET_RATIO

    def run(self, columns, params):
        sel = pf_calo_met_ratio_mask(
            columns[self.pf_met_col], columns[self.calo_met_col], self.max_ratio
        )
        addSelection(columns, self.selection_name, sel)
        return columns, []

    def inputs(self, metadata):
        return [self.pf_met_col, self.calo_met_col]

    def outputs(self, metadata):
        return [Column(("Selection", self.selection_name))]


@define
class ForwardJetHT5Filter(AnalyzerModule):
    """SUS-19-006 forward-jet filter (AN-2018/271 l.453-462, Eq. 4, p.23):
    pass if HT5/HT < 1.2 or dphi(j1, HTmiss) >= 5.3 HT5/HT - 4.78.

    HT5 is the scalar pT sum of ``ht5_jet_col`` (``htmissJet``: pT > 30,
    abs(eta) < 5, same Jet ID / exemption as the HT jets); HT is ``ht_col``
    (sum over ``goodJet``, abs(eta) < 2.4); dphi(j1, HTmiss) is
    ``dphi1_col`` (leading goodJet)."""

    ht_col: Column = field(factory=lambda: Column("HT"))
    ht5_jet_col: Column = field(factory=lambda: Column("htmissJet"))
    dphi1_col: Column = field(factory=lambda: Column("DeltaPhiHTMissJet1"))
    selection_name: str = "forward_jet_ht5_filter"
    ratio_threshold: float = HT5_RATIO_THRESHOLD
    slope: float = HT5_DPHI_SLOPE
    offset: float = HT5_DPHI_OFFSET

    def run(self, columns, params):
        ht5 = ak.sum(columns[self.ht5_jet_col].pt, axis=1)
        sel = ht5_ratio_mask(
            columns[self.ht_col], ht5, columns[self.dphi1_col],
            self.ratio_threshold, self.slope, self.offset,
        )
        addSelection(columns, self.selection_name, sel)
        return columns, []

    def inputs(self, metadata):
        return [self.ht_col, self.ht5_jet_col, self.dphi1_col]

    def outputs(self, metadata):
        return [Column(("Selection", self.selection_name))]
