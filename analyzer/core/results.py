from __future__ import annotations
import awkward as ak
from collections import ChainMap


from analyzer.utils.pretty import progbar
from analyzer.core.exceptions import ResultIntegrityError
from analyzer.utils.file_tools import iterPaths
import numpy as np


import numbers
import pickle as pkl
import lz4.frame
import dask_awkward as dak
import functools as ft
from cattrs.strategies import include_subclasses, configure_tagged_union
from analyzer.core.event_collection import FileSet
from analyzer.core.serialization import converter
import hist
from analyzer.utils.structure_tools import globWithMeta, commonDict, getWithMeta

from attrs import define, field


import copy
import abc
import enum
from typing import Any, Literal, ClassVar
import logging

logger = logging.getLogger("analyzer")


def getArrayMem(array):
    from dask.sizeof import sizeof

    if isinstance(array, ak.highlevel.Array):
        return array.nbytes
    return sizeof(array)


@define
class ResultBase(abc.ABC):
    name: str
    _metadata: dict[str, Any] = field(factory=dict, kw_only=True)

    @property
    def metadata(self):
        return ChainMap(self.getMetadata(), {"type": self.__class__.__name__})

    def getMetadata(self):
        return self._metadata

    @abc.abstractmethod
    def __iadd__(self, other) -> ResultBase:
        pass

    @abc.abstractmethod
    def iscale(self, value) -> ResultBase:
        pass

    @abc.abstractmethod
    def approxSize(self) -> int:
        pass

    @abc.abstractmethod
    def finalize(self) -> ResultBase: ...

    def summary(self):
        return self

    def __add__(self, other):
        ret = copy.deepcopy(self)
        ret += other
        return ret

    def scale(self, value):
        ret = copy.deepcopy(self)
        return ret.iscale(value)

    def widget(self, *args, **kwargs):
        return None

    def addMetadataRecursive(self, metadata):
        for r in self.results.values():
            r._metadata.update(metadata)
            if isinstance(r, ResultGroup):
                r.addMetadataRecursive(metadata)


@define
class ResultGroup(ResultBase):
    _MAGIC_ID: ClassVar[Literal[b"sstopresult"]] = b"sstopresult"
    _HEADER_SIZE: ClassVar[Literal[4]] = 4

    results: dict[str, ResultBase] = field(factory=dict)

    def globWithMeta(self, pattern):
        from analyzer.utils.structure_tools import globWithMeta

        return globWithMeta(self, pattern)

    @classmethod
    def peekFile(cls, f):
        maybe_magic = f.read(len(cls._MAGIC_ID))
        if maybe_magic == cls._MAGIC_ID:
            peek_size = int.from_bytes(f.read(cls._HEADER_SIZE), byteorder="big")
            ret = converter.unstructure(pkl.loads(f.read(peek_size)), ResultGroup)
            return ret
        else:
            return converter.structure(pkl.loads(maybe_magic + f.read())).summary()

    @classmethod
    def peekBytes(cls, data: bytes):
        if data[0 : len(cls._MAGIC_ID)] == cls._MAGIC_ID:
            header_value = data[
                len(cls._MAGIC_ID) : len(cls._MAGIC_ID) + cls._HEADER_SIZE
            ]
            peek_size = int.from_bytes(header_value, byteorder="big")
            peek = data[
                len(cls._MAGIC_ID) + cls._HEADER_SIZE : len(cls._MAGIC_ID)
                + cls._HEADER_SIZE
                + peek_size
            ]
            return converter.structure(pkl.loads(peek), ResultGroup)
        else:
            return converter.structure(pkl.loads(data)).summary()

    @classmethod
    def fromBytes(cls, data: bytes):
        if data[0 : len(cls._MAGIC_ID)] == cls._MAGIC_ID:
            header_value = data[
                len(cls._MAGIC_ID) : len(cls._MAGIC_ID) + cls._HEADER_SIZE
            ]
            peek_size = int.from_bytes(header_value, byteorder="big")
            data[
                len(cls._MAGIC_ID) + cls._HEADER_SIZE : len(cls._MAGIC_ID)
                + cls._HEADER_SIZE
                + peek_size
            ]
            core_data = lz4.frame.decompress(
                data[len(cls._MAGIC_ID) + cls._HEADER_SIZE + peek_size :]
            )
            ret = converter.structure(pkl.loads(core_data), cls)
        else:
            ret = converter.structure(pkl.loads(data), cls)
        return ret

    def toBytes(self, packed_mode=True) -> bytes:
        if packed_mode:
            peek = pkl.dumps(converter.unstructure(self.summary()))
            core_data = lz4.frame.compress(pkl.dumps(converter.unstructure(self)))
            pl = len(peek)
            plb = (pl.bit_length() + 7) // 8
            if plb > self._HEADER_SIZE:
                raise RuntimeError
            return (
                self._MAGIC_ID
                + pl.to_bytes(self._HEADER_SIZE, byteorder="big")
                + peek
                + core_data
            )
        else:
            return pkl.dumps(converter.unstructure(self))

    def summary(self):
        return ResultGroup(
            name=self.name,
            results={x: y.summary() for x, y in self.results.items()},
            metadata=self.metadata,
        )

    def approxSize(self):
        return sum(x.approxSize() for x in self.results.values())

    def addResult(self, res):
        self.results[res.name] = res

    # def __setitem__(self, key, value):
    #     self.results[key] = value

    def __getitem__(self, key):
        return self.results[key]

    def __iter__(self):
        return iter(self.results)

    def keys(self):
        return self.results.keys()

    def checkOk(self, other):
        if "_provenance" in self.results:
            if "_provenance" not in other.results:
                raise RuntimeError()
            modes = {
                r._metadata.get("mc_normalization", MCNormalization.unit.value)
                for r in (self, other)
            }
            if len(modes) > 1:
                raise ResultIntegrityError(
                    f"Cannot merge results for {self.name} with different "
                    f"mc_normalization modes {sorted(modes)}."
                )
            # The same sample from different result files (main + patches):
            # normalization uses the merged metadata, which is the first
            # file's, so results written with different cross sections or
            # luminosities (e.g. a patch run after the dataset or era
            # definitions changed) must not be merged silently.  Different
            # samples (mergeAndScale's dataset totals) are not compared.
            for what, get in (("x_sec", lambda m: m.get("x_sec")),
                              ("era luminosity", lambda m: (m.get("era") or {}).get("lumi"))):
                values = [get(r._metadata) for r in (self, other)]
                if self.name == other.name and values[0] != values[1]:
                    raise ResultIntegrityError(
                        f"Cannot merge results for {self.name} with different {what} "
                        f"{values[0]!r} and {values[1]!r} (written with different dataset or era definitions).")
            intersection = self["_provenance"].file_set.intersection(other["_provenance"].file_set)
            if (
                not intersection.empty
            ):
                raise ResultIntegrityError(f"Overlapping Provenance.\n{intersection}")
            from analyzer.core.event_collection import rangeOverlaps

            mine = self["_provenance"].file_set.files
            theirs = other["_provenance"].file_set.files
            for fname in set(mine) & set(theirs):
                overlaps = rangeOverlaps(mine[fname].chunks, theirs[fname].chunks)
                if overlaps:
                    raise ResultIntegrityError(
                        f"Overlapping provenance for {self.name}, file {fname}: "
                        f"entry ranges {overlaps[:5]} were processed more than once."
                    )

    def __iadd__(self, other):
        self.checkOk(other)
        for k in other.results:
            if k in self.results:
                self.results[k] += other.results[k]
            else:
                self.addResult(other.results[k])
        return self

    def iscale(self, value):
        for k in self.results:
            self.results[k].iscale(value)
        return self

    def finalize(self, finalizer):
        for result in self.results.values():
            result.finalize(finalizer)


@define
class ResultProvenance(ResultBase):
    file_set: FileSet

    def approxSize(self):
        return 200 * len(self.file_set.files)

    def __iadd__(self, other):
        self.file_set += other.file_set
        return self

    def iscale(self, value):
        return self

    @property
    def chunked_events(self):
        return self.file_set.chunked_events

    def finalize(self, finalizer):
        pass


@define
class Histogram(ResultBase):
    @define
    class Summary(ResultBase):
        axes: Any
        _approx_size: int = 0

        def __iadd__(self, other):
            return self

        def iscale(self, value):
            return self

        def approxSize(self):
            return self._approx_size

        def finalize(self, finalizer):
            return self

    axes: Any
    histogram: hist.Hist

    def summary(self):
        return Histogram.Summary(
            name=self.name, axes=self.axes, approx_size=self.approxSize()
        )

    def approxSize(self):
        from dask.sizeof import sizeof

        return sizeof(self.histogram.view(flow=True))

    def __iadd__(self, other):
        self.histogram += other.histogram
        return self

    def iscale(self, value):
        self.histogram *= value
        return self

    def finalize(self, finalizer):
        return self


@define
class UnscaledHistogram(ResultBase):
    @define
    class Summary(ResultBase):
        axes: Any
        _approx_size: int = 0

        def __iadd__(self, other):
            return self

        def iscale(self, value):
            return self

        def approxSize(self):
            return self._approx_size

        def finalize(self, finalizer):
            return self

    axes: Any
    histogram: hist.Hist

    def summary(self):
        return UnscaledHistogram.Summary(
            name=self.name, axes=self.axes, approx_size=self.approxSize()
        )

    def approxSize(self):
        from dask.sizeof import sizeof

        return sizeof(self.histogram.view(flow=True))

    def __iadd__(self, other):
        self.histogram += other.histogram
        return self

    def iscale(self, value):
        return self

    def finalize(self, finalizer):
        return self


Array = ak.Array | dak.Array | np.ndarray


@define
class BasicSummary(ResultBase):
    _approx_size: int = 0

    def __iadd__(self, other):
        return self

    def iscale(self, value):
        return self

    def approxSize(self):
        return self._approx_size

    def finalize(self, finalizer):
        return self


@define
class ScalableArray(ResultBase):
    array: ak.Array | dak.Array | np.ndarray

    def __iadd__(self, other):
        if isinstance(self.array, np.ndarray):
            self.array = np.concatenate([self.array, other.array], axis=0)
        return self

    def summary(self):
        return BasicSummary(name=self.name, approx_size=self.approxSize())

    def approxSize(self):
        return getArrayMem(self.array)

    def iscale(self, value):
        self.array *= value
        return self

    def finalize(self, finalizer):
        self.array = finalizer(self.array)


@define
class RawArray(ResultBase):
    array: ak.Array | dak.Array | np.ndarray

    def __iadd__(self, other):
        if isinstance(self.array, np.ndarray):
            self.array = np.concatenate([self.array, other.array], axis=0)
        return self

    def iscale(self, value):
        return self

    def finalize(self, finalizer):
        self.array = finalizer(self.array)

    def summary(self):
        return BasicSummary(name=self.name, approx_size=self.approxSize())

    def approxSize(self):
        return getArrayMem(self.array)


@define
class SavedColumns(ResultBase):
    data: dict[str, ak.Array | dak.Array | np.ndarray]

    def __iadd__(self, other):
        if set(self.data) != set(other.data):
            raise RuntimeError()
        for k in self.data:
            self.data[k] = np.concatenate([self.data[k], other.data[k]], axis=0)
        return self

    def iscale(self, value):
        self.data["Scale"] = np.ones_like(next(iter(self.data.values()))) * value
        return self

    def finalize(self, finalizer):
        for k in self.data:
            self.data[k] = finalizer(self.data[k])
        return self

    def summary(self):
        return BasicSummary(name=self.name, approx_size=self.approxSize())

    def approxSize(self):
        return sum(getArrayMem(x) for x in self.data.values())


Scalar = dak.Scalar | numbers.Real


@define
class SelectionFlow(ResultBase):
    cuts: list[str]

    cutflow: dict[str, Scalar]
    n_minus_one: dict[str, Scalar] | None = None
    one_cut: dict[str, Scalar] | None = None
    weighted_cutflow: dict[str, Scalar] | None = None
    weighted_n_minus_one: dict[str, Scalar] | None = None
    weighted_one_cut: dict[str, Scalar] | None = None

    def approxSize(self):
        return 30 * len(self.cuts)

    def __iadd__(self, other):
        if self.cuts != other.cuts:
            raise RuntimeError()
        for x in self.cutflow:
            self.cutflow[x] = self.cutflow[x] + other.cutflow[x]
        if self.weighted_cutflow is not None:
            for x in self.weighted_cutflow:
                self.weighted_cutflow[x] = (
                    self.weighted_cutflow[x] + other.weighted_cutflow[x]
                )
        if self.n_minus_one is not None:
            for x in self.n_minus_one:
                self.n_minus_one[x] = self.n_minus_one[x] + other.n_minus_one[x]
        if self.weighted_n_minus_one is not None:
            for x in self.weighted_n_minus_one:
                self.weighted_n_minus_one[x] = (
                    self.weighted_n_minus_one[x] + other.weighted_n_minus_one[x]
                )
        if self.one_cut is not None:
            for x in self.one_cut:
                self.one_cut[x] = self.one_cut[x] + other.one_cut[x]
        if self.weighted_one_cut is not None:
            for x in self.weighted_one_cut:
                self.weighted_one_cut[x] = (
                    self.weighted_one_cut[x] + other.weighted_one_cut[x]
                )
        return self

    def iscale(self, value):
        if self.weighted_cutflow is None:
            for x in self.cutflow:
                self.cutflow[x] = value * self.cutflow[x]
            if self.n_minus_one is not None:
                for x in self.n_minus_one:
                    self.n_minus_one[x] = value * self.n_minus_one[x]
            if self.one_cut is not None:
                for x in self.one_cut:
                    self.one_cut[x] = value * self.one_cut[x]
            return self

        for x in self.weighted_cutflow:
            self.weighted_cutflow[x] = value * self.weighted_cutflow[x]
        if self.weighted_n_minus_one is not None:
            for x in self.weighted_n_minus_one:
                self.weighted_n_minus_one[x] = value * self.weighted_n_minus_one[x]
        if self.weighted_one_cut is not None:
            for x in self.weighted_one_cut:
                self.weighted_one_cut[x] = value * self.weighted_one_cut[x]
        return self

    def finalize(self, finalizer):
        pass


@define
class SavedEventFile:
    file_path: str
    nevents: int
    metadata: dict


@define
class SavedFiles(ResultBase):
    saved_files: list[SavedEventFile]

    def approxSize(self):
        return 200 * len(self.saved_files)

    def __iadd__(self, other):
        self.saved_files += other.saved_files
        return self

    def iscale(self, value):
        return self

    def finalize(self, finalizer):
        pass


@define
class RawEventCount(ResultBase):
    count: float

    def __iadd__(self, other):
        self.count += other.count
        return self

    def approxSize(self):
        return 8

    def iscale(self, value):
        return self

    def finalize(self, finalizer):
        pass


@define
class ScaledEventCount(ResultBase):
    count: float

    def approxSize(self):
        return 8

    def __iadd__(self, other):
        self.count += other.count
        return self

    def iscale(self, value):
        self.count *= value
        return self

    def finalize(self, finalizer):
        pass


@define
class RawSelectionFlow(ResultBase):
    cuts: list[str]

    cutflow: dict[str, Scalar]
    n_minus_one: dict[str, Scalar]
    one_cut: dict[str, Scalar]

    def approxSize(self):
        return 30 * len(self.cuts)

    def __iadd__(self, other):
        if self.cuts != other.cuts:
            raise RuntimeError()
        for x in self.cutflow:
            self.cutflow[x] = self.cutflow[x] + other.cutflow[x]
        for x in self.n_minus_one:
            self.n_minus_one[x] = self.n_minus_one[x] + other.n_minus_one[x]
        for x in self.one_cut:
            self.one_cut[x] = self.one_cut[x] + other.one_cut[x]
        return self

    def iscale(self, value):
        return self

    def finalize(self, finalizer):
        pass


class MCNormalization(enum.Enum):
    """
    Event-weight convention used to normalize an MC sample to ``lumi * x_sec``.

    Must match how the sample's histograms are filled:
    ``unit`` for unweighted events, ``sign_genweight`` for sign(genWeight)
    (``PosNegGenWeight``), ``genweight`` for the full genWeight.
    """

    unit = "unit"
    sign_genweight = "sign_genweight"
    genweight = "genweight"


GEN_WEIGHT_SUM_NAME = "_gen_weight_sum"


@define
class GenWeightSum(ResultBase):
    """
    Generator-weight sums over every processed MC event, before any selection.

    Filled once per chunk at sample level, only for samples whose
    mc_normalization is not ``unit``. ``n_events`` is the number of events
    summed and must match the sample provenance. Never scaled.
    """

    sum_sign_genweight: float
    sum_genweight: float
    n_events: int

    def __iadd__(self, other):
        self.sum_sign_genweight += other.sum_sign_genweight
        self.sum_genweight += other.sum_genweight
        self.n_events += other.n_events
        return self

    def approxSize(self):
        return 24

    def iscale(self, value):
        return self

    def finalize(self, finalizer):
        pass


def configureConverter(conv):
    @conv.register_structure_hook
    def _(val: Any, _) -> hist.Hist:
        return val

    @conv.register_unstructure_hook
    def _(val: hist.Hist) -> hist.Hist:
        return val

    @conv.register_structure_hook
    def _(val: Scalar, _) -> Scalar:
        return val

    @conv.register_unstructure_hook
    def _(val: Scalar) -> Scalar:
        return val

    @conv.register_structure_hook
    def _(val: Array, _) -> Array:
        return val

    @conv.register_unstructure_hook
    def _(val: Array) -> Array:
        return val

    union_strategy = ft.partial(configure_tagged_union, tag_name="result_type")
    include_subclasses(ResultBase, conv, union_strategy=union_strategy)


configureConverter(converter)


def iFilterResultGroup(rg, keep_patterns, current_path=None):
    from fnmatch import fnmatch

    if current_path is None:
        current_path = ()
    new_results = {}
    for k, v in rg.results.items():
        sub_path = current_path + (k,)
        if k.startswith("_"):
            new_results[k] = v
            continue

        if isinstance(v, ResultGroup):
            filtered_v = iFilterResultGroup(v, keep_patterns, sub_path)
            if filtered_v.results:
                new_results[k] = filtered_v
        else:
            keep = False
            for pattern in keep_patterns:
                if len(sub_path) == len(pattern) and all(
                    fnmatch(sp, p) for sp, p in zip(sub_path, pattern)
                ):
                    keep = True
                    break
            if keep:
                new_results[k] = v

    rg.results = new_results
    return rg


def loadResults(paths, peek_only=False, keep_patterns=None, return_file_sizes=False):
    all_paths = paths
    ret = None
    file_sizes = {}
    func = ResultGroup.peekBytes if peek_only else ResultGroup.fromBytes
    used_paths = set()
    for p in progbar(iterPaths(all_paths)):
        if p in used_paths:
            continue
        used_paths.add(p)

        with open(p, "rb") as f:
            result = func(f.read())

        if keep_patterns is not None:
            iFilterResultGroup(result, keep_patterns)

        for r in result.results.values():
            r.addMetadataRecursive({"source_file": str(p)})

        if return_file_sizes:
            file_sizes[str(p)] = result.approxSize()

        if ret is None:
            ret = result
        else:
            ret += result
    if return_file_sizes:
        return ret, file_sizes
    else:
        return ret


def mcNormalization(sample_data, processed_events):
    """
    Return the denominator normalizing an MC sample to ``lumi * x_sec``.

    The convention is the sample's ``mc_normalization`` metadata, set per
    event collection in the analysis configuration. Results without it,
    including those written before it existed, use ``unit``.
    """
    meta = sample_data.metadata
    sample = f"{meta['dataset_name']}--{meta['sample_name']}"
    mode = meta.get("mc_normalization", MCNormalization.unit.value)
    try:
        mode = MCNormalization(mode)
    except ValueError:
        raise ValueError(
            f"Sample {sample}: invalid mc_normalization {mode!r}, expected one "
            f"of {[m.value for m in MCNormalization]}."
        ) from None
    if mode is MCNormalization.unit:
        return processed_events

    if GEN_WEIGHT_SUM_NAME not in sample_data.results:
        raise ResultIntegrityError(
            f"Sample {sample}: mc_normalization {mode.value!r} requires "
            f"generator-weight sums, which this result does not have (written "
            f"by an older version, or the sample has no genWeight branch)."
        )
    gen = sample_data[GEN_WEIGHT_SUM_NAME]
    if gen.n_events != processed_events:
        raise ResultIntegrityError(
            f"Sample {sample}: generator-weight sums cover {gen.n_events} events "
            f"but provenance has {processed_events}."
        )
    if mode is MCNormalization.sign_genweight:
        denominator = gen.sum_sign_genweight
    else:
        denominator = gen.sum_genweight
    if denominator <= 0:
        raise ResultIntegrityError(
            f"Sample {sample}: non-positive {mode.value} normalization "
            f"({denominator}) over {gen.n_events} events."
        )
    return denominator


def droppedSamples(results, drop_sample_pattern):
    """(dataset, sample) keys matched by ``drop_sample_pattern``."""
    out = set()
    if drop_sample_pattern is None:
        return out
    for dataset, _ in globWithMeta(results, ["*"]):
        for s in dataset:
            _, meta = getWithMeta(results, [dataset.name, s])
            if drop_sample_pattern.match(meta):
                out.add((dataset.name, s))
    return out


def mergeAndScale(
    results,
    drop_sample_pattern=None,
    luminosity_override: float | None = None,
    completeness=None,
    evaluation=None,
):
    """Merge samples and normalize MC to an integrated luminosity.

    By default the luminosity stored in each sample's era metadata is used.
    ``luminosity_override`` is intended for explicit luminosity projections; it
    changes both the MC normalization and the merged metadata used by plot
    annotations without modifying the serialized input result files.

    Normalization (unchanged for complete samples):

    * MC: ``lumi * x_sec / D`` with ``D`` from ``mcNormalization`` -- the
      processed event count (``unit``) or the sum of sign(genWeight) /
      genWeight over the processed events (``sign_genweight`` / ``genweight``);
    * Data: not normalized.

    ``completeness`` (``analyzer.core.completeness.CompletenessPolicy``)
    controls incomplete samples; ``None`` is the ``legacy`` policy, the
    shared-framework default: no completeness evaluation, incomplete data
    scaled by ``n_events / processed`` (an extrapolation), incomplete MC
    normalized with the processed-subset denominator.  ``strict`` raises
    ``CompletenessError`` before anything is scaled unless every consumed and
    expected sample is complete; ``diagnostic`` never scales data, applies the
    policy's ``mc_policy`` to incomplete MC and labels every merged dataset
    with its completeness (``metadata["completeness"]``), but still refuses
    duplicate / overlapping / out-of-range provenance and contradictory
    metadata.  ``evaluation`` is
    a precomputed ``CompletenessReport`` (e.g. over all postprocessing input
    files); otherwise it is evaluated here from the results' provenance.
    """
    from analyzer.core.completeness import CompletenessPolicy

    policy = completeness if completeness is not None else CompletenessPolicy()
    if luminosity_override is not None and luminosity_override <= 0:
        raise ValueError("luminosity_override must be positive")

    dropped = droppedSamples(results, drop_sample_pattern)
    if policy.mode != "legacy" and evaluation is None:
        evaluation = policy.evaluateResults(results, exclude=dropped)
    if policy.mode == "diagnostic":
        evaluation.raiseIfInvalid("mergeAndScale inputs")
    if policy.mode == "strict":
        consumed = [
            (d.name, s) for d, _ in globWithMeta(results, ["*"]) for s in d if (d.name, s) not in dropped
        ]
        bad = [k for k in consumed if not (evaluation.get(*k) and evaluation.get(*k).complete)]
        if bad or not evaluation.complete:
            evaluation.raiseIfIncomplete("mergeAndScale inputs")

    for dataset, meta in globWithMeta(results, ["*"]):
        total = None
        sample_status = {}
        for s in dataset:
            if (dataset.name, s) in dropped:
                logger.info(f"Dropping sample {dataset.name}--{s}")
                continue
            sample_data = dataset[s]
            s_meta = sample_data.metadata
            provenance = sample_data["_provenance"]
            processed_events = provenance.chunked_events
            status = evaluation.get(dataset.name, s) if evaluation is not None else None
            complete = bool(status is not None and status.complete)
            sample_name = f"{dataset.name}--{s}"
            if s_meta["sample_type"] == "MC":
                source_lumi = s_meta["era"]["lumi"]
                lumi = (
                    luminosity_override
                    if luminosity_override is not None
                    else source_lumi
                )
                xs = s_meta["x_sec"]
                mc_policy = policy.mc_policy if (policy.mode == "diagnostic" and not complete) else None
                if mc_policy == "unnormalized":
                    denominator = None
                elif mc_policy == "full_sample_denominator":
                    mode = s_meta.get("mc_normalization", MCNormalization.unit.value)
                    if mode != MCNormalization.unit.value:
                        raise ResultIntegrityError(
                            f"Sample {sample_name}: full-sample normalization needs the "
                            f"full-sample generator-weight sum ({mode}), which an incomplete "
                            "result does not have; use subset_extrapolated or unnormalized."
                        )
                    denominator = s_meta["n_events"]
                else:
                    denominator = mcNormalization(sample_data, processed_events)
                if denominator is not None:
                    if not denominator or denominator <= 0:
                        raise ResultIntegrityError(
                            f"Sample {sample_name}: invalid normalization denominator {denominator} "
                            f"({processed_events} processed events)."
                        )
                    sample_data.iscale(lumi * xs / denominator)
                if luminosity_override is not None:
                    s_meta["era"].setdefault("source_lumi", source_lumi)
                    s_meta["era"]["lumi"] = luminosity_override
            elif s_meta["sample_type"] == "Data":
                if policy.mode == "legacy":
                    expected_nevents = s_meta["n_events"]
                    if not processed_events:
                        raise ResultIntegrityError(f"Sample {sample_name}: no processed events.")
                    factor = expected_nevents / processed_events
                    if factor != 1:
                        logger.warning(
                            f"Data sample {sample_name} is incomplete ({processed_events} of "
                            f"{expected_nevents} events): legacy policy extrapolates it by "
                            f"{factor:.6g}. Use a strict or diagnostic completeness policy."
                        )
                    sample_data.iscale(factor)
                # strict / diagnostic: observed counts, never extrapolated
            if policy.mode != "legacy":
                sample_status[s] = dict(
                    status=status.status if status is not None else "unknown",
                    processed_events=processed_events,
                    expected_events=status.expected_events if status is not None else s_meta.get("n_events"),
                    issues=list(status.issues) if status is not None else [],
                )
                sample_data._metadata["completeness"] = sample_status[s]
            if total is None:
                total = sample_data
            else:
                total += sample_data

        merged_metadata = commonDict(dataset[x] for x in dataset)
        total.name = dataset.name
        total._metadata = merged_metadata
        if policy.mode != "legacy":
            total._metadata["completeness"] = dict(
                policy=policy.mode,
                mc_policy=policy.mc_policy,
                status="complete" if all(v["status"] == "complete" for v in sample_status.values()) else "incomplete",
                samples=sample_status,
            )
        results.addResult(total)
    return results


@define
class ResultStatus:
    dataset_name: str
    sample_name: str
    events_expected: int
    events_found: int

    @property
    def frac_complete(self):
        return self.events_found / self.events_expected


def checkResults(paths):
    results = loadResults(paths, peek_only=True)
    ret = []
    for prov, meta in globWithMeta(results, ["*", "*", "_provenance"]):
        expected = meta["n_events"]
        found = prov.chunked_events
        dataset_name = meta["dataset_name"]
        sample_name = meta["sample_name"]
        ret.append(ResultStatus(dataset_name, sample_name, expected, found))
    return ret
