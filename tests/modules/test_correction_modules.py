import pytest
import awkward as ak
import numpy as np
from analyzer.core.columns import Column
from analyzer.modules.common.event_level_corrections import (
    PosNegGenWeight,
    GenWeight,
    NoiseFilter,
    GoldenLumi,
    PileupSF,
    L1PrefiringSF,
)
from analyzer.modules.common.bjet_sf import BJetShapeSF
from tests.modules.base_module_test import BaseModuleTest
from unittest.mock import MagicMock, patch
import correctionlib


class TestPosNegGenWeight(BaseModuleTest):
    @pytest.fixture
    def module(self):
        return PosNegGenWeight()

    def testModuleRuns(self, module, mockColumns):
        n = len(mockColumns["event"])
        mockColumns["genWeight"] = ak.full_like(mockColumns["event"], 1.0, dtype=float)
        self.assertModuleRunsWithoutError(module, mockColumns)

    def testInputsOutputs(self, module, mockMetadata):
        self.assertInputsCorrect(module, mockMetadata)
        self.assertOutputsCorrect(module, mockMetadata)


class TestGenWeight(BaseModuleTest):
    @pytest.fixture
    def module(self):
        return GenWeight()

    def testFullWeightIncludingZero(self, module, mockColumns):
        from analyzer.core.analyzer import genWeightSum
        from analyzer.core.datasets import SampleType
        from analyzer.core.results import GEN_WEIGHT_SUM_NAME, ResultGroup, mcNormalization

        mockColumns.metadata["sample_type"] = SampleType.MC  # should_run compares the enum
        n = len(mockColumns["event"])
        gw = np.resize([2.5, -1.25, 0.0, 1.0], n)
        mockColumns["genWeight"] = ak.Array(gw)
        out, _ = self.runModule(module, mockColumns)
        assert np.array_equal(ak.to_numpy(out["Weights.gen_weight"]), gw)
        # Denominator: zero weights contribute zero to sum(genWeight).
        s = ResultGroup("s", metadata=dict(dataset_name="d", sample_name="s", mc_normalization="genweight"))
        s.addResult(genWeightSum(mockColumns))
        assert s[GEN_WEIGHT_SUM_NAME].sum_genweight == pytest.approx(gw.sum())
        assert mcNormalization(s, n) == pytest.approx(gw.sum())

    def testInputsOutputs(self, module, mockMetadata):
        self.assertInputsCorrect(module, mockMetadata)
        self.assertOutputsCorrect(module, mockMetadata)


class TestNoiseFilter(BaseModuleTest):
    @pytest.fixture
    def module(self):
        return NoiseFilter()

    def testModuleRuns(self, module, mockColumns):
        self.assertModuleRunsWithoutError(module, mockColumns)
