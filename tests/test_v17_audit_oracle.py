"""Regression checks for the Alpha191 storage-aware CPU oracle."""

import numpy as np
import pytest
import torch

import sandevistan as sdv
from benchmarks.stress import _alpha101_reference, alpha191
from benchmarks.stress.run_factor_zoo import oracle_panels


def test_alpha191_storage_rounding_can_change_the_finite_mask():
    panel = oracle_panels()
    factor = "alpha_113"
    mathematical = alpha191.REFERENCES[factor](panel)
    assert mathematical[249, 42] == -0.38037109375
    assert hasattr(alpha191, "STAGED_REFERENCES")
    staged = alpha191.STAGED_REFERENCES[factor](panel, sdv.CompileConfig())
    assert np.isnan(staged[249, 42])
    assert np.isfinite(staged).sum() == np.isfinite(mathematical).sum() - 1


@pytest.mark.parametrize(("config", "expected"), [
    (sdv.CompileConfig(compute_dtype="float64"), 1.0),
    (sdv.CompileConfig(compute_dtype="float32"), 0.0),
    (sdv.CompileConfig(compute_dtype="float64", max_fused_nodes=1), 0.0),
])
def test_staged_oracle_rounds_between_partition_chunks(config, expected):
    panel = torch.full((2, 1), 2**24, dtype=torch.float32)
    expr = sdv.shift(panel, 0)
    assert hasattr(_alpha101_reference, "staged_reference")
    result = _alpha101_reference.staged_reference((expr + 1) - expr, config)
    np.testing.assert_array_equal(result, np.full((2, 1), expected))


def test_staged_oracle_keeps_fp32_fused_multiply_add_through_cancellation():
    # The product's 2**-24 term is lost if the multiply rounds before subtraction.
    panel = torch.full((2, 1), 1 + 2**-12, dtype=torch.float32)
    expr = sdv.shift(panel, 0)
    result = _alpha101_reference.staged_reference(
        expr * expr - (1 + 2**-11), sdv.CompileConfig(compute_dtype="float32"))
    np.testing.assert_array_equal(result, np.full((2, 1), 2**-24))
