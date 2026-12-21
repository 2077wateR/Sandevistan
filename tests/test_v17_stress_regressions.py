"""Minimal reproductions discovered in the v1.7 stress suite."""

import numpy as np
import pytest
import torch

import sandevistan as sdv


GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@GPU
def test_group_demean_accepts_column_major_labels():
    shape = (4, 67)
    rows = np.arange(shape[0])[:, None]
    cols = np.arange(shape[1])[None, :]
    labels = np.asfortranarray((cols * 5 + rows) % 7 - 1, dtype=np.int32)
    values = np.asarray(cols * 0.75 + rows * 2, dtype=np.float32)
    values[1, 4] = np.nan
    result = np.full(shape, np.nan, dtype=np.float32)
    for index in range(shape[0]):
        for label in np.unique(labels[index]):
            valid = (labels[index] == label) & np.isfinite(values[index])
            if label >= 0 and valid.any():
                result[index, valid] = values[index, valid] - values[index, valid].mean(dtype=np.float64)
    groups = torch.from_numpy(labels).cuda()
    assert not groups.is_contiguous()
    actual = sdv.compute(sdv.cs_demean(torch.from_numpy(values).cuda(), groups)).cpu().numpy()
    np.testing.assert_array_equal(actual, result)


@GPU
@pytest.mark.parametrize("window", [5, 17])
def test_rolling_pair_preserves_exact_zero_rank_ties(window):
    time = torch.arange(3 * window, device="cuda") % window
    x = time[:, None].float().expand(-1, 2)
    pulse = (time == (window - 1) // 2).float()
    y = torch.stack([pulse, -pulse], dim=1)
    cov = sdv.rolling_cov(x, y, window)
    corr = sdv.rolling_corr(x, y, window)
    factors = (cov, corr, sdv.cs_rank(cov, ties="average"), sdv.cs_rank(corr, ties="average"))

    # The centered pulse has zero linear association with time over each period.
    for value, expected in zip(sdv.compute(factors), (0.0, 0.0, 0.75, 0.75), strict=True):
        observed = value[window - 1::window]
        torch.testing.assert_close(observed, torch.full_like(observed, expected), atol=0, rtol=0)


@GPU
def test_cluster_factors_preserve_integer_group_labels(tmp_path):
    pytest.importorskip("ray")
    values = np.tile([1, 3, 4, 10, 13], (8, 1)).astype(np.float32)
    expected = np.tile([-1, 1, -3, 3, 0], (8, 1)).astype(np.float32)
    labels = np.tile([0, 0, 1, 1, 2], (8, 1))
    groups32 = (labels + (1 << 24)).astype(np.int32)
    groups64 = tmp_path / "groups.npy"
    np.save(groups64, (labels + (1 << 53)).astype(np.int64))

    def make_factor(name, dtype):
        def factor(data):
            assert data[name].dtype == dtype
            return sdv.cs_demean(data.close, group_id=data[name])

        return factor

    source = {"inputs": {"close": values, "groups32": groups32, "groups64": groups64}, "fwd_ret": expected}
    result = sdv.cluster_eval_factors(
        {"int32": make_factor("groups32", torch.int32), "int64": make_factor("groups64", torch.int64)},
        source, num_gpus=1, metrics=("ic", "rank_ic"),
    )
    np.testing.assert_array_equal(result.summary, np.ones((2, 1, 2), dtype=np.float32))
