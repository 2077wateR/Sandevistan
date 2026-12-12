"""Independent checks at the boundaries of the GPU ranking implementations."""

import json
import os

import numpy as np
import pandas as pd
import torch
import triton

import sandevistan as sdv
from sandevistan import _cuda_graph


def fp32_gpu(values):
    return torch.from_numpy(values.astype(np.float32)).cuda()


def reference_ranks(values, ties, pct):
    data = values if ties == "first" else np.where(np.isfinite(values), values, np.nan)
    return pd.DataFrame(data).rank(axis=1, method=ties, pct=pct).to_numpy()


def reference_spearman(x, y):
    paired = np.isfinite(x) & np.isfinite(y)
    x, y = (reference_ranks(np.where(paired, v, np.nan), "average", False) for v in (x, y))
    count = paired.sum(axis=1, keepdims=True)
    x = np.where(paired, x - (count + 1) / 2, 0.0)
    y = np.where(paired, y - (count + 1) / 2, 0.0)
    denom = np.sqrt(np.sum(x * x, axis=1) * np.sum(y * y, axis=1))
    return np.divide(np.sum(x * y, axis=1), denom, out=np.full(x.shape[0], np.nan), where=denom > 0)


def compare(actual, expected):
    values = actual.detach().cpu().numpy()
    np.testing.assert_allclose(values, expected, atol=1e-6, rtol=0, equal_nan=True)
    valid = np.isfinite(values) & np.isfinite(expected)
    return float(np.max(np.abs(values[valid] - expected[valid]), initial=0))


def run(n):
    rng = np.random.default_rng(271211 + n)
    # Two strided batches with ties, signed zeros and degenerate rows.
    x = rng.integers(-10, 11, size=(2, 67, 2 * n)).astype(np.float32)
    y = rng.integers(-7, 8, size=(67, 2 * n)).astype(np.float32)
    x[0, ::2, ::10] = np.nan
    x[1, ::3, ::14] = np.inf
    x[:, 1, :] = 0.0
    x[:, 2, ::2] = -0.0
    x[:, 3, ::22] = -np.inf
    y[5] = np.nan
    y[::4, ::8] = np.inf
    xg, yg = fp32_gpu(x)[:, :, ::2], fp32_gpu(y)[:, ::2]
    x, y = x[:, :, ::2], y[:, ::2]
    errors = {}
    for ties in ("first", "average"):
        expected = reference_ranks(x[0], ties, True)
        errors[ties] = compare(sdv.compute(sdv.cs_rank(xg[0], ties=ties)), expected)
    expected = np.stack([reference_spearman(v, y) for v in x])
    errors["batched"] = compare(sdv.cs_ic(xg, yg), expected)
    factors = {"a": sdv.shift(xg[0], 0), "b": sdv.shift(xg[1], 0)}
    panel = sdv.eval_factors(factors, yg, metrics=("rank_ic",), reuse_factor_stages=True)
    errors["ordered"] = compare(panel.daily_rank_ic, expected)
    if n == 5718:
        # Replay with different values at the same shape and check the first result stays owned.
        sdv.clear_cuda_graph_cache()
        original = sdv.compute(sdv.cs_rank(xg[0], ties="average"), use_cuda_graph=True)
        assert xg.device in _cuda_graph._GRAPHS
        replayed = sdv.compute(sdv.cs_rank(xg[1], ties="average"), use_cuda_graph=True)
        assert xg.device in _cuda_graph._GRAPHS
        errors["replayed"] = compare(replayed, reference_ranks(x[1], "average", True))
        errors["original"] = compare(original, reference_ranks(x[0], "average", True))
        sdv.clear_cuda_graph_cache()
    return errors


if __name__ == "__main__":
    widths = [1, 127, 1024, 1025, 4096, 4097, 5718, 8192, 8193]
    data = {n: run(n) for n in widths}
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                triton=triton.__version__,
                algorithm=os.getenv("SANDEVISTAN_RANK_ALGO", "auto"),
                errors=data,
            ),
            indent=2,
        )
    )
