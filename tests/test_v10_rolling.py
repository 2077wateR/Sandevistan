"""Numerical and compiler acceptance tests for the fixed-window kernels."""

import math
import re

import numpy as np
import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan import partition


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
UNARY = ("rolling_sum", "decay_linear", "rolling_max", "rolling_min", "ts_argmax", "ts_argmin", "ts_rank")


def numpy_rolling(x, y, d, ddof=0):
    """Independent centered, vectorized FP64 reference with full-window masks."""
    shape = x.shape
    out = {name: np.full(shape, np.nan) for name in (*UNARY, "rolling_cov", "rolling_corr")}
    if d > len(x):
        return out
    a, b = (np.lib.stride_tricks.sliding_window_view(z.astype(np.float64), d, axis=0) for z in (x, y))
    valid_a = np.isfinite(a).all(axis=-1)
    valid_pair = valid_a & np.isfinite(b).all(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dx, dy = (z - z.mean(axis=-1, keepdims=True) for z in (a, b))
        xx, yy, xy = ((u * v).sum(axis=-1) for u, v in ((dx, dx), (dy, dy), (dx, dy)))
        values = (
            a.sum(axis=-1),
            (a * np.arange(1, d + 1)).sum(axis=-1) / (d * (d + 1) / 2),
            a.max(axis=-1), a.min(axis=-1), a.argmax(axis=-1), a.argmin(axis=-1),
            ((a < a[..., -1:]).sum(axis=-1) + ((a == a[..., -1:]).sum(axis=-1) + 1) / 2) / d,
            xy / (d - ddof),
            np.where((xx > 1e-15 * d) & (yy > 1e-15 * d), (xy / np.sqrt(xx * yy)).clip(-1, 1), np.nan),
        )
    for idx, (name, value) in enumerate(zip(out, values)):
        out[name][d - 1:] = np.where(valid_a if idx < len(UNARY) else valid_pair, value, np.nan)
    return out


def assert_panel(actual, reference):
    panel = actual.cpu().numpy()
    np.testing.assert_array_equal(np.isnan(panel), np.isnan(reference))
    np.testing.assert_allclose(panel, reference, atol=1e-5, rtol=1e-5, equal_nan=True)


def operators(x, y, d, ddof=0):
    exprs = {name: getattr(sdv, name)(x, d) for name in UNARY}
    exprs["rolling_cov"] = sdv.rolling_cov(x, y, d, ddof=ddof)
    if d > 1:
        exprs["rolling_corr"] = sdv.rolling_corr(x, y, d)
    return exprs


@pytest.mark.parametrize("d", [1, 2, 5, 20, 60])
@pytest.mark.parametrize("n", [1, 127, 129, 1025, 4096])
def test_numpy_matrix(d, n):
    rng = np.random.default_rng(794 + d)
    x, y = rng.uniform(-4, 10, size=(2, 75, n)).astype(np.float32)
    x[0, 0] = np.nan
    x[5, ::17] = np.inf
    x[36, ::29] = -np.inf
    y[17, ::13] = np.nan
    y[40, ::31] = np.inf
    x[:, -1] = np.round(x[:, -1])
    target = numpy_rolling(x, y, d, ddof=int(d > 1))
    exprs = operators(torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda(), d, ddof=int(d > 1))
    for name, actual in sdv.compute(exprs).items():
        assert_panel(actual, target[name])


def test_ties_constant_and_nonfinite_recovery():
    line = [2, 7, 7, -3, -3, 7, np.nan, 1, 1, 1, -np.inf, 5, 5, -3, -3, np.inf, 6, 6, 6, 3]
    x = np.stack((line, [1e6 + 0.1] * len(line)), axis=1).astype(np.float32)
    y = np.flip(x, axis=0).copy()
    gpu = [torch.from_numpy(z).cuda() for z in (x, y)]
    actual = sdv.compute(operators(*gpu, 4))
    target = numpy_rolling(x, y, 4)
    for name, result in actual.items():
        assert_panel(result, target[name])
    assert actual["ts_argmax"][3, 0].item() == 1
    assert actual["ts_argmin"][4, 0].item() == 2
    assert actual["rolling_corr"][:, 1].isnan().all()
    assert actual["rolling_cov"][3:, 1].eq(0).all()


def test_precision_after_extreme_anchor_and_at_large_price_level():
    x = np.array([1e29, 3, -2, 4, 0.125, np.inf, 5, 6, 7, -1e35, 8, 2, 5, -7], np.float32)[:, None]
    x_device = torch.from_numpy(x).cuda()
    ref = numpy_rolling(x, x, 3)
    for op in ("rolling_sum", "decay_linear"):
        assert_panel(getattr(sdv, op)(x_device, 3).compute(), ref[op])
    rng = np.random.default_rng(2789)
    # Broadcast Gaussian shocks that occasionally cross one FP32 ULP at 1e6.
    x, y = (1e6 + 1e-2 * rng.standard_normal((2, 171, 33))).astype(np.float32)
    x[:, 1] = np.float32(1e6 + 0.1)
    for d in (5, 60):
        target = numpy_rolling(x, y, d, ddof=1)
        x_device, y_device = (torch.from_numpy(z).cuda() for z in (x, y))
        cov, corr = sdv.compute((sdv.rolling_cov(x_device, y_device, d), sdv.rolling_corr(x_device, y_device, d)),
                                config=sdv.CompileConfig(compute_dtype="fp32"))
        assert_panel(cov, target["rolling_cov"])
        assert_panel(corr, target["rolling_corr"])
        assert corr[:, 1].isnan().all()
        assert not corr.isinf().any()


def test_sum_and_decay_preserve_three_scales_through_cancellation():
    huge, mid = np.float32(1e35), np.float32(1e17)
    sum_input = np.array([huge, mid, 1, -mid, -huge, 0, 2, 3, 4, 5], dtype=np.float32)
    decay_input = np.array([8 * huge, 2 * mid, 0, -mid, 0.125, 0, 0, -huge, 2, 3, 4, 5], dtype=np.float32)
    for op, values, d in ((sdv.rolling_sum, sum_input, 5), (sdv.decay_linear, decay_input, 8)):
        x = torch.from_numpy(values[:, None]).cuda()
        weights = range(1, d + 1) if op is sdv.decay_linear else [1] * d
        expected = [math.nan] * (d - 1)
        normalization = sum(weights) if op is sdv.decay_linear else 1
        expected.extend(math.fsum(w * float(v) for w, v in zip(weights, values[i:i + d])) / normalization
                        for i in range(len(values) - d + 1))
        assert_panel(op(x, d).compute(), np.asarray(expected)[:, None])


def test_fusion_barriers_merge_peer_outputs():
    x = torch.rand((17, 129), device="cuda")
    y = torch.rand_like(x)
    roots = (sdv.rolling_max(x, 5), sdv.ts_argmax(x, 5), sdv.rolling_cov(x, y, 6), sdv.rolling_corr(x, y, 6))
    stages = partition._partition(roots).stages
    assert len(stages) == 2 and isinstance(stages[0], partition.RollingExtremaStage)
    assert all(len(stage.output_gids) == 2 for stage in stages)
    assert len(partition._partition(roots[0] + roots[1]).stages) == 2
    for a, b in zip(sdv.compute(roots), map(sdv.compute, roots)):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    for d in (1, 19):
        assert sdv.rolling_sum(x, d).compute().shape == x.shape


def test_shape_window_and_batch_reuse_without_spills(monkeypatch):
    from sandevistan import rolling_triton

    for kernel in rolling_triton.KERNELS:
        kernel.device_caches.clear()
    calls = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **_: calls.append(fn.name))
    for t, n, b, d in ((29, 127, 1, 5), (35, 129, 3, 2), (37, 1025, 2, 20)):
        x = torch.rand((t, n), device="cuda")
        y = torch.rand_like(x)
        derived = x if b == 1 else sdv.ema(x, sdv.param("p"))
        outputs = operators(derived, y, d, ddof=int(b > 1))
        extrema = sum(outputs.pop(name) for name in partition._EXTREMA_OPS)
        pairs = outputs.pop("rolling_cov") + outputs.pop("rolling_corr")
        expressions = (*outputs.values(), extrema, pairs)
        for expr in expressions:
            out = sdv.compute(expr) if b == 1 else sdv.compute_grid(expr, {"p": [2] * b})
            assert out.shape == ((t, n) if b == 1 else (b, t, n))
    for kernel in rolling_triton.KERNELS:
        if kernel.__name__ == "_rolling_prod_kernel":
            continue
        binaries = [b for cache, *_ in kernel.device_caches.values() for b in cache.values()]
        assert len(binaries) == 1 and binaries[0].n_spills == 0
        assert calls.count(kernel.__name__) == 1


def test_grid_lookback_and_broadcast_inputs():
    generator = torch.Generator(device="cuda").manual_seed(90)
    x = torch.rand((50, 21), device="cuda", generator=generator)
    y = torch.rand(x.shape, device=x.device, generator=generator)
    ema = sdv.ema(x, sdv.param("p"))
    rank = sdv.ts_rank(ema, 7)
    corr = sdv.rolling_corr(ema, y, 7)
    expr = rank + corr
    params = {"p": [2, 4, 6]}
    assert sdv.infer_lookback(expr, params) == 11
    result = sdv.grid_search(expr, params, y, param_chunk_size=2)
    assert result.effective_start_idx == 11
    reference = torch.stack([sdv.ts_rank(sdv.ema(x, p), 7).compute()
                             + sdv.rolling_corr(sdv.ema(x, p), y, 7).compute() for p in params["p"]])
    torch.testing.assert_close(sdv.compute_grid(expr, params), reference, equal_nan=True)
    zero = sdv.rolling_cov(ema, sdv.param("constant"), 7)
    assert sdv.compute_grid(zero, {**params, "constant": [1, 2, 3]})[:, 11:].eq(0).all()
    assert sdv.infer_lookback(sdv.rolling_sum(sdv.shift(x, 3), 7)) == 9
    with pytest.raises(ValueError, match="warmup"):
        sdv.grid_search(sdv.ts_rank(ema, 51), params, y)


def test_validation_aliases_chain_and_mtf_bucket_reuse():
    x = torch.rand((100, 8), device="cuda")
    for name in UNARY:
        for invalid in (0, -1, 1.5, True, sdv.param("d")):
            with pytest.raises((TypeError, ValueError)):
                getattr(sdv, name)(x, invalid)
    for args in [(0, 0), (2, -1), (2, 2), (2, 0.5), (2, True), (1, 1)]:
        with pytest.raises(ValueError):
            sdv.rolling_cov(x, x, *args)
    with pytest.raises(ValueError):
        sdv.rolling_corr(x, x, 1)
    with pytest.raises((TypeError, ValueError), match=r"^period \(span\)"):
        sdv.rsi(x, 0)
    for shorthand, spelling in (("fp64", "float64"), ("fp32", "float32")):
        assert sdv.CompileConfig(compute_dtype=shorthand) == sdv.CompileConfig(compute_dtype=spelling)
    expr = sdv.ema(x, 2)
    for name in UNARY:
        assert getattr(expr, name)(5).op == getattr(sdv, name)(expr, 5).op
    for name in ("ewm_mean", "ewm_var", "ffill", "diff", "pct_change"):
        kwargs = {"span": 4} if name.startswith("ewm") else {}
        assert getattr(expr, name)(**kwargs).op == getattr(sdv, name)(expr, **kwargs).op
    assert expr.rolling_corr(x, 3).op == "rolling_corr"
    assert expr.rolling_cov(x, 3, 0).attrs["ddof"] == 0
    tf = sdv.build_timeframe_index(np.arange(100) * 60, "5m")
    for mode in ("closed", "live"):
        source = sdv.inspect_code(sdv.macd(x, timeframe=tf, mtf_mode=mode))
        assert len(re.findall(r"^    bucket_last_\d+ = ", source, re.MULTILINE)) == 2
