import numpy as np
import pytest
import torch

import sandevistan as sdv


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def ema64(x, period, skip=0):
    x = np.asarray(x, dtype=np.float64)
    out = np.full_like(x, np.nan)
    counts = np.zeros(x.shape[1:], dtype=np.int64)
    state = np.zeros(x.shape[1:], dtype=np.float64)
    for i, row in enumerate(x):
        valid = np.isfinite(row)
        seed = counts < skip + period
        counts += valid & seed
        take = valid & seed & (counts > skip)
        state = np.where(take, state + row, state)
        state = np.where(take & (counts == skip + period), state / period, state)
        state = np.where(valid & ~seed, state + (row - state) * (2 / (period + 1)), state)
        out[i] = np.where(counts >= skip + period, state, np.nan)
    return out


def macd64(x, fast, slow, signal):
    fast, slow = sorted((fast, slow))
    dif = ema64(x, fast, slow - fast) - ema64(x, slow)
    dea = ema64(dif, signal)
    return np.where(np.isnan(dea), np.nan, dif), dea, dif - dea


def close_enough(out, ref):
    np.testing.assert_array_equal(np.isnan(out), np.isnan(ref))
    np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-5, equal_nan=True)


@cuda_only
@pytest.mark.parametrize("width", [1, 127, 1025, 4096])
@pytest.mark.parametrize("periods", [(12, 26, 9), (5, 35, 5), (26, 12, 9)])
def test_talib_alignment(width, periods):
    rng = np.random.default_rng(651)
    x = (100 + rng.normal(size=(81, width)) * 3).astype(np.float32)
    x64 = x.astype(np.float64)
    on_device = torch.from_numpy(x).cuda()
    fast, slow, signal = periods
    outputs = sdv.compute((*sdv.macd(on_device, *periods), sdv.ema(on_device, fast),
                           sdv.rolling_mean(on_device, slow), sdv.rolling_std(on_device, slow, 0)))
    outputs = [o.cpu().numpy() for o in outputs]
    expected = (*macd64(x, *periods), ema64(x, fast))
    for actual, ref in zip(outputs[:4], expected):
        close_enough(actual, ref)
    windows = np.lib.stride_tricks.sliding_window_view(x64, slow, axis=0)
    mean, std = np.full_like(x64, np.nan), np.full_like(x64, np.nan)
    mean[slow - 1:] = windows.mean(axis=-1)
    std[slow - 1:] = windows.std(axis=-1)
    close_enough(outputs[4], mean)
    close_enough(outputs[5], std)
    try:
        import talib
    except ImportError:
        return
    for col in sorted({0, width // 2, width - 1}):
        sample = x64[:, col].copy()
        actual = (*talib.MACD(sample, fast, slow, signal),
                  talib.EMA(sample, fast), talib.SMA(sample, slow), talib.STDDEV(sample, slow))
        for got, native in zip(outputs, actual):
            close_enough(got[:, col], native)


@cuda_only
def test_panel_warmup_and_suspensions():
    x = np.arange(84, dtype=np.float32).reshape(28, 3)
    x[:3, 0] = np.nan
    x[:6, 1] = np.nan
    x[11:13, 1] = np.nan
    x[15:17, 0] = np.inf
    actual = sdv.ema(torch.from_numpy(x).cuda(), 5).compute().cpu().numpy()
    close_enough(actual, ema64(x, 5))
    assert actual[7, 0] == x[3:8, 0].mean()
    assert actual[10, 1] == actual[11, 1] == actual[12, 1] and np.isnan(actual[9, 1])
    assert actual[14, 0] == actual[15, 0] == actual[16, 0]


def test_infer_lookback_uses_aligned_combinations_and_deep_graphs():
    x = torch.empty((100, 9), device="meta")
    a, b, s = (sdv.param(name) for name in ("a", "b", "s"))
    assert sdv.infer_lookback(sdv.ema(sdv.ema(x, a), b), {"a": [2, 12], "b": [15, 2]}) == 15
    macd = sdv.macd(x, a, b, s)
    assert sdv.infer_lookback(macd, {"a": [3, 6], "b": [9, 12], "s": [7, 2]}) == 14
    expr = sdv.cs_zscore(sdv.rolling_std(sdv.shift(sdv.ema(x, 7), 5), 4))
    for _ in range(2501):
        expr = expr + 1
    assert sdv.infer_lookback(expr) == 14


@cuda_only
def test_search_aligns_warmup_and_rejects_too_short_slices():
    x = torch.rand((50, 127), device="cuda")
    expr = sdv.ema(x, sdv.param("period"))
    periods = {"period": [3, 13]}
    result = sdv.grid_search(expr, periods, x, slices={"all": (0, 50), "late": (20, 50)})
    assert result.effective_start_idx == 12
    assert result.ic_slices["all"].valid_days.tolist() == [38, 38]
    assert result.ic_slices["late"].valid_days.tolist() == [30, 30]
    assert result.daily_ic[0, 2:12].isfinite().all()
    assert sdv.grid_search(expr, periods, x, warmup_bars=15).effective_start_idx == 15
    with pytest.raises(ValueError, match="warmup"):
        sdv.grid_search(expr, periods, x, slices={"early": (0, 12)})
    with pytest.raises(ValueError, match="warmup"):
        sdv.grid_search(expr, {"period": [51]}, x)
    with pytest.raises(ValueError, match="integer"):
        sdv.grid_search(expr, {"period": [3.5]}, x)
    with pytest.raises(ValueError, match="integer"):
        sdv.compute_grid(expr, {"period": [2, True]})
    with pytest.raises(ValueError, match="fast"):
        sdv.compute_grid(sdv.macd(x, sdv.param("fast"), 8, 2)[0], {"fast": [9]})


@cuda_only
def test_precision_improves_long_ema_and_has_separate_cache(monkeypatch):
    import triton
    from sandevistan.codegen import _KERNEL_CACHE

    assert sdv.CompileConfig().max_stateful_ops == 6
    assert sdv.CompileConfig(compute_dtype=torch.float32).max_stateful_ops == 12
    assert sdv.CompileConfig(compute_dtype=torch.float64, max_stateful_ops=12).max_stateful_ops == 12
    with pytest.raises(ValueError, match="compute_dtype"):
        sdv.CompileConfig(compute_dtype="float16")

    rng = np.random.default_rng(74)
    panel = (1e6 + rng.normal(size=(4096, 7))).astype(np.float32)
    x = torch.from_numpy(panel).cuda()
    period = sdv.param("period")
    expr = sdv.ema(x, period)
    configs = [sdv.CompileConfig(compute_dtype=dtype) for dtype in ("float64", "float32")]
    reference = ema64(panel, 199).astype(np.float32)
    sdv.clear_cache()
    compiles = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **kw: compiles.append(fn.name))
    errors = []
    for config in configs:
        result = sdv.compute_grid(expr, {"period": [199]}, config=config)
        errors.append(np.nanmax(np.abs(result[0].cpu().numpy() - reference)))
        assert result.dtype == torch.float32
        sdv.compute_grid(expr, {"period": [12, 13]}, config=config)
    assert errors[0] * 4 < errors[1]
    assert len(_KERNEL_CACHE) == len(set(compiles)) == len(compiles) == 2
    assert all(entry.compile_count == 1 for entry in _KERNEL_CACHE.values())


@cuda_only
def test_param_macd_matches_individual_with_leading_nulls():
    rng = np.random.default_rng(57)
    x = rng.normal(size=(62, 19)).astype(np.float32)
    x[:5, :3] = np.nan
    close = torch.from_numpy(x).cuda()
    params = {"f": [12, 5], "s": [26, 35], "q": [9, 5]}
    exprs = sdv.macd(close, *(sdv.param(k) for k in params))
    for line, expr in enumerate(exprs):
        result = sdv.compute_grid(expr, params).cpu().numpy()
        for i, periods in enumerate(zip(*params.values())):
            close_enough(result[i], macd64(x, *periods)[line])


@cuda_only
def test_rank_reuse_across_widths_and_wide_fallback(monkeypatch):
    import triton
    from sandevistan.eval import _daily_spearman, _prepare_return_order, _rank_sorted_kernel

    _rank_sorted_kernel.device_caches.clear()
    compiles = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **kw: compiles.append(fn.name))
    for n in (127, 1025, 4097):
        ret = (torch.arange(n, device="cuda") % 11).float().repeat(4, 1)
        ret[0, ::5] = torch.nan
        panel = ret.expand(3, 4, n).contiguous()
        panel[1, 1, ::3] = torch.nan
        panel[2, 2, ::2] = torch.inf
        panel[:, 3] = 1.0
        sorted_output = torch.empty((3, 4), device="cuda")
        repeated_output = torch.empty_like(sorted_output)
        _daily_spearman(panel, ret, sorted_output, return_order=_prepare_return_order(ret))
        _daily_spearman(panel, ret, repeated_output)
        torch.testing.assert_close(sorted_output, repeated_output, atol=0, rtol=0, equal_nan=True)
    assert compiles.count("_rank_sorted_kernel") == 2  # ordinary ranks and paired reuse

    ret = (torch.arange(17003, device="cuda") % 17).float().repeat(2, 1)
    panel = ret.neg()[None]
    panel[:, 0, ::4] = torch.nan
    ret[1, ::5] = torch.inf
    out = torch.empty((1, 2), device="cuda")
    assert _prepare_return_order(ret) is None
    _daily_spearman(panel, ret, out)
    torch.testing.assert_close(out, -torch.ones_like(out))
