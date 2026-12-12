import math

import pytest
import torch
import triton

import sandevistan as sdv

from test_correctness import assert_close


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def factor(close, fast, slow, signal, scale=2.0, *, mixed=False):
    dif = sdv.ema(close, fast) - sdv.ema(close, slow)
    macd = scale * (dif - sdv.ema(dif, signal))
    if mixed:
        volatility = sdv.rolling_std(dif, 5)
        return sdv.cs_zscore(sdv.shift(macd, 1) / (volatility + 0.01))
    return macd


def average_ranks(x):
    # Independent tie-aware reference using counts of smaller and equal values.
    a, b = x[:, None], x[None, :]
    return (b < a).sum(1).double() + ((b == a).sum(1).double() + 1) / 2


def reference_ic(factors, returns, ranked=False):
    result = torch.full(factors.shape[:2], torch.nan)
    for i, factor_panel in enumerate(factors.double().cpu()):
        for t, (x, y) in enumerate(zip(factor_panel, returns.double().cpu())):
            valid = x.isfinite() & y.isfinite()
            x, y = x[valid], y[valid]
            if x.numel() < 2:
                continue
            if ranked:
                x, y = average_ranks(x), average_ranks(y)
            x, y = x - x.mean(), y - y.mean()
            norm = x.norm() * y.norm()
            if norm > 0:
                result[i, t] = x.dot(y) / norm
    return result.cuda()


@pytest.mark.parametrize("mixed", [False, True])
def test_grid_matches_individual_and_slice_reference(mixed):
    generator = torch.Generator(device="cuda").manual_seed(517)
    close = torch.randn((27, 17), device="cuda", generator=generator)
    close[:5, 0] = torch.nan
    returns = torch.randint(-3, 4, close.shape, device="cuda", generator=generator).float()
    returns[3:6, ::3] = torch.nan
    returns[10] = 1
    params = {"fast": [3, 4, 5], "slow": [7, 8, 9], "signal": [3, 4, 2], "scale": [2, -2, 0]}
    expr = factor(close, *(sdv.param(name) for name in params), mixed=mixed)
    reference = torch.stack([factor(close, *values, mixed=mixed).compute() for values in zip(*params.values())])
    assert_close(sdv.compute_grid(expr, params), reference)
    windows = {"all": (0, 27), "bull": (8, 17), "bear": (17, 27), "single": (15, 16)}
    result = sdv.grid_search(expr, params, returns, metrics=("ic", "rank_ic"), slices=windows, param_chunk_size=2)
    for actual, stats, ranked in ((result.daily_ic, result.ic_slices, False), (result.daily_rank_ic, result.rank_ic_slices, True)):
        expected = reference_ic(reference, returns, ranked)
        assert_close(actual, expected)
        assert list(stats) == list(windows)
        for name, (start, end) in windows.items():
            for i, row in enumerate(expected[:, max(start, result.effective_start_idx):end]):
                sample = row[row.isfinite()]
                n = sample.numel()
                entry = stats[name]
                assert entry.valid_days.dtype == torch.int64 and entry.valid_days[i] == n
                if n:
                    assert_close(entry.ic_mean[i], sample.mean())
                    assert_close(entry.ic_win_rate[i], (sample > 0).float().mean())
                else:
                    assert entry.ic_mean[i].isnan() and entry.ic_win_rate[i].isnan()
                if n >= 2:
                    std = sample.std()
                    assert_close(entry.ic_std[i], std)
                    if std > 0:
                        assert_close(entry.icir[i], sample.mean() / std)
                    else:
                        assert entry.icir[i].isnan()
                else:
                    assert entry.icir[i].isnan() and entry.ic_std[i].isnan()


@pytest.mark.parametrize("width", [1, 127, 1025, 4096, 4097])
def test_ic_pairwise_nonfinite_and_degenerate_rows(width):
    source = torch.arange(width, dtype=torch.float32, device="cuda") % 7
    close = source.repeat(6, 1)
    ret = (6 - source).repeat(6, 1)
    close[1] = 1e6 + 0.1
    close[2] = torch.nan
    close[3, ::2] = torch.inf
    ret[3, 1::4] = -torch.inf
    ret[4, 1:] = torch.nan
    ret[5, ::3] = torch.nan
    expr = sdv.shift(close, 0) * sdv.param("s")
    result = sdv.grid_search(expr, {"s": [1]}, ret, metrics=("ic", "rank_ic"))
    expected = torch.tensor([[-1, torch.nan, torch.nan, -1, torch.nan, -1]], device="cuda")
    if width == 1:
        expected[:] = torch.nan
    assert_close(result.daily_ic, expected)
    assert_close(result.daily_rank_ic, expected)


def test_chunks_and_batched_standalones_are_identical():
    g = torch.Generator(device="cuda").manual_seed(92)
    x = torch.randn((25, 39), device="cuda", generator=g)
    r = torch.randn(x.shape, device="cuda", generator=g)
    p = sdv.param("p")
    base = sdv.ema(x, p)
    expr = sdv.cs_demean(sdv.cs_rank(sdv.rolling_mean(base - sdv.shift(base, 2), 3)))
    params = {"p": 2 + torch.arange(67, device="cuda") % 19}
    assert "grid=2D" in sdv.inspect_plan(expr)
    expected = sdv.grid_search(expr, params, r, metrics=("ic", "rank_ic"), param_chunk_size=32)
    for chunk in (1, 7, 64):
        actual = sdv.grid_search(expr, params, r, metrics=("ic", "rank_ic"), param_chunk_size=chunk)
        torch.testing.assert_close(actual.daily_ic, expected.daily_ic, rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(actual.daily_rank_ic, expected.daily_rank_ic, rtol=0, atol=0, equal_nan=True)


def test_grid_does_not_recompile_across_dimension_changes(monkeypatch):
    from sandevistan.eval import _pearson_kernel

    sdv.clear_cache()
    _pearson_kernel.device_caches.clear()
    events = []
    config = sdv.CompileConfig(fuse_online_ic=False)
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **kwargs: events.append(fn.name))
    for t, n, p, chunk in ((9, 39, 3, 1), (10, 1025, 9, 7), (21, 128, 6, 4)):
        x = torch.rand(t * n + 1, device="cuda")[1:].reshape(t, n)
        expr = sdv.ema(x, sdv.param("period")) / sdv.param("scale")
        params = {"period": [2 + i % min(t - 2, 5) for i in range(p)], "scale": torch.linspace(0.5, 1.0, p, device="cuda")}
        result = sdv.grid_search(expr, params, x, param_chunk_size=chunk, config=config)
        assert result.daily_ic.shape == (p, t)
    assert len(events) == 2
    assert any(name.startswith("fused_kernel_") for name in events) and "_pearson_kernel" in events


@pytest.mark.parametrize("invalid", [-1.0, 0.0, math.inf, math.nan])
def test_invalid_spans_raise_for_sequences_and_cuda_tensors(invalid):
    x = torch.ones((2, 3), device="cuda")
    expr = sdv.ema(x, sdv.param("x"))
    for values in ([3, invalid], torch.tensor([3, invalid], device="cuda")):
        with pytest.raises(ValueError, match="period parameter"):
            sdv.compute_grid(expr, {"x": values})


def test_grid_argument_validation():
    x = torch.ones((6, 3), device="cuda")
    expr = sdv.ema(x, sdv.param("x")) + sdv.param("y")
    valid = {"x": [3, 4], "y": [1, 2]}
    for exprs in ({}, {"x": [3]}, {"x": [3], "y": [1, 2]}, {"x": [], "y": []}):
        with pytest.raises((KeyError, ValueError)):
            sdv.compute_grid(expr, exprs)
    with pytest.raises(ValueError, match="compute_grid"):
        expr.compute()
    with pytest.raises(TypeError):
        sdv.rolling_std(x, sdv.param("window"))
    for boundary in ((-1, 3), (2, 2), (3, 7), (True, 5)):
        with pytest.raises(ValueError):
            sdv.grid_search(expr, valid, x, slices={"bad": boundary})
    for size in (0, False, -2, 1.5):
        with pytest.raises((TypeError, ValueError)):
            sdv.grid_search(expr, valid, x, param_chunk_size=size)
    for returns in (x.cpu(), x.double(), x.T):
        with pytest.raises(ValueError, match="forward_returns"):
            sdv.grid_search(expr, valid, returns)


def test_large_grid_bounds_peak_cuda_memory():
    device = torch.device("cuda", torch.cuda.current_device())
    t, n, p = 2000, 4096, 256
    x = torch.rand((t, n), device=device)
    r = torch.rand_like(x)
    expr = factor(x, sdv.param("fast"), sdv.param("slow"), sdv.param("signal"))
    params = {"fast": [5 + i % 9 for i in range(p)],
              "slow": [21 + i // 9 for i in range(p)], "signal": [9] * p}
    sdv.grid_search(expr, {key: value[:1] for key, value in params.items()}, r, param_chunk_size=1)
    torch.cuda.synchronize(device)
    starting = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    result = sdv.grid_search(expr, params, r, param_chunk_size=16)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - starting
    full_grid_bytes = 4 * p * t * n
    assert result.daily_ic.shape == (p, t)
    assert torch.isfinite(result.daily_ic[:, result.effective_start_idx:]).all()
    assert peak < full_grid_bytes // 4
    print(f"Peak CUDA allocation increase: {peak:,} B vs full grid {full_grid_bytes:,} B")
