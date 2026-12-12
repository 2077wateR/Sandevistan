import re

import numpy as np
import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan import _cuda_graph, eval as grid_eval, rolling_triton, runtime
from sandevistan.codegen import _KERNEL_CACHE
from sandevistan.epilogue import ADD, IDENTITY_EPILOGUE, MULTIPLY, Epilogue


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_online_workspace_budget_covers_long_grid_results():
    t, p, block_n = 50_000, 256, 128
    mib = 1024**2
    total = 8 * 1024 * mib
    daily_ic_bytes = t * p * 4
    for n in (1024, 2048):
        shape = (t, n)
        partial_bytes = runtime._online_bytes(shape, block_n)
        # Leave enough headroom for the results and ten sets of moments.
        peak_bytes = daily_ic_bytes + 10 * partial_bytes
        options = dict(block_n=block_n, num_sms=32, free_cuda=total, total_cuda=total,
                       fixed_bytes=daily_ic_bytes, bytes_per_param=partial_bytes, online=True)
        assert runtime.resolve_auto_chunk_size(shape, p, peak_vram_mb=peak_bytes // mib, **options) == 2
        peak_mb = (daily_ic_bytes + partial_bytes + mib - 1) // mib
        assert runtime.resolve_auto_chunk_size(shape, p, peak_vram_mb=peak_mb, **options) == 1
        with pytest.raises(MemoryError, match="needs .* bytes for one parameter"):
            runtime.resolve_auto_chunk_size(shape, p, peak_vram_mb=peak_mb - 1, **options)


@CUDA
def test_long_bar_rolling_and_macd():
    t, n, window = 50_000, 64, 60
    rng = np.random.default_rng(141)
    x = (1000 + rng.normal(0, 3, (t, n))).astype(np.float32)
    y = rng.normal(0, 2, (t, n)).astype(np.float32)
    x[1183:1197, 4] = np.nan
    y[34111:34121, 11] = np.inf
    prices, returns = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()
    corr, maximum, argmax = sdv.compute((sdv.rolling_corr(prices, returns, window), sdv.rolling_max(prices, window),
                                        sdv.ts_argmax(prices, window)))
    days = np.unique(np.r_[np.arange(window - 1, t, 307), 1183, 1207, 34111, 34182, t - 1])
    offsets = days[:, None] + np.arange(1 - window, 1)
    left, right = x[offsets].astype(np.float64), y[offsets].astype(np.float64)
    valid_x = np.isfinite(left).all(axis=1)
    valid_pair = valid_x & np.isfinite(right).all(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a, b = left - left.mean(axis=1, keepdims=True), right - right.mean(axis=1, keepdims=True)
        expected = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    np.testing.assert_allclose(corr[days].cpu().numpy(), np.where(valid_pair, expected, np.nan), atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(maximum[days].cpu().numpy(), np.where(valid_x, left.max(axis=1), np.nan))
    np.testing.assert_array_equal(argmax[days].cpu().numpy(), np.where(valid_x, left.argmax(axis=1), np.nan))

    params = {"fast": list(range(4, 12)), "slow": [19] * 8, "signal": [5] * 8}
    hist = sdv.macd(prices, *(sdv.param(name) for name in params))[2]
    auto = sdv.grid_search(hist, params, returns, fuse_online_ic="auto")
    online = sdv.grid_search(hist, params, returns, fuse_online_ic=True)
    raw = sdv.compute_grid(hist, params)
    pair = raw.isfinite() & returns.isfinite()
    safe_x = torch.where(pair, raw, 0).double()
    safe_y = torch.where(pair, returns, 0).double()
    count = pair.sum(-1).clamp_min(1)
    safe_x = torch.where(pair, safe_x - safe_x.sum(-1, keepdim=True) / count[..., None], 0)
    safe_y = torch.where(pair, safe_y - safe_y.sum(-1, keepdim=True) / count[..., None], 0)
    expected = (safe_x * safe_y).sum(-1) / (safe_x.norm(dim=-1) * safe_y.norm(dim=-1))
    torch.testing.assert_close(auto.daily_ic, expected.float(), equal_nan=True, rtol=0, atol=1e-7)
    torch.testing.assert_close(online.daily_ic, auto.daily_ic, equal_nan=True, rtol=0, atol=1e-7)


def test_tiled_ic_summary_matches_single_tile(monkeypatch):
    x = torch.randn(27, 512, generator=torch.Generator().manual_seed(141))
    x[0, 4:17] = torch.nan
    x[-1].fill_(torch.nan)
    slices = {"all": (0, 512), "cut": (200, 402)}
    expected = grid_eval._summarize(x, slices)
    monkeypatch.setattr(grid_eval, "_SUMMARY_TILE_ELEMENTS", 1400)
    actual = grid_eval._summarize(x, slices)
    for name in slices:
        for field in ("ic_mean", "ic_std", "icir", "ic_win_rate", "valid_days"):
            torch.testing.assert_close(getattr(expected[name], field), getattr(actual[name], field), equal_nan=True,
                                       atol=0, rtol=0)


@CUDA
def test_fp32_cuda_graph_scalar_ptx_and_replay():
    sdv.clear_cache()
    x = torch.linspace(1.0, 2.0, 128 * 67, device="cuda").reshape(128, 67)
    config = sdv.CompileConfig(compute_dtype="float32", use_cuda_graph=True)

    def factor(period, scale):
        return sdv.ema(x, period) * scale

    try:
        first = sdv.compute(factor(3, 0.0), config=config)
        capture_id = id(_cuda_graph._GRAPHS[x.device][1])
        kernels = tuple(_KERNEL_CACHE.values())
        binaries = [binary for entry in kernels for binary in entry.binaries]
        assert binaries
        for binary in binaries:
            assert not re.search(r"\b[A-Za-z]\w*\.[^\s;]*f64\b", binary.asm["ptx"])

        negative_zero = sdv.compute(factor(5, -0.0), config=config)
        large_period = sdv.compute(factor(2**32 + 3, 1.00000008), config=config)
        rounded_scale = sdv.compute(factor(7, 1.00000008), config=config)
        assert id(_cuda_graph._GRAPHS[x.device][1]) == capture_id
        assert tuple(_KERNEL_CACHE.values()) == kernels
        assert sum(entry.compile_count for entry in kernels) == len(binaries)
        assert not torch.signbit(first[2:]).any().item()
        assert torch.signbit(negative_zero[4:]).all().item()
        assert large_period.isnan().all().item()
        expected = sdv.compute(factor(7, 1.00000008), config=config, use_cuda_graph=False)
        torch.testing.assert_close(rounded_scale, expected, rtol=0, atol=0, equal_nan=True)
    finally:
        _cuda_graph.clear()


@CUDA
def test_clear_cuda_graph_cache_releases_capture_without_discarding_kernels():
    sdv.clear_cache()
    x = torch.ones((1024, 129), device="cuda")
    config = sdv.CompileConfig(compute_dtype="float32", use_cuda_graph=True)
    expr = sdv.abs(x) * 2.5
    result = sdv.compute(expr, config=config)
    torch.cuda.synchronize(x.device)
    captured_bytes = torch.cuda.memory_allocated(x.device)
    kernels = tuple(_KERNEL_CACHE.values())
    assert x.device in _cuda_graph._GRAPHS

    sdv.clear_cuda_graph_cache()

    assert x.device not in _cuda_graph._GRAPHS
    assert torch.cuda.memory_allocated(x.device) < captured_bytes
    assert tuple(_KERNEL_CACHE.values()) == kernels
    torch.testing.assert_close(result, torch.full_like(x, 2.5), rtol=0, atol=0)


@CUDA
def test_v141_van_herk_reuses_bounded_scratch_without_recompiling(monkeypatch):
    operations = ("rolling_max", "rolling_min", "ts_argmax", "ts_argmin")
    kernel = rolling_triton._rolling_extrema_van_herk_kernel
    kernel.device_caches.clear()
    compilations = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **_: compilations.append(fn.name))

    for shape, d in (((20000, 512), 60), ((2, 301, 257), 250), ((21, 33), 21)):
        x = torch.zeros(shape, device="cuda")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        outputs = rolling_triton.execute(operations, (x,), shape, d, 0, block_n=64)
        torch.cuda.synchronize()
        scratch_delta = torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()
        assert scratch_delta <= 64 * 1024**2
        assert all(out.shape == shape for out in outputs)
        del outputs, x

    assert compilations.count(kernel.__name__) == 1
    binaries = [binary for cache, *_ in kernel.device_caches.values() for binary in cache.values()]
    assert len(binaries) == 1 and binaries[0].n_spills == 0


@CUDA
def test_v141_van_herk_merges_predecessor_ties_masks_and_epilogues(monkeypatch):
    # At this budget each launch can fit one preceding 16-bar suffix and one
    # 32-column block. The input also has distinct, strided batches and a tail.
    monkeypatch.setattr(rolling_triton, "_EXTREMA_SCRATCH_BUDGET", 16 * 32 * 33)
    d = 17
    rng = np.random.default_rng(141)
    source = rng.integers(-2, 3, size=(2, 6 * d + 3, 134)).astype(np.float64)
    x = source[..., ::2]
    for boundary in range(d, x.shape[-2], d):
        x[..., boundary - 2:boundary + 1, 0] = 9
        x[..., boundary - 2:boundary + 1, 1] = -9
        x[..., boundary - 2, 2] = np.nan
        x[..., boundary - 1, 3] = np.inf
        x[..., boundary, 4] = -np.inf
    device_x = torch.from_numpy(source).cuda()[..., ::2]
    operations = ("rolling_max", "rolling_min", "ts_argmax", "ts_argmin")
    assert 0 < rolling_triton.extrema_scratch_bytes(x.shape, d, operations, torch.float64) <= 16 * 32 * 33
    outputs = rolling_triton.execute(
        operations, (device_x,), x.shape, d, 0, block_n=64,
        epilogues=(Epilogue(2.0, 3.0, MULTIPLY | ADD), *(IDENTITY_EPILOGUE,) * 3),
    )
    windows = np.lib.stride_tricks.sliding_window_view(x, d, axis=-2)
    valid = np.isfinite(windows).all(axis=-1)
    references = (windows.max(axis=-1) * 2 + 3, windows.min(axis=-1),
                  windows.argmax(axis=-1), windows.argmin(axis=-1))
    for actual, reference in zip(outputs, references, strict=True):
        result = actual.cpu().numpy()
        assert np.isnan(result[..., :d - 1, :]).all()
        np.testing.assert_array_equal(result[..., d - 1:, :], np.where(valid, reference, np.nan))
