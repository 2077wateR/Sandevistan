"""Measure close-aligned MTF fusion and chunked IC search on a market panel."""

import argparse
import time

import numpy as np
import torch
import triton

import sandevistan as sdv
from sandevistan.codegen import _KERNEL_CACHE
from sandevistan.ir import _wrap
from sandevistan.timeframe import _resample_kernel

from test_v06_talib_alignment import macd64
from test_v07_indicators import reference_atr, reference_rsi


SHAPE = (4800, 2048)
WARMUP, REPEATS = 3, 10
DTYPES = ("float64", "float32")


def _timestamps():
    # Two two-hour sessions per day, with a midday break and overnight gap.
    minutes = np.r_[np.arange(9 * 60, 11 * 60), np.arange(13 * 60, 15 * 60)]
    return ((np.arange(20)[:, None] * 1440 + minutes).reshape(-1) * 60)


def _make_axes(timestamps, *, device=None):
    return tuple(sdv.build_timeframe_index(timestamps, freq, device=device)
                 for freq in ("5m", "15m", "60m"))


def _make_panel():
    rng = torch.Generator(device="cuda").manual_seed(80)
    noise = torch.randn(SHAPE, generator=rng, device="cuda")
    close = 100 + noise.cumsum(dim=0) * 0.16
    high = close + 0.15 + torch.rand(SHAPE, generator=rng, device="cuda") * 0.7
    low = close - 0.15 - torch.rand(SHAPE, generator=rng, device="cuda") * 0.7
    forward = torch.full_like(close, torch.nan)
    forward[:-5] = close[5:] / close[:-5] - 1.0
    return high, low, close, forward


def _factor(panel, axes, periods):
    h, l, c = panel
    tf5, tf15, tf60 = axes
    fast, slow, signal, rsi, atr = periods
    histogram = sdv.macd(c, fast, slow, signal, timeframe=tf5)[2]
    return histogram + 0.02 * sdv.rsi(c, rsi, timeframe=tf15) + sdv.atr(h, l, c, atr, timeframe=tf60)


def _pipeline(panel, axes, periods, config):
    h, l, c = panel
    tf5, tf15, tf60 = axes
    fast, slow, signal, rsi, atr = periods
    c5, c15 = (sdv.resample_series(c, tf) for tf in (tf5, tf15))
    bars = sdv.resample_ohlcv(tf60, high=h, low=l, close=c)
    histogram = sdv.macd(c5, fast, slow, signal)[2].compute(config=config)
    strength = sdv.rsi(c15, rsi).compute(config=config)
    avg_range = sdv.atr(bars["high"], bars["low"], bars["close"], atr).compute(config=config)
    macd, rsi, atr = (_wrap(sdv.align_to_base(x, tf)) for x, tf in zip((histogram, strength, avg_range), axes))
    # Fuse the final pointwise combination in the baseline as well.
    return sdv.compute(macd + 0.02 * rsi + atr, config=config)


def _measure(fn):
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(REPEATS):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / REPEATS, (torch.cuda.max_memory_allocated() - before) / 1024**2


def _generated_spills():
    return sum(binary.n_spills for entry in _KERNEL_CACHE.values() for binary in entry.binaries)


def _resample_spills():
    return sum(binary.n_spills for cache, *_ in _resample_kernel.device_caches.values() for binary in cache.values())


def _benchmark_paths(panel, axes):
    periods = (12, 26, 9, 14, 14)
    config = sdv.CompileConfig(max_stateful_ops=9)
    expr = _factor(panel, axes, periods)
    truth = _pipeline(panel, axes, periods, config)
    torch.testing.assert_close(sdv.compute(expr, config=config), truth, equal_nan=True, atol=1e-6, rtol=1e-6)
    del truth
    print("A. Closed 5m MACD histogram + 15m RSI × 0.02 + 60m ATR (FP64, state budget 9)")
    print("  Spills cover generated Triton kernels and the resampling kernel")
    results = {}
    for label, fn in (
        ("fused", lambda: sdv.compute(expr, config=config)),
        ("resample/compute/align", lambda: _pipeline(panel, axes, periods, config)),
    ):
        sdv.clear_cache()
        _resample_kernel.device_caches.clear()
        elapsed, peak = _measure(fn)
        spills = _generated_spills() + _resample_spills()
        print(f"  {label:<23} {elapsed:8.3f} ms, peak increase {peak:6.1f} MiB, spills {spills}")
        if spills:
            raise RuntimeError(f"{label} spilled registers")
        results[label] = elapsed, peak
    print(f"  Pipeline / fused ratios: {results['resample/compute/align'][0] / results['fused'][0]:.2f}× time, "
          f"{results['resample/compute/align'][1] / results['fused'][1]:.2f}× peak memory")


def _reference_ic(panel, timestamps, forward, params):
    h, l, c = [x.cpu().numpy().astype(np.float64) for x in panel]
    c5 = c[4::5]
    c15 = c[14::15]
    h60 = h.reshape(-1, 60, c.shape[1]).max(axis=1)
    l60 = l.reshape(-1, 60, c.shape[1]).min(axis=1)
    c60 = c[59::60]
    indices = []
    for width in (5, 15, 60):
        buckets = timestamps // (60 * width)
        boundaries = np.r_[np.flatnonzero(buckets[1:] != buckets[:-1]), len(timestamps) - 1]
        aligned = np.searchsorted(boundaries, np.arange(len(timestamps)), side="right") - 1
        indices.append(torch.from_numpy(aligned.clip(min=0)).cuda())
    y = forward[:-5].double()
    y = y - y.mean(dim=1, keepdim=True)
    y_norm = torch.linalg.vector_norm(y, dim=1)
    reference = torch.full((len(params[0]), len(timestamps)), torch.nan, device=y.device)
    for p, (fast, slow, signal, rsi, atr) in enumerate(zip(*params)):
        htf = (macd64(c5, fast, slow, signal)[2], 0.02 * reference_rsi(c15, rsi),
               reference_atr(h60, l60, c60, atr))
        first = max(5 * (slow + signal - 1), 15 * (rsi + 1), 60 * (atr + 1)) - 1
        last = y.shape[0]
        x = sum(torch.from_numpy(part).cuda().index_select(0, idx[first:last])
                for part, idx in zip(htf, indices))
        x -= x.mean(dim=1, keepdim=True)
        reference[p, first:last] = ((x * y[first:]).sum(dim=1)
                                    / (torch.linalg.vector_norm(x, dim=1) * y_norm[first:]))
    return reference


def _benchmark_grid(panel, axes, timestamps, forward):
    names = ("fast", "slow", "signal", "rsi", "atr")
    params = dict(zip(names, ([6 + i % 8 for i in range(64)], [22 + i // 8 for i in range(64)],
                              [5 + i % 5 for i in range(64)], [8 + i % 12 for i in range(64)],
                              [7 + i // 4 for i in range(64)])))
    expr = _factor(panel, axes, tuple(sdv.param(name) for name in names))
    print("\nB. Same MTF factor, P=64, chunk=16, IC")
    print("  Reference: NumPy FP64 compressed indicators, independent PyTorch FP64 Pearson over all valid rows")
    reference = _reference_ic(panel, timestamps, forward, tuple(params.values()))
    valid = reference.isfinite()
    for dtype in DTYPES:
        config = sdv.CompileConfig(compute_dtype=dtype, max_stateful_ops=9)
        sdv.clear_cache()

        def search():
            return sdv.grid_search(expr, params, forward, param_chunk_size=16, config=config)

        elapsed, peak = _measure(search)
        result = search()
        spills = _generated_spills()
        torch.testing.assert_close(result.daily_ic.isfinite(), valid)
        error = (result.daily_ic[valid] - reference[valid]).abs().max().item()
        print(f"  {dtype:<8} {elapsed:8.3f} ms, peak increase {peak:6.1f} MiB, spills {spills}, "
              f"max |IC − reference| {error:.9g}, effective_start_idx {result.effective_start_idx}")
        if spills:
            raise RuntimeError(f"{dtype} grid spilled registers")


def _print_plan():
    c = torch.empty(SHAPE, device="meta")
    tf5, tf15, _ = _make_axes(_timestamps(), device="cpu")
    expr = sdv.ema(c, 12) + sdv.macd(c, 12, 26, 9, timeframe=tf5, mtf_mode="live")[2]
    expr += 0.02 * sdv.rsi(c, 14, timeframe=tf15)
    config = sdv.CompileConfig(max_stateful_ops=7)
    print("EMA(12) on 1m + MACD(12,26,9) histogram on 5m live + 0.02 × RSI(14) on 15m closed")
    print(sdv.inspect_plan(expr, config=config))
    print("\ninspect_code output:\n")
    print(sdv.inspect_code(expr, config=config), end="")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.plan:
        _print_plan()
        return
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA")
    timestamps = _timestamps()
    h, l, c, forward = _make_panel()
    axes = _make_axes(timestamps)
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, [T, N]={SHAPE}, 20 days, "
          f"higher-timeframe lengths={tuple(tf.num_bars for tf in axes)}")
    print(f"End-to-end synchronized wall time: warmup={WARMUP}, repeats={REPEATS}")
    _benchmark_paths((h, l, c), axes)
    _benchmark_grid((h, l, c), axes, timestamps, forward)


if __name__ == "__main__":
    main()
