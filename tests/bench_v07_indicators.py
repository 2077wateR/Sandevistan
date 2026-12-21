"""Benchmark paired Bollinger moments and a parameterized RSI + ATR factor."""

import argparse

import numpy as np
import torch
import triton

import sandevistan as sdv
from sandevistan.codegen import _KERNEL_CACHE

from bench_macd import average_cuda_ms
from bench_v03_batch import SHAPE, make_panel


WARMUP, REPEATS = 3, 10
DTYPES = ("float64", "float32")


def _factor(high, low, close):
    return sdv.rsi(close, sdv.param("rsi_period")) + sdv.atr(high, low, close, sdv.param("atr_period"))


def _measure(fn):
    elapsed = average_cuda_ms(fn, warmup=WARMUP, repeats=REPEATS)
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    del result
    return elapsed, peak / 1024**2


def _benchmark_bands(close, window):
    fused = sdv.bbands(close, window)
    mean = sdv.rolling_mean(close, window)
    std = sdv.rolling_std(close, window, 0)
    separated = (mean + 2 * std, mean, mean - 2 * std)
    for actual, expected in zip(sdv.compute(fused), sdv.compute(separated)):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5, equal_nan=True)
    fused_ms, fused_mem = _measure(lambda: sdv.compute(fused))
    old_ms, old_mem = _measure(lambda: sdv.compute(separated))
    t, n = close.shape
    reads = (t + max(0, t - window)) * n * 4 / 1024**2
    writes = 2 * t * n * 4 / 1024**2
    print(f"A. Bollinger bands, window={window}")
    print(f"  One rolling launch:       {fused_ms:.3f} ms, peak increase {fused_mem:.1f} MiB")
    print(f"  Separate mean and std:   {old_ms:.3f} ms, peak increase {old_mem:.1f} MiB")
    print(f"  Speedup: {old_ms / fused_ms:.2f}x")
    print(f"  Rolling-pass logical reads {2*reads:.1f} -> {reads:.1f} MiB; writes {writes:.1f} MiB in either path")
    print("  Logical traffic excludes cache effects and compensated replay")


def _compare_accuracy(panel, params):
    combos = list(zip(*params.values()))
    fields = ("high", "low", "close")
    host = [panel[name].T.contiguous().cpu().numpy().astype(np.float64) for name in fields]
    try:
        import talib
    except ImportError:
        from test_v07_indicators import reference_atr, reference_rsi

        columns = torch.arange(0, SHAPE[1], 32, device=panel["close"].device)
        gpu = [panel[name].index_select(1, columns) for name in fields]
        host = [value[::32] for value in host]
        reference = "NumPy FP64"
    else:
        gpu = [panel[name] for name in fields]
        reference = f"TA-Lib {talib.__version__} FP64"

    expr = _factor(*gpu)
    t, n = gpu[0].shape
    errors = dict.fromkeys(DTYPES, 0.0)
    configs = {dtype: sdv.CompileConfig(compute_dtype=dtype) for dtype in DTYPES}
    for start in range(0, len(combos), 4):
        stop = min(start + 4, len(combos))
        expected = np.empty((stop - start, t, n), dtype=np.float64)
        for i, (r, a) in enumerate(combos[start:stop]):
            if reference.startswith("TA-Lib"):
                for col, (high, low, close) in enumerate(zip(*host)):
                    expected[i, :, col] = talib.RSI(close, r) + talib.ATR(high, low, close, a)
            else:
                high, low, close = (value.T for value in host)
                expected[i] = reference_rsi(close, r) + reference_atr(high, low, close, a)
        finite = np.isfinite(expected)
        vectors = {name: values[start:stop] for name, values in params.items()}
        for dtype, config in configs.items():
            actual = sdv.compute_grid(expr, vectors, config=config).cpu().numpy()
            np.testing.assert_array_equal(np.isfinite(actual), finite)
            error = float(np.abs(actual[finite] - expected[finite]).max())
            errors[dtype] = max(errors[dtype], error)
    print(f"  Max absolute factor error vs {reference}, {len(combos)} combinations x {t} bars x {n} columns")
    for dtype, error in errors.items():
        print(f"    {dtype}: {error:.9g}")


def _benchmark_search(panel):
    close = panel["close"]
    returns = torch.full_like(close, torch.nan)
    returns[:-5] = close[5:] / close[:-5] - 1
    params = {
        "rsi_period": [2 + i % 31 for i in range(128)],
        "atr_period": [3 + i // 4 for i in range(128)],
    }
    expr = _factor(panel["high"], panel["low"], close)
    print("B. RSI + ATR grid search, P=128, chunk=16, IC")
    for dtype in DTYPES:
        config = sdv.CompileConfig(compute_dtype=dtype)
        sdv.clear_cache()

        def search():
            return sdv.grid_search(expr, params, returns, param_chunk_size=16, config=config)

        elapsed, peak = _measure(search)
        spills = sum(kernel.n_spills for entry in _KERNEL_CACHE.values() for kernel in entry.binaries)
        print(f"  {dtype}: {elapsed:.3f} ms, peak increase {peak:.1f} MiB, register spills {spills}")
    _compare_accuracy(panel, params)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.plan:
        h, l, c = (torch.empty(SHAPE, device="meta") for _ in range(3))
        print("RSI + ATR grid search")
        print(sdv.inspect_plan(_factor(h, l, c)))
        print("\nBollinger bands")
        print(sdv.inspect_plan(sdv.bbands(c)))
        return
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA")
    panel = make_panel()
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, [T, N]={SHAPE}")
    print(f"CUDA-event timing: warmup={WARMUP}, repeats={REPEATS}")
    _benchmark_bands(panel["close"], 60)
    _benchmark_search(panel)


if __name__ == "__main__":
    main()
