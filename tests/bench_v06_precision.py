"""Measure MACD numerical accuracy, parameter-search cost, and RankIC reuse."""

import argparse

import numpy as np
import torch
import triton

import sandevistan as sdv
from sandevistan.codegen import _KERNEL_CACHE
from sandevistan.eval import _daily_spearman, _prepare_return_order

from bench_macd import average_cuda_ms
from bench_v03_batch import SHAPE, make_panel
from bench_v05_grid import parameters


DTYPES = ("float64", "float32")
WARMUP, REPEATS = 3, 10


def _histogram(x):
    return sdv.macd(x, sdv.param("fast"), sdv.param("slow"), sdv.param("signal"))[2]


def _measure(fn):
    elapsed = average_cuda_ms(fn, warmup=WARMUP, repeats=REPEATS)
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    del output
    return elapsed, peak / (1024 ** 2)


def _accuracy(close, params):
    p = len(params["fast"])
    sample = close.T.contiguous().cpu().numpy().astype(np.float64)
    try:
        import talib
    except ImportError:
        from test_v06_talib_alignment import macd64

        # Keep the independent NumPy fallback practical on unprepared hosts.
        # Every combination and day is checked for these evenly spaced stocks.
        indices = torch.arange(0, close.shape[1], 32, device=close.device)
        x = close.index_select(1, indices)
        sample = sample[::32].copy()
        reference = "NumPy float64"
    else:
        x = close
        reference = f"TA-Lib {talib.__version__} float64"
    expr = _histogram(x)
    errors = dict.fromkeys(DTYPES, 0.0)
    for start in range(0, p, 4):
        stop = min(start + 4, p)
        subset = {name: vec[start:stop] for name, vec in params.items()}
        expected = np.empty((stop - start, x.shape[0], x.shape[1]), dtype=np.float64)
        for i, periods in enumerate(zip(*subset.values())):
            if reference.startswith("TA-Lib"):
                for col, series in enumerate(sample):
                    expected[i, :, col] = talib.MACD(series, *periods)[2]
            else:
                expected[i] = macd64(sample.T, *periods)[2]
        finite = np.isfinite(expected)
        for dtype in DTYPES:
            result = sdv.compute_grid(expr, subset, config=sdv.CompileConfig(compute_dtype=dtype)).cpu().numpy()
            assert np.array_equal(np.isfinite(result), finite), f"{dtype}: invalid lookback mask"
            error = np.abs(result[finite] - expected[finite]).max()
            errors[dtype] = max(errors[dtype], float(error))
    print(f"Histogram max absolute error vs {reference}, {p} combinations x {x.shape[0]} bars x {x.shape[1]} columns:")
    for dtype, error in errors.items():
        print(f"  {dtype}: {error:.9g}")


def _rank_benchmark(close):
    t, n = close.shape
    gen = torch.Generator(device="cuda").manual_seed(651)
    panels = torch.randn((16, t, n), device=close.device, generator=gen)
    returns = torch.randn((t, n), device=close.device, generator=gen)
    panels[0::4, ::11, ::15] = torch.nan
    returns[::13, ::19] = torch.nan
    old = torch.empty((16, t), device=close.device)
    updated = torch.empty_like(old)

    def prior():
        _daily_spearman(panels, returns, old)

    def reused():
        _daily_spearman(panels, returns, updated, return_order=_prepare_return_order(returns))

    prior()
    reused()
    torch.testing.assert_close(old, updated, rtol=0, atol=0, equal_nan=True)
    old_ms = average_cuda_ms(prior, warmup=WARMUP, repeats=REPEATS)
    new_ms = average_cuda_ms(reused, warmup=WARMUP, repeats=REPEATS)
    print(f"RankIC (16 panels, same pairwise masks): {old_ms:.3f} ms -> {new_ms:.3f} ms, {old_ms/new_ms:.2f}x", flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.plan:
        x = torch.empty(SHAPE, device="meta")
        exprs = sdv.macd(x, sdv.param("fast"), sdv.param("slow"), sdv.param("signal"))
        for dtype in DTYPES:
            print(f"MACD {dtype}\n")
            print(sdv.inspect_plan(exprs, config=sdv.CompileConfig(compute_dtype=dtype)), end="\n\n")
        return
    if not torch.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA")
    close = make_panel()["close"]
    returns = torch.full_like(close, torch.nan)
    returns[:-5] = close[5:] / close[:-5] - 1
    expr = _histogram(close)
    params = parameters(256)
    print(f"Device: {torch.cuda.get_device_name()}", flush=True)
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, [T, N]={SHAPE}", flush=True)
    print(f"MACD histogram IC, P=256, chunk=16, warmup={WARMUP}, repeats={REPEATS}", flush=True)
    for dtype in DTYPES:
        config = sdv.CompileConfig(compute_dtype=dtype)
        sdv.clear_cache()

        def search():
            return sdv.grid_search(expr, params, returns, param_chunk_size=16, config=config)

        elapsed, peak = _measure(search)
        kernels = [kernel for entry in _KERNEL_CACHE.values() for kernel in entry.binaries]
        print(f"  {dtype}: {elapsed:.3f} ms, peak increase {peak:.1f} MiB, register spills {sum(k.n_spills for k in kernels)}", flush=True)
    _rank_benchmark(close)
    _accuracy(close, params)


if __name__ == "__main__":
    main()
