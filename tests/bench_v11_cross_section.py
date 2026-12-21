"""Benchmark cross-sectional preprocessing and lagged factor combination."""

import argparse
import inspect
import os
import time

import numpy as np
import torch
import triton

import sandevistan as sdv
from sandevistan import cross_triton
from test_v11_cross_section import np_combine, np_preprocess


SHAPE = (2000, 4096)
WARMUP, REPEATS = 3, 10
INDUSTRIES, STYLES = 30, 5


def _measure(fn, *, cuda=False):
    for _ in range(WARMUP):
        fn()
    if cuda:
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(REPEATS):
        fn()
    if cuda:
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000 / REPEATS
    peak = (torch.cuda.max_memory_allocated() - before) / 1024**2 if cuda else None
    return elapsed, peak


def _np_group(x, groups):
    out = np.full(x.shape, np.nan, dtype=np.float32)
    for i, (row, ids) in enumerate(zip(x, groups)):
        valid = np.isfinite(row) & (ids >= 0)
        g, y = ids[valid], row[valid].astype(np.float64)
        sums = np.bincount(g, weights=y, minlength=INDUSTRIES)
        counts = np.bincount(g, minlength=INDUSTRIES)
        out[i, valid] = y - sums[g] / counts[g]
    return out


def _np_ols(x, exposures, ridge=1e-6):
    t, n = x.shape
    k = exposures.shape[-1] + 1
    out = np.empty_like(x)
    for start in range(0, t, 16):
        stop = min(start + 16, t)
        values = x[start:stop]
        data = exposures[start:stop]
        valid = np.isfinite(values) & np.isfinite(data).all(axis=-1)
        design = np.empty((stop - start, n, k), dtype=np.float64)
        design[..., :-1] = data
        design[..., -1] = 1.0
        design[~valid] = 0.0
        y = np.where(valid, values, 0).astype(np.float64)[..., None]
        transposed = design.swapaxes(-1, -2)
        gram = transposed @ design
        i = np.arange(k)
        gram[:, i, i] += ridge
        beta = np.linalg.solve(gram, transposed @ y)
        residual = (y - design @ beta).squeeze(-1)
        out[start:stop] = np.where(valid & (valid.sum(-1, keepdims=True) > k), residual, np.nan)
    return out


def _error(gpu, cpu):
    actual = gpu.cpu().numpy()
    expected = cpu.astype(np.float32, copy=False)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5, equal_nan=True)
    finite = np.isfinite(expected)
    return np.max(np.abs(actual[finite] - expected[finite])) if finite.any() else 0.0


def _benchmark_preprocess(generator):
    x = torch.randn(SHAPE, generator=generator, device="cuda")
    groups = torch.randint(0, INDUSTRIES, SHAPE, generator=generator, device=x.device)
    exposures = torch.zeros((*SHAPE, INDUSTRIES + STYLES), device=x.device)
    exposures[..., :INDUSTRIES].scatter_(-1, groups[..., None], 1)
    exposures[..., INDUSTRIES:].normal_(generator=generator)
    x[20:45, ::19] = torch.nan
    x[103, ::41] = torch.inf
    x[402, ::13] = -torch.inf
    groups[12:17, ::83] = -1
    exposures[600, ::23, -1] = torch.nan
    cpu_x, cpu_groups, cpu_exposures = (value.cpu().numpy() for value in (x, groups, exposures))
    scenarios = (
        ("cs_winsorize(mad)", sdv.cs_winsorize(x), lambda: np_preprocess(cpu_x, "mad")),
        ("cs_demean(30 groups)", sdv.cs_demean(x, groups), lambda: _np_group(cpu_x, cpu_groups)),
        ("cs_scale", sdv.cs_scale(x), lambda: np_preprocess(cpu_x, "scale")),
        ("cs_neutralize(K=35)", sdv.cs_neutralize(x, exposures), lambda: _np_ols(cpu_x, cpu_exposures)),
    )
    print("\nA. Preprocessing, CUDA versus CPU NumPy")
    for name, expr, cpu in scenarios:
        for kernel in cross_triton.KERNELS:
            kernel.device_caches.clear()
        error = _error(expr.compute(), cpu())
        gpu_ms, peak = _measure(expr.compute, cuda=True)
        cpu_ms, _ = _measure(cpu)
        binaries = [binary for kernel in cross_triton.KERNELS
                    for cache, *_ in kernel.device_caches.values() for binary in cache.values()]
        spills = sum(binary.n_spills for binary in binaries)
        assert spills == 0
        regs = f"spills {spills}" if binaries else "PyTorch CUDA solver"
        print(f"  {name:<24} GPU {gpu_ms:8.2f} ms / {peak:6.1f} MiB / {regs}"
              f" | CPU {cpu_ms:8.2f} ms | speedup {cpu_ms / gpu_ms:6.2f}× | max abs error {error:.3g}")


def _benchmark_combination(generator):
    factors = torch.randn((10, *SHAPE), generator=generator, device="cuda")
    returns = torch.randn(SHAPE, generator=generator, device="cuda")
    returns.add_(0.08 * factors[0])
    returns[150:175, ::23] = torch.nan
    factors[3, 20:70, ::29] = torch.nan
    factors[5, 500, ::33] = -torch.inf
    panels = list(factors.unbind())
    prefix = factors[:, :96, :129].contiguous()
    ret_prefix = returns[:96, :129].contiguous()
    x_np, y_np = prefix.cpu().numpy(), ret_prefix.cpu().numpy()
    print("\nB. End-to-end Spearman-IC weighting, M=10, win=60, lag=1")
    print("  Measured on the full panel. Numerical cross-check uses the first 96 rows and 129 columns.")
    for method in ("icir", "max_icir"):
        options = dict(method=method, win=60, lag=1, min_periods=60)
        error = _error(sdv.combine_factors(list(prefix.unbind()), ret_prefix, **options),
                       np_combine(x_np, y_np, **options))

        def compute():
            return sdv.combine_factors(panels, returns, **options)

        ms, peak = _measure(compute, cuda=True)
        print(f"  {method:<12} {ms:8.2f} ms / {peak:7.1f} MiB | max abs error {error:.3g}")


def _print_plan():
    x = torch.empty(SHAPE, device="meta")
    exposures = torch.empty((*SHAPE, INDUSTRIES + STYLES), device="meta")
    factor = sdv.cs_scale(sdv.cs_zscore(sdv.cs_winsorize(x).cs_neutralize(exposures)))
    print("MAD winsorization → neutralization → z-score → scale\n")
    print(sdv.inspect_plan(factor))
    print("\nCross-sectional Triton kernels and batched GPU solver\n")
    print(inspect.getsource(cross_triton), end="")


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
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, NumPy {np.__version__}, [T,N]={SHAPE}")
    print(f"Synchronized wall time: warmup={WARMUP}, repeats={REPEATS}. Peak CUDA allocation above live inputs.")
    print(f"CPU reference excludes host/device copies. OPENBLAS_NUM_THREADS={os.getenv('OPENBLAS_NUM_THREADS', 'default')}")
    generator = torch.Generator(device="cuda").manual_seed(891)
    _benchmark_preprocess(generator)
    _benchmark_combination(generator)


if __name__ == "__main__":
    main()
