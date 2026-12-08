"""Measure v1.0 fixed-window kernels against eager CUDA PyTorch."""

import argparse
import time

import numpy as np
import torch
import triton

import sandevistan as sdv
from sandevistan.rolling_triton import KERNELS


SHAPE = (2000, 4096)
WARMUP, REPEATS = 3, 10
REFERENCE_ROWS = 64


def _eager(mode, x, y, d):
    """FP64 reference over bounded chunks of unrolled CUDA windows."""
    out = tuple(torch.full_like(x, torch.nan) for _ in range(2 if mode == "extrema" else 1))
    weights = torch.arange(1, d + 1, device=x.device, dtype=torch.float64) if mode == "decay" else None
    for start in range(0, x.shape[0] - d + 1, REFERENCE_ROWS):
        stop = min(start + REFERENCE_ROWS, x.shape[0] - d + 1)
        a = x[start:stop + d - 1].unfold(0, d, 1)
        valid = a.isfinite().all(dim=-1)
        if mode == "sum":
            values = (a.sum(dim=-1, dtype=torch.float64),)
        elif mode == "decay":
            values = ((a * weights).sum(dim=-1) / (d * (d + 1) / 2),)
        elif mode == "extrema":
            maximum, index = a.max(dim=-1)
            values = (maximum, index)
        elif mode == "rank":
            latest = a[..., -1:]
            less = (a < latest).sum(dim=-1, dtype=torch.int32)
            equal = (a == latest).sum(dim=-1, dtype=torch.int32)
            values = ((less.double() + 0.5 * (equal + 1)) / d,)
        else:
            b = y[start:stop + d - 1].unfold(0, d, 1)
            valid &= b.isfinite().all(dim=-1)
            a, b = a.double(), b.double()
            a -= a.mean(dim=-1, keepdim=True)
            b -= b.mean(dim=-1, keepdim=True)
            xx = a.square().sum(dim=-1)
            yy = b.square().sum(dim=-1)
            xy = (a * b).sum(dim=-1)
            valid &= (xx > d * 1e-15) & (yy > d * 1e-15)
            values = ((xy / (xx * yy).sqrt()).clamp(-1.0, 1.0),)
        for dest, value in zip(out, values):
            dest[start + d - 1:stop + d - 1] = value.float().masked_fill(~valid, torch.nan)
    return out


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
    elapsed_ms = (time.perf_counter() - start) * 1000 / REPEATS
    return elapsed_ms, (torch.cuda.max_memory_allocated() - before) / 1024**2


def _spills():
    return [binary.n_spills for kernel in KERNELS
            for cache, *_ in kernel.device_caches.values() for binary in cache.values()]


def _clear_rolling_binaries():
    for kernel in KERNELS:
        kernel.device_caches.clear()


def _compare(ours, expected):
    error = 0.0
    for a, b in zip(ours, expected):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5, equal_nan=True)
        valid = b.isfinite()
        if valid.any():
            error = max(error, (a[valid] - b[valid]).abs().max().item())
    return error


def _benchmark(x, y, d):
    cases = (
        ("rolling_sum", "sum", (sdv.rolling_sum(x, d),)),
        ("decay_linear", "decay", (sdv.decay_linear(x, d),)),
        ("rolling_max + ts_argmax", "extrema", (sdv.rolling_max(x, d), sdv.ts_argmax(x, d))),
        ("ts_rank", "rank", (sdv.ts_rank(x, d),)),
        ("rolling_corr", "corr", (sdv.rolling_corr(x, y, d),)),
    )
    print(f"\nWindow d={d}")
    for name, mode, exprs in cases:
        def fused():
            return sdv.compute(exprs)

        def eager():
            return _eager(mode, x, y, d)

        err = _compare(fused(), eager())
        _clear_rolling_binaries()
        ms, mem = _measure(fused)
        spills = _spills()
        assert spills and not any(spills)
        ref_ms, ref_mem = _measure(eager)
        print(f"  {name:<25} Triton {ms:8.3f} ms / {mem:6.1f} MiB / spills {sum(spills)}"
              f" | Eager {ref_ms:8.3f} ms / {ref_mem:6.1f} MiB"
              f" | speedup {ref_ms / ms:6.2f}× | max abs error {err:.3g}")
        if mode == "extrema":
            def split():
                return tuple(sdv.compute(expr) for expr in exprs)

            split_err = _compare(split(), fused())
            _clear_rolling_binaries()
            split_ms, split_mem = _measure(split)
            spills = _spills()
            assert len(spills) == 2 and not any(spills)
            print(f"  {'extrema separate scans':<25} Triton {split_ms:8.3f} ms / {split_mem:6.1f} MiB /"
                  f" spills {sum(spills)} | merge speedup {split_ms / ms:.2f}×"
                  f" | max abs error {split_err:.3g}")


def _print_plan():
    close, high, volume = (torch.empty(SHAPE, device="meta") for _ in range(3))
    corr = sdv.rolling_corr(close, volume, 20)
    rank = sdv.ts_rank(close, 10)
    peak, peak_age = sdv.rolling_max(high, 20), sdv.ts_argmax(high, 20)
    factor = sdv.decay_linear(corr * rank, 10) * (peak_age + 1.0) / peak
    print("Alpha101-style factor: decay_linear(corr(close, volume, 20) × rank(close, 10), 10)")
    print("  × (ts_argmax(high, 20) + 1) / rolling_max(high, 20)\n")
    print(sdv.inspect_plan(factor))
    tf = sdv.build_timeframe_index(np.arange(SHAPE[0]) * 60, "5m", device="cpu")
    print("\n5m live MACD: fast and slow lines share the close bucket")
    print(sdv.inspect_code(sdv.macd(close, timeframe=tf, mtf_mode="live")), end="")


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
    g = torch.Generator(device="cuda").manual_seed(1118)
    x = torch.randn(SHAPE, device="cuda", generator=g).mul_(3).add_(100)
    y = torch.randn(SHAPE, device="cuda", generator=g).add_(x * 0.25)
    x[40:60, ::127] = torch.nan
    x[150, ::71] = torch.inf
    y[85, ::51] = -torch.inf
    print(f"Device: {torch.cuda.get_device_name()}")
    print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, [T,N]={SHAPE}")
    print(f"Synchronized end-to-end wall time: warmup={WARMUP}, repeats={REPEATS}")
    print(f"Peak CUDA allocated increment includes outputs and temporaries. Eager chunk={REFERENCE_ROWS} rows.")
    print("Eager uses CUDA unfolds and FP64 reductions; spill counts are for the measured Triton binaries.")
    for d in (20, 60):
        _benchmark(x, y, d)


if __name__ == "__main__":
    main()
