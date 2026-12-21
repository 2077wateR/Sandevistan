"""Timed algorithm, precision, IC routing, and CUDA Graph comparisons."""

import argparse
import json
import os
from pathlib import Path
from statistics import median, pstdev
import subprocess
import sys
from time import perf_counter

import torch
import triton

import sandevistan as sdv
from sandevistan import cross_triton, rolling_triton
from _v12_tri_cuda import _observe_binaries


MIB = 1024**2


def measure(work, warmup, repeats):
    for _ in range(warmup - 1):
        work()
        torch.cuda.synchronize()
    with _observe_binaries() as binaries:
        work()
    torch.cuda.synchronize()
    if any(binaries.values()):
        raise RuntimeError(f"Registers spilled: {binaries}")
    elapsed, peaks = [], []
    for _ in range(repeats):
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        result = work()
        torch.cuda.synchronize()
        elapsed.append((perf_counter() - started) * 1e3)
        peaks.append((torch.cuda.max_memory_allocated() - baseline) / MIB)
        del result
    return dict(ms=median(elapsed), sd=pstdev(elapsed), lo=min(elapsed), hi=max(elapsed),
                peak=max(peaks), binaries=len(binaries))


def print_row(label, row):
    print(f"  {label:28s} {row['ms']:9.3f} ms  SD {row['sd']:7.3f}  "
          f"range {row['lo']:.3f}–{row['hi']:.3f} ms  peak Δ {row['peak']:.2f} MiB  "
          f"{row['binaries']} Triton binaries, 0 spills", flush=True)


def bench_a(warmup, repeats):
    print("\nA. Rolling algorithms, T=2000, N=4096, FP64 accumulators", flush=True)
    print("  Scan rows use the retained v1.3 direct-scan kernels. Timings include all required launches.", flush=True)
    shape = (2000, 4096)
    rng = torch.Generator(device="cuda").manual_seed(140)
    x, y = (torch.randn(shape, device="cuda", generator=rng) for _ in range(2))
    for d in (60, 250):
        for operations, operands in ((("rolling_corr",), (x, y)),
                                      (("rolling_max", "ts_argmax"), (x,))):
            print(f"  d={d}  {' + '.join(operations)}", flush=True)

            def evaluate(incremental):
                return rolling_triton.execute(operations, operands, shape, d, 0, block_n=128, incremental=incremental)

            scan = measure(lambda: evaluate(False), warmup, repeats)
            bounded = measure(lambda: evaluate(True), warmup, repeats)
            for actual, ref in zip(evaluate(True), evaluate(False), strict=True):
                torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5, equal_nan=True)
            print_row("v1.3 direct scan", scan)
            print_row("v1.4 running window", bounded)
            print(f"  Scan / v1.4 {scan['ms'] / bounded['ms']:.2f}x", flush=True)


def bench_b(warmup, repeats):
    print("\nB. Neutralization, identical ridge=1e-4, FP32 TF32x3 Gram", flush=True)
    rng = torch.Generator(device="cuda").manual_seed(141)
    for b, t, n, k in ((1, 2000, 4096, 35), (8, 512, 2048, 30)):
        x = torch.randn((b, t, n), device="cuda", generator=rng)
        exposures = torch.randn((t, n, k), device="cuda", generator=rng)
        for combo in range(1, b):
            x[combo, :combo * 4] = torch.nan
        x[:, ::127, ::19] = torch.nan
        panel = x[0] if b == 1 else x

        def evaluate(dtype, shared=True):
            return cross_triton.neutralize(panel, exposures, 1e-4, True, compute_dtype=dtype, reuse_gram=shared)

        print(f"  B={b}, T={t}, N={n}, K={k}", flush=True)
        strict = measure(lambda: evaluate("float64"), warmup, repeats)
        mixed = measure(lambda: evaluate("float32"), warmup, repeats)
        print_row("FP64 row sharing", strict)
        print_row("FP32 row sharing", mixed)
        expected, actual = evaluate("float64"), evaluate("float32")
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=0, equal_nan=True)
        print(f"  FP64 / FP32 {strict['ms'] / mixed['ms']:.2f}x; max abs error "
              f"{(actual - expected).abs().nan_to_num().max().item():.3g}", flush=True)
        if b > 1:
            reference = measure(lambda: evaluate("float64", shared=False), warmup, repeats)
            torch.testing.assert_close(expected, evaluate("float64", shared=False), atol=1e-6, rtol=0, equal_nan=True)
            print_row("FP64 independent solves", reference)
            print(f"  Independent / row sharing {reference['ms'] / strict['ms']:.2f}x", flush=True)
        del x, exposures, expected, actual, panel


def ic_inputs():
    t, n, p = 2000, 4096, 256
    rng = torch.Generator(device="cuda").manual_seed(130)
    prices = 100 + 0.25 * torch.randn((t, n), device="cuda", generator=rng).cumsum(0)
    labels = torch.empty_like(prices)
    labels[:-1] = prices[1:] / prices[:-1] - 1
    labels[-1].fill_(torch.nan)
    params = {"fast": [5 + i % 16 for i in range(p)], "slow": [24 + (i // 16) % 8 for i in range(p)],
              "signal": [5 + i // 128 for i in range(p)]}
    expr = sdv.macd(prices, *(sdv.param(name) for name in params))[2]
    return expr, params, labels


def old_ic(warmup, repeats):
    expr, params, labels = ic_inputs()
    result = {}
    for dtype in ("float64", "float32"):
        config = sdv.CompileConfig(compute_dtype=dtype, fuse_online_ic=True)
        result[dtype] = measure(lambda: sdv.grid_search(expr, params, labels, config=config, param_chunk_size=16),
                                warmup, repeats)
    print(json.dumps(result))


def bench_c(warmup, repeats, v13_package):
    print("\nC. Online MACD Pearson IC, T=2000, N=4096, P=256, fixed chunk=16", flush=True)
    history = None
    if v13_package is not None:
        root = v13_package.resolve().parent
        env = os.environ | {"PYTHONPATH": str(root)}
        prior = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "--track", "old-ic",
                                         "--warmup", str(warmup), "--repeats", str(repeats)], env=env, text=True)
        history = json.loads(prior)
        print(f"  v1.3 online measured serially from {v13_package.resolve()}", flush=True)
    expr, params, labels = ic_inputs()
    for dtype in ("float64", "float32"):
        print(f"  {dtype}", flush=True)
        config = sdv.CompileConfig(compute_dtype=dtype)

        def evaluate(online):
            return sdv.grid_search(expr, params, labels, config=config, param_chunk_size=16, fuse_online_ic=online)

        materialized = measure(lambda: evaluate(False), warmup, repeats)
        online = measure(lambda: evaluate(True), warmup, repeats)
        print_row("v1.4 two-stage", materialized)
        print_row("v1.4 single-pass online", online)
        if history is not None:
            print_row("v1.3 online", history[dtype])
            print(f"  v1.3 / v1.4 online {history[dtype]['ms'] / online['ms']:.3f}x", flush=True)
        ref, actual = evaluate(False), evaluate(True)
        torch.testing.assert_close(actual.daily_ic, ref.daily_ic, atol=1e-7, rtol=0, equal_nan=True)
        print(f"  Two-stage / online {materialized['ms'] / online['ms']:.3f}x; "
              f"{materialized['peak'] / online['peak']:.2f}x lower peak Δ", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("a", "b", "c", "d", "all", "old-ic"), default="all")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--v13-package", type=Path, help="path to the installed v1.3 sandevistan package")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.track == "old-ic":
        old_ic(args.warmup, args.repeats)
        return
    hardware = torch.cuda.get_device_properties(torch.cuda.current_device())
    print("Sandevistan v1.4 algorithms and microarchitecture", flush=True)
    print(f"{hardware.name}, {hardware.multi_processor_count} SMs, {hardware.total_memory / MIB:.0f} MiB; "
          f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, Triton {triton.__version__}", flush=True)
    print(f"{args.warmup} warmups, {args.repeats} synchronized wall measurements, median. Peaks use the PyTorch allocator.",
          flush=True)
    for letter, benchmark in (("a", bench_a), ("b", bench_b)):
        if args.track in (letter, "all"):
            benchmark(args.warmup, args.repeats)
    if args.track in ("c", "all"):
        bench_c(args.warmup, args.repeats, args.v13_package)
    if args.track in ("d", "all"):
        from _v14_alpha_bench import bench_alpha

        bench_alpha(warmup=args.warmup, repeats=args.repeats)


if __name__ == "__main__":
    main()
