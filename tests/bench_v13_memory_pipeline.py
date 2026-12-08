"""Measure v1.3 fused IC, Alpha101 execution stages and host export on CUDA."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton

import sandevistan as sdv
from sandevistan import codegen, eval as grid_eval, runtime


MIB = 1024**2


def _params(p):
    return {"fast": [5 + i % 16 for i in range(p)], "slow": [24 + (i // 16) % 8 for i in range(p)],
            "signal": [5 + i // 128 for i in range(p)]}


def _measure_grid(expr, returns, params, config, chunk):
    device = returns.device
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    out = sdv.grid_search(expr, params, returns, config=config, param_chunk_size=chunk)
    torch.cuda.synchronize(device)
    return out, perf_counter() - start, (torch.cuda.max_memory_allocated(device) - baseline) / MIB


def _binaries(expr, config, device):
    (stage,) = runtime._partition(expr, config).stages
    entry = codegen._get_kernel(stage.lowered, online_ic=config.fuse_online_ic)
    reducer = grid_eval._online_ic_finish_kernel if config.fuse_online_ic else grid_eval._pearson_kernel
    bins = {*entry.binaries, *reducer.device_caches[device.index][0].values()}
    return len(bins), sum(binary.n_spills for binary in bins)


def bench_ic(warmup, repeats):
    device = torch.device("cuda", torch.cuda.current_device())
    print("\nA. MACD histogram and daily Pearson IC")
    print("  Identical fixed chunk=16, resident FP32 price/return panels, synchronized wall time including grid setup and summaries.")
    print("  Peak VRAM measures allocator growth above resident tensors. Precision compares complete daily IC including the warmup prefix.")
    t, n = 2000, 4096
    generator = torch.Generator(device=device).manual_seed(130)
    close = 100 + 0.25 * torch.randn((t, n), generator=generator, device=device).cumsum(0)
    returns = torch.empty_like(close)
    returns[:-1] = close[1:] / close[:-1] - 1
    returns[-1].fill_(torch.nan)
    expr = sdv.macd(close, *(sdv.param(name) for name in ("fast", "slow", "signal")))[2]
    for dtype in ("float64", "float32"):
        configurations = {"two-stage": sdv.CompileConfig(compute_dtype=dtype, fuse_online_ic=False),
                          "online": sdv.CompileConfig(compute_dtype=dtype, fuse_online_ic=True)}
        for count in (64, 256, 512):
            params = _params(count)
            for config in configurations.values():
                for _ in range(warmup):
                    _measure_grid(expr, returns, params, config, 16)
            sample = defaultdict(list)
            outcomes = {}
            for trial in range(repeats):
                modes = tuple(configurations) if trial % 2 == 0 else tuple(reversed(configurations))
                for mode in modes:
                    result, elapsed, peak = _measure_grid(expr, returns, params, configurations[mode], 16)
                    sample[mode].append((elapsed, peak))
                    if trial == 0:
                        outcomes[mode] = result.daily_ic
                    del result
            reference, actual = outcomes["two-stage"], outcomes["online"]
            tolerance = 1e-8 if dtype == "float64" else 1e-7
            torch.testing.assert_close(actual, reference, equal_nan=True, rtol=0, atol=tolerance)
            error = (actual - reference).abs().nan_to_num().max().item()
            print(f"\n  {dtype} T={t}, N={n}, P={count}, max IC delta {error:.3g}")
            medians, peaks = {}, {}
            for mode, config in configurations.items():
                times, memory = zip(*sample[mode])
                medians[mode], peaks[mode] = median(times), max(memory)
                count_bins, spills = _binaries(expr, config, device)
                assert count_bins == 2 and spills == 0, (mode, count_bins, spills)
                print(f"    {mode:>9} | median {medians[mode]:.6f} s | range {min(times):.6f}–{max(times):.6f} s "
                      f"| peak {peaks[mode]:.2f} MiB | {count_bins} binaries | {spills} spills")
            print(f"    Two-stage / online: {medians['two-stage'] / medians['online']:.3f}x throughput, "
                  f"{peaks['two-stage'] / peaks['online']:.2f}x peak VRAM")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("a", "b", "baseline", "all"), default="all")
    parser.add_argument("--baseline-package", type=Path, help="directory of an installed Sandevistan 1.2.1 package")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    if args.track == "baseline" and args.baseline_package is None:
        parser.error("--track baseline requires --baseline-package")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    print("Sandevistan v1.3 memory and transfer benchmark")
    print(f"{device.name}, {device.multi_processor_count} SMs, {device.total_memory / MIB:.0f} MiB")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, Triton {triton.__version__}")
    print(f"Protocol: {args.warmup} warmups, {args.repeats} measured runs, median wall time.")
    if args.track in ("a", "all"):
        bench_ic(args.warmup, args.repeats)
    if args.track in ("b", "all"):
        from _v13_alpha_bench import bench_alpha

        bench_alpha(repeats=args.repeats, warmup=args.warmup, baseline_package=args.baseline_package)
    if args.track == "baseline":
        from _v13_alpha_bench import bench_alpha_baseline

        bench_alpha_baseline(args.baseline_package, repeats=args.repeats, warmup=args.warmup)


if __name__ == "__main__":
    main()
