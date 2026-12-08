"""Measure fixed and automatic MACD IC chunks with warmed CUDA inputs."""

import argparse
from statistics import median, pstdev
from time import perf_counter

import torch
import triton

import sandevistan as sdv


MIB = 1024**2
SETTINGS = (16, "auto")


def _benchmark(t, n, p, repeats, device):
    torch.cuda.empty_cache()
    random = torch.Generator(device=device).manual_seed(121)
    close = 100 + torch.randn((t, n), generator=random, device=device).cumsum(dim=0)
    future = torch.randn((t, n), generator=random, device=device)
    expr = sdv.macd(close, sdv.param("fast"), sdv.param("slow"), sdv.param("signal"))[2]
    params = {"fast": [5 + i % 16 for i in range(p)], "slow": [24 + (i // 16) % 8 for i in range(p)],
              "signal": [5 + i // 128 for i in range(p)]}

    fixed = sdv.grid_search(expr, params, future, param_chunk_size=16)
    auto = sdv.grid_search(expr, params, future, param_chunk_size="auto")
    torch.testing.assert_close(auto.daily_ic, fixed.daily_ic, atol=1e-6, rtol=0, equal_nan=True)
    del fixed, auto

    samples = {setting: [] for setting in SETTINGS}
    for trial in range(repeats):
        order = SETTINGS if trial % 2 == 0 else SETTINGS[::-1]
        for setting in order:
            torch.cuda.synchronize(device)
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            result = sdv.grid_search(expr, params, future, param_chunk_size=setting)
            torch.cuda.synchronize(device)
            seconds = perf_counter() - start
            peak = torch.cuda.max_memory_allocated(device) - baseline
            samples[setting].append((result.chunk_size, seconds, peak))
            del result

    print(f"\nT={t}, N={n}, P={p}")
    medians = []
    for setting in SETTINGS:
        chunks, elapsed, peaks = zip(*samples[setting])
        medians.append(median(elapsed))
        realized = ", ".join(str(chunk) for chunk in sorted(set(chunks)))
        print(f"  {str(setting):>4} | chunk {realized:>4} | median {median(elapsed) * 1000:8.3f} ms "
              f"| SD {pstdev(elapsed) * 1000:6.3f} ms | range {min(elapsed) * 1000:.3f}–{max(elapsed) * 1000:.3f} ms "
              f"| peak VRAM increase {max(peaks) / MIB:.2f} MiB")
    print(f"  Fixed / auto median {medians[0] / medians[1]:.3f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print("Sandevistan v1.2.1 automatic chunk benchmark")
    print(f"{props.name}, {props.multi_processor_count} SMs, {props.total_memory / MIB:.0f} MiB")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, Triton {triton.__version__}")
    print(f"FP64 MACD, Pearson IC, block_n=128, one warmup per mode and panel, {args.repeats} alternating trials.")
    print("Wall time includes grid setup, factor computation and IC summaries. Inputs and outputs stay on CUDA.")
    print("VRAM reports the maximum increase above resident inputs using the PyTorch allocator.")
    for n in (64, 4096):
        _benchmark(2000, n, 256, args.repeats, device)


if __name__ == "__main__":
    main()
