"""Benchmark the MACD/IC grid, Alpha101, and v1.2 cross-sectional changes.

For the optional CPU baselines, use a separate environment with VectorBT,
NumPy, pandas, Numba, and Plotly installed. TA-Lib enables a second baseline.
The CUDA sections use the installed Sandevistan package or PYTHONPATH.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


MIB = 1024**2
GRID_SHAPES = ((2000, 1024), (2000, 4096))
GRID_COUNTS = (16, 64, 256, 512)
CHUNK_SIZE = 16
CPU_BACKENDS = ("VectorBT Numba", "VectorBT TA-Lib")
RSS_RESERVE = 768 * MIB
VECTORBT_INSTALL = (
    'python -m pip install vectorbt==0.28.1 "plotly<6" "pandas<3" "numpy<2.3" "numba<0.62"'
)


def _prices(t, n):
    import numpy as np

    close = np.random.default_rng(12001).standard_normal((t, n), dtype=np.float32)
    np.cumsum(close, axis=0, out=close)
    close *= 0.25
    close += 100
    returns = np.full_like(close, np.nan)
    returns[:-1] = close[1:] / close[:-1] - 1
    return close, returns


def _parameters(p):
    # Aligned vectors. Each combination has fast < slow and is unique.
    return {
        "fast": [5 + i % 16 for i in range(p)],
        "slow": [24 + (i // 16) % 8 for i in range(p)],
        "signal": [5 + i // 128 for i in range(p)],
    }


def _peak_host_budget():
    available = int(next(
        row.split()[1] for row in Path("/proc/meminfo").read_text().splitlines()
        if row.startswith("MemAvailable:")
    )) * 1024
    for row in Path("/proc/self/cgroup").read_text().splitlines():
        if not row.startswith("0::"):
            continue
        root = Path("/sys/fs/cgroup")
        cgroup = root / row.split("::", 1)[1].lstrip("/")
        for folder in (cgroup, *cgroup.parents):
            if folder != root and root not in folder.parents:
                break
            limit = folder / "memory.max"
            if limit.exists() and (maximum := limit.read_text().strip()) != "max":
                used = int((folder / "memory.current").read_text())
                available = min(available, int(maximum) - used)
    return max(0, available - RSS_RESERVE)


def _process_memory():
    fields = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in ("VmSize", "VmHWM", "VmRSS"):
            fields[name] = int(value.split()[0]) * 1024
    return fields


def _limit_address_space(budget):
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    size = _process_memory()["VmSize"] + budget
    current_limits = [value for value in (soft, hard) if value != resource.RLIM_INFINITY]
    resource.setrlimit(resource.RLIMIT_AS, (min(size, *current_limits) if current_limits else size, hard))


def _cpu_worker(backend, t, n, p, repeats, result_file):
    import numba
    import numpy as np
    import pandas as pd
    import vectorbt as vbt

    if backend == "VectorBT TA-Lib":
        import talib

        indicator = vbt.IndicatorFactory.from_talib("MACD")
        version = f"VectorBT {vbt.__version__}, TA-Lib {talib.__version__}"
    else:
        indicator = vbt.MACD
        version = f"VectorBT {vbt.__version__}, Numba {numba.__version__}"

    @numba.njit
    def pearson(first, second, ret, combos):
        rows, cols = ret.shape
        ic = np.empty((combos, rows), dtype=np.float32)
        for combo in range(combos):
            offset = combo * cols
            for row in range(rows):
                sum_x = sum_y = 0.0
                count = 0
                for col in range(cols):
                    x = first[row, offset + col]
                    if second is not None:
                        x -= second[row, offset + col]
                    y = np.float64(ret[row, col])
                    if np.isfinite(x) and np.isfinite(y):
                        sum_x += x
                        sum_y += y
                        count += 1
                ic[combo, row] = np.nan
                if count < 2:
                    continue
                mean_x = sum_x / count
                mean_y = sum_y / count
                vx = vy = covariance = 0.0
                for col in range(cols):
                    x = first[row, offset + col]
                    if second is not None:
                        x -= second[row, offset + col]
                    y = np.float64(ret[row, col])
                    if np.isfinite(x) and np.isfinite(y):
                        a, b = x - mean_x, y - mean_y
                        covariance += a * b
                        vx += a * a
                        vy += b * b
                if vx > 0 and vy > 0:
                    ic[combo, row] = min(1.0, max(-1.0, covariance / np.sqrt(vx * vy)))
        return ic

    def workload(close_df, ret, count):
        params = _parameters(count)
        if backend == "VectorBT TA-Lib":
            result = indicator.run(
                close_df, fastperiod=params["fast"], slowperiod=params["slow"],
                signalperiod=params["signal"], param_product=False,
            )
            scores = pearson(result.macdhist.to_numpy(copy=False), None, ret, count)
        else:
            result = indicator.run(
                close_df, fast_window=params["fast"], slow_window=params["slow"],
                signal_window=params["signal"], macd_ewm=True, signal_ewm=True, param_product=False,
            )
            # Subtract MACD and signal while reducing IC to avoid another wide panel.
            scores = pearson(result.macd.to_numpy(copy=False), result.signal.to_numpy(copy=False), ret, count)
        start = _grid_lookback(params)
        sample = scores[:, start:].astype(np.float64)
        mean = np.nanmean(sample, axis=1)
        std = np.nanstd(sample, axis=1, ddof=1)
        days = np.isfinite(sample).sum(axis=1)
        summaries = (mean, std, mean / std, (sample > 0).sum(axis=1) / days, days)
        return scores, summaries

    # Compile Numba using both aligned parameter columns and the same memory layout.
    warm_price, warm_returns = _prices(96, 8)
    workload(pd.DataFrame(warm_price.astype(np.float64)), warm_returns, 2)
    budget = _peak_host_budget()
    _limit_address_space(budget)
    close, returns = _prices(t, n)
    close_df = pd.DataFrame(close.astype(np.float64))
    del close
    budget = min(budget, _peak_host_budget())
    preflight = _cpu_preflight(backend, t, n, p, budget)
    if preflight is not None:
        print(json.dumps(preflight))
        return
    _limit_address_space(budget)
    times = []
    peak = 0
    for _ in range(repeats):
        Path("/proc/self/clear_refs").write_text("5")
        baseline = _process_memory()["VmRSS"]
        start = perf_counter()
        scores, summaries = workload(close_df, returns, p)
        times.append(perf_counter() - start)
        peak = max(peak, _process_memory()["VmHWM"] - baseline)
    np.savez(result_file, scores=scores, summaries=summaries)
    print(json.dumps({"status": "OK", "secs": median(times), "peak": peak, "version": version}))


def _grid_lookback(params):
    return max(s + q - 2 for s, q in zip(params["slow"], params["signal"]))


def _cpu_preflight(backend, t, n, p, budget):
    arrays = 3 if backend == "VectorBT TA-Lib" else 2
    minimum = arrays * t * n * p * 8
    if minimum > budget:
        return {"status": "SKIPPED_PREFLIGHT", "floor": minimum, "budget": budget}
    return None


def _cpu_case(backend, t, n, p, repeats, directory):
    import numpy as np

    report = _cpu_preflight(backend, t, n, p, _peak_host_budget())
    result_file = Path(directory) / "cpu.npz"
    if report is None:
        env = os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
        proc = subprocess.run(
            [sys.executable, __file__, "--cpu-worker", backend, str(t), str(n), str(p), str(repeats), str(result_file)],
            env=env, text=True, capture_output=True, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"{backend} worker exited with code {proc.returncode}\n{proc.stdout}{proc.stderr}")
        if proc.stderr:
            print(proc.stderr.strip())
        report = json.loads(proc.stdout.splitlines()[-1])
    status = report["status"]
    if status == "SKIPPED_PREFLIGHT":
        print(f"  {backend:<16} SKIPPED_PREFLIGHT | minimum outputs {report['floor'] / MIB:,.1f} MiB"
              f", host headroom {report['budget'] / MIB:,.1f} MiB")
    elif status == "OOM":
        print(f"  {backend:<16} OOM | worker allocation failed under its host memory limit: {report['error']}")
    else:
        with np.load(result_file) as saved:
            report["scores"], report["summaries"] = saved["scores"], saved["summaries"]
        result_file.unlink()
        print(f"  {backend:<16} {report['secs']:10.3f} s   RSS +{report['peak'] / MIB:9.1f} MiB"
              f"   | {report['version']}")
    return report


def _gpu_measure(fn, repeats, *, warmup=True):
    import torch

    if warmup:
        fn()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    times = []
    result = None
    for _ in range(repeats):
        del result
        start = perf_counter()
        result = fn()
        torch.cuda.synchronize()
        times.append(perf_counter() - start)
    peak = torch.cuda.max_memory_allocated()
    return result, median(times), peak - before, peak


def _static_kernels():
    from sandevistan import cross_triton, eval as sdv_eval, ops_triton, rolling_triton

    return (
        *cross_triton.KERNELS, *rolling_triton.KERNELS, ops_triton._rolling_kernel,
        ops_triton._cross_section_kernel, sdv_eval._pearson_kernel, sdv_eval._rank_sorted_kernel,
    )


def _clear_kernel_caches():
    import sandevistan as sdv

    sdv.clear_cache()
    for kernel in _static_kernels():
        kernel.device_caches.clear()


def _kernel_stats():
    from sandevistan.codegen import _KERNEL_CACHE

    generated = {binary for entry in _KERNEL_CACHE.values() for binary in entry.binaries}
    standalone = {
        binary for kernel in _static_kernels()
        for cache, *_ in kernel.device_caches.values() for binary in cache.values()
    }
    binaries = generated | standalone
    return len(binaries), sum(binary.n_spills for binary in binaries)


def _gpu_case(close, returns, params, dtype, repeats, cpu):
    import numpy as np
    import sandevistan as sdv
    import torch

    _clear_kernel_caches()
    config = sdv.CompileConfig(compute_dtype=dtype)
    hist = sdv.macd(close, *(sdv.param(name) for name in params))[2]

    def workload():
        return sdv.grid_search(hist, params, returns, metrics=("ic",), param_chunk_size=CHUNK_SIZE, config=config)

    try:
        result, secs, delta, _ = _gpu_measure(workload, repeats)
    except torch.cuda.OutOfMemoryError as error:
        print(f"  Sandevistan {dtype:<7} OOM | {error}")
        return
    count, spills = _kernel_stats()
    assert count > 0 and spills == 0, (dtype, count, spills)
    print(f"  Sandevistan {dtype:<7} {secs:10.3f} s   VRAM +{delta / MIB:8.1f} MiB"
          f"   | {count} Triton binaries, spills {spills}")
    daily = result.daily_ic.cpu().numpy()
    metrics = result.ic_slices["all"]
    summaries = np.stack([getattr(metrics, name).cpu().numpy() for name in (
        "ic_mean", "ic_std", "icir", "ic_win_rate", "valid_days",
    )])
    assert result.effective_start_idx == _grid_lookback(params)
    for backend, report in cpu.items():
        if report["status"] != "OK":
            continue
        print(f"    vs {backend:<16} {report['secs'] / secs:8.2f}x speed"
              f"   {report['peak'] / max(delta, 1):8.2f}x peak memory ratio (RSS / VRAM)")
        if backend == "VectorBT TA-Lib":
            tolerance = 2e-6 if dtype == "float64" else 2e-4
            np.testing.assert_allclose(daily, report["scores"], rtol=0, atol=tolerance, equal_nan=True)
            np.testing.assert_allclose(summaries[:3], report["summaries"][:3],
                                       atol=5 * tolerance, rtol=0, equal_nan=True)
            np.testing.assert_array_equal(summaries[-1], report["summaries"][-1])
            difference = np.nanmax(np.abs(daily - report["scores"]))
            print(f"      TA-Lib daily IC max |difference| {difference:.3g}")
        else:
            burn_in = 10 * max(params["slow"])
            if burn_in < daily.shape[1] - 1:
                difference = np.nanmax(np.abs(daily[:, burn_in:] - report["scores"][:, burn_in:]))
                print(f"      Native recursive EMA daily IC after {burn_in} bars, max |difference| {difference:.3g}")


def _grid(args):
    use_cpu = args.engine in ("cpu", "both")
    use_cuda = args.engine in ("cuda", "both")
    backends = []
    if use_cpu and importlib.util.find_spec("vectorbt") is None:
        print(f"Optional VectorBT baseline requires: {VECTORBT_INSTALL}")
    elif use_cpu:
        backends.append(CPU_BACKENDS[0])
        if importlib.util.find_spec("talib") is not None:
            backends.append(CPU_BACKENDS[1])
        else:
            print("Optional VectorBT TA-Lib baseline requires: python -m pip install TA-Lib")

    print("\nA. Aligned MACD histogram grid + pairwise-finite daily Pearson IC and all-period summary")
    print(f"  Synchronized wall time, median of {args.repeats or 1}, JIT warm. Input prep and transfers excluded.")
    print(f"  Sandevistan chunk={CHUNK_SIZE}. Both engines receive identical float32 price values.")
    if backends:
        print("  Each CPU case runs in a fresh single-thread child. Timed RSS starts after inputs; "
              f"allocation cap preserves {RSS_RESERVE / MIB:.0f} MiB of host headroom.")
        print("  VectorBT native EMA starts recursively. TA-Lib and Sandevistan use aligned SMA seeds.")
    shapes = ((384, 32),) if args.smoke else GRID_SHAPES
    counts = (4,) if args.smoke else GRID_COUNTS
    with TemporaryDirectory(prefix="sdv-vbt-bench-") as directory:
        for t, n in shapes:
            if args.assets and n not in args.assets:
                continue
            for p in args.params or counts:
                print(f"[T,N]=[{t},{n}], P={p}" + (" (scalability probe)" if p == 512 else ""), flush=True)
                cpu = {backend: _cpu_case(backend, t, n, p, args.repeats or 1, directory)
                       for backend in backends}
                if use_cuda:
                    import torch

                    close, returns = [torch.from_numpy(a).cuda() for a in _prices(t, n)]
                    params = _parameters(p)
                    for dtype in ("float64", "float32"):
                        _gpu_case(close, returns, params, dtype, args.repeats or 1, cpu)
                    del close, returns
    if use_cpu and not use_cuda and not backends:
        raise SystemExit(1)


def _alpha_panel(t, n):
    import torch

    gen = torch.Generator(device="cuda").manual_seed(12002)

    def rand():
        return torch.rand((t, n), device="cuda", generator=gen)

    close = 15 + 70 * rand() + 10 * rand().cumsum(0) / t
    days = torch.arange(t, device="cuda")
    cycle = torch.sin(days * (6 * torch.pi / 7))
    close[:, 1] = 6 + 0.08 * cycle + 0.001 * days  # Alpha096 requires consecutive nonconstant rank windows.
    opening = close + 3 * (rand() - 0.5)
    high = torch.maximum(opening, close) + rand()
    low = torch.minimum(opening, close) - rand()
    volume = 1e5 + 9e5 * rand()
    returns = torch.full_like(close, torch.nan)
    returns[1:] = close[1:] / close[:-1] - 1
    cap = close * (1e5 + 1e7 * rand())
    vwap = (opening + high + low + close) * 0.25
    volume[:, 1] = 200_000 * (1 + 0.25 * cycle) / vwap[:, 1]
    groups = torch.arange(n, device="cuda", dtype=torch.int32) % 108
    groups = groups.expand(t, n).contiguous()
    for field in (opening, high, low, close, volume, returns, vwap):
        field[t // 2:t // 2 + 5, ::191] = torch.nan
    return {
        "open": opening, "high": high, "low": low, "close": close, "volume": volume,
        "vwap": vwap, "returns": returns, "cap": cap, "sector": groups // 9,
        "industry": groups // 3, "subindustry": groups,
    }


def _alpha101(args):
    import sandevistan as sdv
    from sandevistan.alpha101 import ALPHA101
    import torch

    t, n = (300, 128) if args.smoke else (1000, 2048)
    repeats = args.repeats or 3
    panel = _alpha_panel(t, n)
    assert len(ALPHA101) == 101
    _clear_kernel_caches()
    print(f"\nB. Alpha101, [T,N]=[{t},{n}], 101 sequential factors, {repeats} timed sweeps after compilation")
    start = perf_counter()
    for name, build in ALPHA101.items():
        output = sdv.compute(build(panel))
        assert tuple(output.shape) == (t, n) and not output.isinf().any().item(), name
        assert output.isfinite().any().item(), name
        del output
    torch.cuda.synchronize()
    first = perf_counter() - start

    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    sweeps, factor_times = [], {name: [] for name in ALPHA101}
    for _ in range(repeats):
        sweep_start = perf_counter()
        for name, build in ALPHA101.items():
            start = perf_counter()
            output = sdv.compute(build(panel))
            torch.cuda.synchronize()
            factor_times[name].append(perf_counter() - start)
            del output
        sweeps.append(perf_counter() - sweep_start)
    peak = torch.cuda.max_memory_allocated()
    count, spills = _kernel_stats()
    assert count > 0 and spills == 0, (count, spills)
    factor_median = median(median(times) for times in factor_times.values())
    print(f"  First sweep incl. JIT and output checks: {first:.3f} s")
    print(f"  Warm sweep total {median(sweeps):.3f} s | median factor {factor_median * 1000:.3f} ms")
    print(f"  Peak VRAM {peak / MIB:.1f} MiB | +{(peak - before) / MIB:.1f} MiB above inputs")
    print(f"  Distinct Triton binaries {count} (PyTorch kernels excluded) | register spills {spills}")


def _cross_section(args):
    import torch
    from sandevistan import cross_triton

    print("\nC. v1.1 paths compared with v1.2 on the same inputs")
    generator = torch.Generator(device="cuda").manual_seed(12003)
    repeats = args.repeats or 3

    t, n, b, k = (64, 128, 8, 30) if args.smoke else (512, 2048, 8, 30)
    x = torch.randn((b, t, n), generator=generator, device="cuda")
    exposures = torch.randn((t, n, k), generator=generator, device="cuda")
    x[:, 7::19, ::13] = torch.nan
    exposures[11::37, ::53, 0] = torch.nan
    options = dict(ridge=1e-6, add_intercept=False)
    baseline, old_secs, old_peak, _ = _gpu_measure(
        lambda: cross_triton.neutralize(x, exposures, **options, reuse_gram=False), repeats,
    )
    improved, new_secs, new_peak, _ = _gpu_measure(
        lambda: cross_triton.neutralize(x, exposures, **options), repeats,
    )
    torch.testing.assert_close(improved, baseline, atol=1e-6, rtol=0, equal_nan=True)
    print(f"  cs_neutralize [B,T,N,K]=[{b},{t},{n},{k}], shared validity masks, no intercept")
    print(f"    {old_secs * 1000:.2f} → {new_secs * 1000:.2f} ms ({old_secs / new_secs:.2f}x)"
          f" | peak VRAM +{old_peak / MIB:.1f} → +{new_peak / MIB:.1f} MiB | residuals agree to 1e-6")
    del baseline, improved, x, exposures

    t, n = (64, 128) if args.smoke else (2000, 4096)
    x = torch.randn((t, n), generator=generator, device="cuda")
    groups = torch.randint(0, 30, (t, n), generator=generator, device="cuda", dtype=torch.int64)
    x[30::41, ::101] = torch.nan
    groups[19::59, ::107] = -1
    baseline, old_secs, old_peak, _ = _gpu_measure(
        lambda: cross_triton.group_demean(x, groups, time_tile=t), repeats,
    )
    improved, new_secs, new_peak, _ = _gpu_measure(
        lambda: cross_triton.group_demean(x, groups), repeats,
    )
    torch.testing.assert_close(improved, baseline, atol=0, rtol=0, equal_nan=True)
    if not args.smoke:
        assert new_peak < 80 * MIB, f"Tiled group demeaning allocated {new_peak / MIB:.1f} MiB"
    print(f"  cs_demean [T,N]=[{t},{n}], 30 groups")
    print(f"    {old_secs * 1000:.2f} → {new_secs * 1000:.2f} ms ({old_secs / new_secs:.2f}x)"
          f" | peak VRAM +{old_peak / MIB:.1f} → +{new_peak / MIB:.1f} MiB"
          f" ({1 - new_peak / old_peak:.1%} lower) | exact agreement")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--cpu-worker":
        backend, t, n, p, repeats, result_file = sys.argv[2:]
        try:
            _cpu_worker(backend, int(t), int(n), int(p), int(repeats), result_file)
        except MemoryError as error:
            print(json.dumps({"status": "OOM", "error": str(error) or type(error).__name__}))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=("a", "b", "c", "all"), default="all")
    parser.add_argument("--engine", choices=("both", "cpu", "cuda"), default="both", help="Section A engines")
    parser.add_argument("--params", nargs="+", type=int, choices=(4, *GRID_COUNTS), help="Limit section A grid sizes")
    parser.add_argument("--assets", nargs="+", type=int, choices=(32, 1024, 4096), help="Limit section A panel widths")
    parser.add_argument("--repeats", type=int, help="Override default repetitions (1 for A, 3 for B and C)")
    parser.add_argument("--smoke", action="store_true", help="Use small panels to check the benchmark wiring")
    args = parser.parse_args()
    if args.repeats is not None and args.repeats < 1:
        parser.error("--repeats must be positive")

    needs_cuda = args.section != "a" or args.engine != "cpu"
    if needs_cuda:
        import sandevistan as sdv
        import torch
        import triton

        if not torch.cuda.is_available():
            raise SystemExit("CUDA is required. To run only VectorBT, use --section a --engine cpu.")
        print(f"Device: {torch.cuda.get_device_name()} | PyTorch {torch.__version__} | Triton {triton.__version__}")
        print(f"Sandevistan path: {sdv.__file__}")
    if args.section in ("a", "all"):
        _grid(args)
    if args.section in ("b", "all"):
        _alpha101(args)
    if args.section in ("c", "all"):
        _cross_section(args)


if __name__ == "__main__":
    main()
