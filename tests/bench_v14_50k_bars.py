"""Run the v1.4.1 50,000-bar acceptance and write a report and CSV."""

import argparse
import csv
from dataclasses import fields
import json
import os
from pathlib import Path
import platform
from statistics import median, pstdev
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import triton

import sandevistan as sdv
from sandevistan import codegen, eval as grid_eval, runtime
from _v12_tri_common import macd_panel, macd_params
from _v12_tri_cuda import _compiler_trace, _observe_binaries


T = 50_000
MIB = 1024**2
A_WIDTHS = (1024, 2048)
A_COUNTS = (64, 256)
CPU_MODES = ("stream-talib", "stream-numba", "aot")
FIELDS = ("track", "engine", "mode", "T", "N", "P", "d", "chunk_size", "compile_s",
          "compute_s", "compute_std_s", "compute_trials", "e2e_s", "e2e_std_s", "e2e_trials",
          "mem_mib", "mem_type", "e2e_mem_mib", "binaries", "spills", "max_err",
          "factor_median_s", "factors", "status", "notes")


def measure(work, *, retain=False, warm=None):
    """Synchronized wall samples, real launches, and allocator peak above existing inputs."""
    torch.cuda.synchronize()
    with _observe_binaries() as binaries, _compiler_trace() as compiled:
        before = perf_counter()
        (warm or work)()
        torch.cuda.synchronize()
        estimate = perf_counter() - before
    repeats = 5 if estimate < 3 else 3
    samples, peaks = [], []
    result = None
    with _compiler_trace() as timed:
        for i in range(repeats):
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            before = perf_counter()
            result = work()
            torch.cuda.synchronize()
            samples.append(perf_counter() - before)
            peaks.append((torch.cuda.max_memory_allocated() - baseline) / MIB)
            if not retain or i + 1 != repeats:
                del result
                result = None
    return dict(median_s=median(samples), std_s=pstdev(samples), samples=samples, peak_mib=max(peaks),
                binaries=len(binaries), spills=sum(binaries.values()),
                compile_s=sum(seconds for _, seconds, hit in compiled if not hit),
                new_binaries=sum(not hit for _, _, hit in compiled), warm_jit=len(compiled),
                timed_jit=len(timed), output=result,
                repeats=repeats)


def paired_row(track, mode, t, n, resident, e2e, **extra):
    if resident["timed_jit"] or e2e["timed_jit"] or e2e["warm_jit"]:
        raise RuntimeError(f"{track} {mode}: unexpected compiler visits after resident warmup")
    spills = max(resident["spills"], e2e["spills"])
    assert spills == 0, (track, mode, spills)
    return dict(track=track, engine="Sandevistan", mode=mode, T=t, N=n,
                compile_s=resident["compile_s"], compute_s=resident["median_s"],
                compute_std_s=resident["std_s"], compute_trials=len(resident["samples"]),
                e2e_s=e2e["median_s"], e2e_std_s=e2e["std_s"], e2e_trials=len(e2e["samples"]),
                compute_samples=resident["samples"], e2e_samples=e2e["samples"],
                mem_mib=resident["peak_mib"], mem_type="VRAM", e2e_mem_mib=e2e["peak_mib"],
                binaries=resident["binaries"], spills=spills, status="OK", **extra)


def _macd_expr(close):
    return sdv.macd(close, *(sdv.param(name) for name in ("fast", "slow", "signal")))[2]


def _export_ic(result):
    summary = result.ic_slices["all"]
    for field in fields(summary):
        getattr(summary, field.name).cpu()
    return result.daily_ic.cpu().numpy(), result.chunk_size


def bench_grid(data_dir):
    import gc
    from triton import knobs

    sdv.clear_cache()
    grid_eval._online_ic_finish_kernel.device_caches.clear()
    with TemporaryDirectory(prefix="sdv141-triton-") as cache, knobs.cache.scope():
        knobs.cache.dir = cache
        for n in A_WIDTHS:
            close, labels = map(torch.from_numpy, macd_panel(T, n))
            for p in A_COUNTS:
                params = macd_params(p)
                for dtype in ("float64", "float32"):
                    print(f"A Sandevistan N={n}, P={p}, {dtype}", flush=True)
                    cfg = sdv.CompileConfig(compute_dtype=dtype)
                    x, y = close.cuda(), labels.cuda()
                    expr = _macd_expr(x)
                    resident = measure(lambda: sdv.grid_search(expr, params, y, config=cfg), retain=True)
                    result = resident.pop("output")
                    chunk = result.chunk_size
                    plan = runtime._partition(expr, cfg)
                    entry = codegen._get_kernel(plan.stages[0].lowered, online_ic=True)
                    assert len(entry.binaries) == 1 and resident["binaries"] == 2, (p, dtype, resident["binaries"])
                    expected_jit = 2 if n == A_WIDTHS[0] and p == A_COUNTS[0] else 0
                    # The finish kernel is shared across precisions and already warm in FP32.
                    expected_jit -= int(expected_jit > 0 and dtype == "float32")
                    assert resident["new_binaries"] == expected_jit, (dtype, resident["new_binaries"], expected_jit)
                    assert resident["peak_mib"] < 250, (p, dtype, resident["peak_mib"])
                    daily = result.daily_ic.cpu().numpy()
                    del result, x, y, expr, plan
                    gc.collect()

                    def end_to_end():
                        gpu_x, gpu_y = close.cuda(), labels.cuda()
                        return _export_ic(sdv.grid_search(_macd_expr(gpu_x), params, gpu_y, config=cfg))

                    e2e = measure(end_to_end, retain=True)
                    exported, e2e_chunk = e2e.pop("output")
                    np.testing.assert_array_equal(exported, daily)
                    np.savez(data_dir / f"gpu-{dtype}-{T}-{n}-{p}.npz", daily=exported)
                    del daily, exported
                    yield paired_row("A", f"{dtype}-auto", T, n, resident, e2e, P=p, chunk_size=chunk,
                                     notes=f"Auto chose online Pearson; {e2e_chunk} parameters per E2E chunk. "
                                           f"{resident['new_binaries']} cold compilations and zero timed JIT visits.")
            del close, labels
            gc.collect()
            torch.cuda.empty_cache()


def _save_rows(path, rows):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def gpu_tracks(tracks, data_dir):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for GPU tracks")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    for track in tracks:
        if track == "A":
            work = bench_grid(data_dir)
        elif track == "B":
            work = bench_mtf()
        elif track == "C":
            from _v14_50k_rolling import bench_rolling
            work = bench_rolling(measure)
        else:
            work = bench_alpha()
        rows = []
        for row in work:
            rows.append(row)
            _save_rows(data_dir / f"track-{track}.json", rows)
            print(f"{track} {row['mode']}: {row['compute_s']:.3f}s / {row['e2e_s']:.3f}s, "
                  f"{row['mem_mib']:.2f} MiB", flush=True)
        torch.cuda.empty_cache()


def _copy_to_cuda(panel):
    return {name: value.cuda() for name, value in panel.items()}


def _combine_mtf(macd, rsi, atr):
    return sdv.ir._wrap(macd) + sdv.ir._wrap(rsi) * 0.02 + sdv.ir._wrap(atr)


def _mtf_components(panel, axes=None, mode="closed"):
    c, h, l = (panel[name] for name in ("close", "high", "low"))
    attrs = [dict(timeframe=axis, mtf_mode=mode) for axis in axes] if axes else ({}, {}, {})
    return (sdv.macd(c, 12, 26, 9, **attrs[0])[2], sdv.rsi(c, 14, **attrs[1]),
            sdv.atr(h, l, c, 14, **attrs[2]))


def _require_agreement(a, b, atol, rtol=0):
    maximum = 0.0
    for left, right in zip(a.split(512), b.split(512), strict=True):
        torch.testing.assert_close(left, right, equal_nan=True, atol=atol, rtol=rtol)
        error = (left - right).abs().nan_to_num().max().item()
        maximum = max(maximum, error)
    return maximum


def _calendar(t):
    minutes = np.arange(t, dtype=np.int64)
    session_days = np.busday_offset(np.datetime64("2026-01-05"), minutes // 240)
    return session_days.astype("datetime64[s]").astype(np.int64) + 9 * 3600 + minutes % 240 * 60


def bench_mtf():
    n = 2048
    rng = torch.Generator().manual_seed(14105)
    close = torch.randn((T, n), generator=rng)
    torch.cumsum(close, dim=0, out=close)
    close.mul_(0.04).add_(150)
    high = torch.rand((T, n), generator=rng).mul_(0.2).add_(close).add_(0.05)
    low = torch.rand((T, n), generator=rng).mul_(-0.2).add_(close).sub_(0.05)
    host = dict(close=close, high=high, low=low)
    timestamps = _calendar(T)
    axes = tuple(sdv.build_timeframe_index(timestamps, frame) for frame in ("5m", "15m", "60m"))
    bars = tuple(axis.num_bars for axis in axes)
    cfg = sdv.CompileConfig(block_n=64, pointwise_block=512, max_stateful_ops=12)

    def fused(panel, mode, axes):
        return sdv.compute(_combine_mtf(*_mtf_components(panel, axes, mode)), config=cfg)

    def closed_reference(panel, axes):
        close5 = sdv.resample_series(panel["close"], axes[0])
        close15 = sdv.resample_series(panel["close"], axes[1])
        ohlc = sdv.resample_ohlcv(axes[2], **panel)
        compressed = (sdv.compute(sdv.macd(close5)[2], config=cfg),
                      sdv.compute(sdv.rsi(close15), config=cfg),
                      sdv.compute(sdv.atr(ohlc["high"], ohlc["low"], ohlc["close"]), config=cfg))
        aligned = [sdv.align_to_base(values, axis) for values, axis in zip(compressed, axes, strict=True)]
        return sdv.compute(_combine_mtf(*aligned), config=cfg)

    def live_reference(panel, axes):
        parts = [sdv.compute(expr, config=cfg) for expr in _mtf_components(panel, axes, "live")]
        return sdv.compute(_combine_mtf(*parts), config=cfg)

    gpu = _copy_to_cuda(host)
    plan = runtime._partition(_combine_mtf(*_mtf_components(gpu, axes)), cfg)
    assert len(plan.stages) == 1 and len(plan.stages[0].lowered.timeframes) == 3
    del plan
    closed = fused(gpu, "closed", axes)
    live = fused(gpu, "live", axes)
    closed_max = _require_agreement(closed, closed_reference(gpu, axes), atol=1e-6, rtol=1e-6)
    live_max = _require_agreement(live, live_reference(gpu, axes), atol=1e-6, rtol=1e-6)
    closes60 = axes[2].bar_close_indices
    _require_agreement(closed[closes60], live[closes60], atol=1e-6, rtol=1e-6)
    del closed, live, gpu

    methods = (
        ("closed-single-loop", lambda panel, indexes: fused(panel, "closed", indexes), closed_max),
        ("closed-resample-compute-align", closed_reference, 0.0),
        ("live-single-loop", lambda panel, indexes: fused(panel, "live", indexes), live_max),
        ("live-three-loops", live_reference, 0.0),
    )
    for name, work, error in methods:
        print(f"B {name}, {bars} compressed bars", flush=True)
        gpu = _copy_to_cuda(host)
        resident = measure(lambda: work(gpu, axes))
        del gpu
        e2e = measure(lambda: work(_copy_to_cuda(host), axes).cpu())
        note = (f"208 full 240-minute weekday sessions plus an 80-minute tail. Observed buckets {bars}, "
                "including the terminal partial bucket. Both modes reuse the prebuilt calendar for E2E. "
                "The live control evaluates each provisional indicator separately; close-resample output "
                "is only a valid reference for closed mode.")
        yield paired_row("B", name, T, n, resident, e2e, max_err=error, notes=note)


def _alpha_inputs(t, n):
    rng = torch.Generator().manual_seed(12002)
    def uniform():
        return torch.rand((t, n), generator=rng)

    close = uniform().mul_(70).add_(15)
    variation = uniform()
    torch.cumsum(variation, dim=0, out=variation)
    close.add_(variation, alpha=10 / t)
    del variation
    day = torch.arange(t, dtype=torch.float32)
    cycle = torch.sin(day * (6 * np.pi / 7))
    close[:, 1] = 6 + 0.08 * cycle + 0.001 * day
    opening = uniform().sub_(0.5).mul_(3).add_(close)
    high = torch.maximum(opening, close).add_(uniform())
    low = torch.minimum(opening, close).sub_(uniform())
    volume = uniform().mul_(9e5).add_(1e5)
    vwap = (opening + high).add_(low).add_(close).mul_(0.25)
    volume[:, 1] = 200_000 * (1 + 0.25 * cycle) / vwap[:, 1]
    returns = torch.empty_like(close)
    returns[0] = torch.nan
    torch.div(close[1:], close[:-1], out=returns[1:])
    returns[1:].sub_(1)
    cap = uniform().mul_(1e7).add_(1e5).mul_(close)
    group = torch.arange(n, dtype=torch.int32) % 108
    return dict(open=opening, high=high, low=low, close=close, volume=volume, vwap=vwap,
                returns=returns, cap=cap, sector=(group // 9).expand(t, n),
                industry=(group // 3).expand(t, n), subindustry=group.expand(t, n))


def bench_alpha():
    n = 1024
    host = _alpha_inputs(T, n)
    cfg = sdv.CompileConfig(pointwise_block=512, max_fused_nodes=32, max_stage_outputs=8)
    times = {"resident": [], "e2e": []}
    warm_validation = {}

    def sweep(panel, *, export=False, verify=False):
        kind = "e2e" if export else "resident"
        samples = []
        for name, factor in sdv.ALPHA101.items():
            start = perf_counter()
            output = sdv.compute(factor(panel), config=cfg)
            if export:
                target = output.cpu()
                del target
            torch.cuda.synchronize()
            samples.append(perf_counter() - start)
            if verify:
                inf = sum(int(block.isinf().sum().item()) for block in output.split(2048))
                finite = any(bool(block.isfinite().any().item()) for block in output.split(2048))
                warm_validation[name] = inf, finite
            del output
        times[kind].append(median(samples))

    panel = _copy_to_cuda(host)
    print("D resident, all 101 factors, one output at a time", flush=True)
    resident = measure(lambda: sweep(panel), warm=lambda: sweep(panel, verify=True))
    del panel
    assert len(warm_validation) == 101
    inf = sum(item[0] for item in warm_validation.values())
    finite = sum(item[1] for item in warm_validation.values())
    if inf or finite != 101:
        raise RuntimeError(f"Invalid Alpha101 factors: {[(name, item) for name, item in warm_validation.items() if item[0] or not item[1]]}")
    print("D E2E, all 101 outputs sent to pageable host buffers and released", flush=True)
    e2e = measure(lambda: sweep(_copy_to_cuda(host), export=True))
    yield paired_row("D", "alpha101-sequential", T, n, resident, e2e, factors=101,
                     factor_median_s=median(times["resident"][1:]),
                     notes=f"101/101 factors with finite observations, {inf} infinities across the full validated sweep. "
                           f"Median per factor including synchronous host export {median(times['e2e'][1:]):.6f}s. "
                           "E2E transfers 101 complete result matrices; releases each GPU and host output before the next.")


def _cpu_path(directory, mode, n, p, suffix):
    return directory / f"{mode}-{T}-{n}-{p}.{suffix}"


def _append_comparison(row, daily, reference):
    a_finite, b_finite = np.isfinite(daily), np.isfinite(reference)
    mask = a_finite & b_finite
    mismatch = int(np.count_nonzero(a_finite != b_finite))
    error = float(np.abs(daily[mask].astype(np.float64) - reference[mask]).max(initial=0))
    row["max_err"] = error
    row["notes"] = (row.get("notes", "") + f" Compared with TA-Lib over {int(mask.sum()):,} finite pairs, "
                    f"{mismatch:,} finite-mask differences.").strip()


def _collect(data_dir, cpu_dir):
    rows = {track: json.loads((data_dir / f"track-{track}.json").read_text(encoding="utf-8"))
            for track in "ABCD"}
    assert tuple(map(len, rows.values())) == (8, 4, 4, 1), {key: len(value) for key, value in rows.items()}
    gpu = {(row["N"], row["P"], row["mode"]): row for row in rows["A"]}
    for n in A_WIDTHS:
        for p in A_COUNTS:
            with np.load(_cpu_path(cpu_dir, "stream-talib", n, p, "npz")) as file:
                ref = file["daily"]
            assert ref.shape == (p, T)
            for mode in CPU_MODES:
                row = json.loads(_cpu_path(cpu_dir, mode, n, p, "json").read_text(encoding="utf-8"))
                if row["status"] == "OK":
                    with np.load(_cpu_path(cpu_dir, mode, n, p, "npz")) as file:
                        _append_comparison(row, file["daily"], ref)
                    row["compute_trials"] = row["e2e_trials"] = len(row["compute_samples"])
                    row["e2e_std_s"] = row["compute_std_s"]
                    row["e2e_samples"] = row["compute_samples"]
                rows["A"].append(row)
            for dtype in ("float64", "float32"):
                row = gpu[n, p, f"{dtype}-auto"]
                with np.load(data_dir / f"gpu-{dtype}-{T}-{n}-{p}.npz") as file:
                    _append_comparison(row, file["daily"], ref)
    rows["A"].sort(key=lambda row: (row["N"], row["P"], row["engine"], row["mode"]))
    return [row for track in "ABCD" for row in rows[track]]


def _write_artifacts(rows, output_dir):
    from bench_v12_tri_engine import _cpu_name, _cpu_topology, _installed, _meminfo

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "v1.4.1_50k_bench_summary.csv"
    report_path = output_dir / "v1.4.1_50k_bench_report.txt"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    physical, logical, cpus = _cpu_topology()
    heading = {
        "A": "MACD histogram and per-bar Pearson IC",
        "B": "Multi-timeframe fused indicators",
        "C": "Large-window rolling stability and suffix workspace",
        "D": "Streaming Alpha101 production",
    }
    with report_path.open("w", encoding="utf-8") as report:
        def write(message=""):
            print(message, file=report)

        write("Sandevistan v1.4.1 — 50,000-bar acceptance benchmark")
        write(f"{_cpu_name()} | {physical} physical cores, {logical} logical CPUs | "
              f"{len(cpus)} pinned CPU workers | {_meminfo()['MemTotal'] / MIB:.0f} MiB RAM")
        write(f"{props.name} | {props.multi_processor_count} SMs | {props.total_memory / MIB:.0f} MiB VRAM | "
              f"CUDA {torch.version.cuda} | PyTorch {torch.__version__} | Triton {triton.__version__}")
        write(f"Python {platform.python_version()} | NumPy {np.__version__} | "
              + " | ".join(f"{pkg} {_installed(pkg)}" for pkg in ("vectorbt", "numba", "TA-Lib", "KunQuant")))
        write("Run `python tests/bench_v14_50k_bars.py` from the project root with these dependencies.")
        write("Each case uses at least one warmup and three trials (five for warmups under three seconds). "
              "Reports use median and population standard deviation. CPU cases run in isolated processes with "
              "one logical CPU per physical core. CPU E2E has no PCIe transfer.")
        write("GPU resident peak is measured above live inputs. GPU E2E includes input uploads and result downloads, "
              "and its allocator increment therefore includes those GPU input copies.")
        write("Track A uses one finite-pair cross-sectional Pearson IC per bar (the grid API's daily_ic). "
              "GPU auto scheduling caps per-launch online workspace. The peak also includes full-grid IC results. "
              "A materialized 16-combination FP32 factor tensor alone would use 3.05 or 6.10 GiB at N=1024 or 2048.")
        write("The native VectorBT Numba backend uses its own EMA initialization, so its maximum difference "
              "from the TA-Lib reference includes the warmup transient.")
        for track, title in heading.items():
            write(f"\n{track}. {title}")
            if track == "B":
                write("  Completed 5m, 15m and 60m buckets number 10000, 3333 and 833 respectively. "
                      "The measured calendar retains the final partial 15m and 60m buckets.")
            for row in (case for case in rows if case["track"] == track):
                shape = f"{row['T']}×{row['N']}"
                args = ", ".join(f"{name}={row[name]}" for name in ("P", "d", "chunk_size") if row.get(name) is not None)
                write(f"  {row['engine']} | {row['mode']} | {shape}{', ' + args if args else ''} | {row['status']}")
                if row["status"] == "OK":
                    for key, label in (("compute", "resident / CPU"), ("e2e", "E2E")):
                        samples = row.get(f"{key}_samples", [])
                        spread = f", range {min(samples):.6f}–{max(samples):.6f}s" if samples else ""
                        write(f"    {label}: {row[f'{key}_s']:.6f}s median, SD {row[f'{key}_std_s']:.6f}s"
                              f" ({row[f'{key}_trials']} trials{spread})")
                    write(f"    {row['mem_type']} Δ {row['mem_mib']:.2f} MiB; "
                          + (f"E2E VRAM Δ {row['e2e_mem_mib']:.2f} MiB; "
                             if row.get("e2e_mem_mib") is not None else "")
                          + f"compile {row['compile_s']:.6f}s"
                          + (f"; {row['binaries']} Triton binaries, {row['spills']} spills"
                             if row.get("binaries") is not None else ""))
                    if row.get("max_err") is not None:
                        write(f"    Maximum absolute reference delta {row['max_err']:.7g}")
                    if row.get("factor_median_s") is not None:
                        write(f"    Per-factor resident median {row['factor_median_s']:.6f}s")
                write(f"    {row.get('notes', '')}")
        write("\nMACD median E2E acceleration versus the fastest measured CPU mode")
        for n in A_WIDTHS:
            for p in A_COUNTS:
                data = [r for r in rows if r.get("track") == "A" and r.get("N") == n and r.get("P") == p
                        and r["status"] == "OK"]
                cpu = min((r for r in data if r["engine"] != "Sandevistan"), key=lambda r: r["e2e_s"])
                for gpu in (r for r in data if r["engine"] == "Sandevistan"):
                    write(f"  N={n}, P={p}, {gpu['mode']}: {cpu['e2e_s'] / gpu['e2e_s']:.3f}× vs {cpu['mode']}")
        write("\nMulti-timeframe baseline / single-loop ratios")
        mtf = {row["mode"]: row for row in rows if row["track"] == "B"}
        for name, baseline in (("closed", "closed-resample-compute-align"), ("live", "live-three-loops")):
            fused, reference = mtf[f"{name}-single-loop"], mtf[baseline]
            write(f"  {name}: {reference['compute_s'] / fused['compute_s']:.3f}× resident speed, "
                  f"{reference['e2e_s'] / fused['e2e_s']:.3f}× E2E speed, "
                  f"{reference['mem_mib'] / fused['mem_mib']:.3f}× resident peak VRAM ratio")
    print(f"Wrote {report_path} and {csv_path} ({len(rows)} cases).")


def _run_cpu(cpu_dir):
    subprocess.run([sys.executable, str(Path(__file__).with_name("_v14_50k_cpu.py")),
                    "--output-dir", str(cpu_dir)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", nargs="+", choices=tuple("ABCD"), default=list("ABCD"))
    parser.add_argument("--gpu-only", action="store_true", help="checkpoint GPU measurements without collation")
    parser.add_argument("--collect-only", action="store_true", help="collate completed GPU and CPU checkpoints")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--cpu-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts")
    args = parser.parse_args()
    if (args.gpu_only or args.collect_only) and args.data_dir is None:
        parser.error("checkpoint modes require --data-dir")
    if args.gpu_only and args.collect_only:
        parser.error("choose one checkpoint mode")
    if not args.gpu_only and set(args.tracks) != set("ABCD"):
        parser.error("select individual tracks with --gpu-only")
    with TemporaryDirectory(prefix="sdv141-50k-") as temporary:
        data_dir = args.data_dir or Path(temporary)
        cpu_dir = args.cpu_dir or data_dir / "cpu"
        data_dir.mkdir(parents=True, exist_ok=True)
        if not args.collect_only:
            gpu_tracks(args.tracks, data_dir)
        if not (args.gpu_only or args.collect_only):
            _run_cpu(cpu_dir)
        if not args.gpu_only:
            _write_artifacts(_collect(data_dir, cpu_dir), args.output_dir)


if __name__ == "__main__":
    main()
