"""Three-engine Alpha101 and MACD IC benchmark with reproducible timing boundaries.

Run from the repository root with ``PYTHONPATH=. python tests/bench_v12_tri_engine.py``.
Use ``--smoke --output-dir /tmp/sandevistan-tri-smoke`` to check the adapters first.
The report gives package installation commands when optional CPU engines are absent.
"""

import argparse
import csv
import ctypes
import gc
import importlib.util
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median, pstdev
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


MIB = 1024**2
HOST_RESERVE = 768 * MIB
ALPHA_SHAPES = ((1000, 2048), (2000, 4096))
GRID_SHAPES = ((2000, 1024), (2000, 4096))
GRID_COUNTS = (16, 64, 256, 512)
SELECTED = tuple(f"alpha{i:03d}" for i in (1, 2, 6, 12, 21, 32, 41, 54, 84, 101))
FIELDS = ("track", "engine", "mode", "T", "N", "P", "compile_s", "compute_s",
          "e2e_s", "mem_mib", "mem_type", "spills", "max_err", "status")
VBT_INSTALL = 'python -m pip install vectorbt==0.28.1 "plotly<6" "pandas<3" "numpy<2.3" "numba<0.62" TA-Lib'
KUN_INSTALL = "python -m pip install KunQuant==0.1.12 numba"


def _cpu_topology():
    online = sorted(os.sched_getaffinity(0))
    machines = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True)
    physical, available = set(), {}
    for line in machines.splitlines():
        if not line or line.startswith("#"):
            continue
        cpu, core, socket = map(int, line.split(","))
        physical.add((socket, core))
        if cpu in online:
            available.setdefault((socket, core), cpu)
    if not available:
        raise RuntimeError("lscpu reported no physical cores in the process affinity")
    return len(physical), len(online), sorted(available.values())


def _cpu_name():
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def _meminfo():
    return {key.rstrip(":"): int(value) * 1024
            for key, value, *rest in map(str.split, Path("/proc/meminfo").read_text().splitlines())}


def _host_budget():
    available = _meminfo()["MemAvailable"]
    root = Path("/sys/fs/cgroup")
    for row in Path("/proc/self/cgroup").read_text().splitlines():
        if not row.startswith("0::"):
            continue
        group = root / row.partition("::")[2].lstrip("/")
        for directory in (group, *group.parents):
            if directory != root and root not in directory.parents:
                break
            limit = directory / "memory.max"
            if limit.exists() and (maximum := limit.read_text().strip()) != "max":
                available = min(available, int(maximum) - int((directory / "memory.current").read_text()))
    return max(0, available - HOST_RESERVE)


def _process_memory():
    names = {"VmSize", "VmHWM", "VmRSS"}
    return {key.rstrip(":"): int(value) * 1024
            for key, value, *_ in (line.split() for line in Path("/proc/self/status").read_text().splitlines()
                                  if line.partition(":")[0] in names)}


def _limit_address_space(headroom):
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = _process_memory()["VmSize"] + headroom
    limits = [bound for bound in (soft, hard) if bound != resource.RLIM_INFINITY]
    resource.setrlimit(resource.RLIMIT_AS, (min([cap, *limits]), hard))


def _installed(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "unavailable"


def _stats(samples):
    return f"median {median(samples):.6f} s, SD {pstdev(samples):.6f} s, range {min(samples):.6f}–{max(samples):.6f} s"


class Report:
    def __init__(self, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        self.text = (output_dir / "v1.2_tri_bench_report.txt").open("w", encoding="utf-8")
        self.csv = (output_dir / "v1.2_tri_bench_summary.csv").open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.csv, FIELDS, extrasaction="ignore")
        self.writer.writeheader()

    def line(self, text=""):
        print(text, flush=True)
        print(text, file=self.text, flush=True)

    def record(self, row):
        self.writer.writerow(row)
        self.csv.flush()
        label = f"  {row['engine']:<13} {row['mode']:<17} {row['status']}"
        if row["status"] in ("OK", "PARTIAL"):
            parts = [f"{name} {row[key]:.6f} s" for key, name in
                     (("compile_s", "compile"), ("cold_s", "cold"), ("compute_s", "compute"), ("e2e_s", "E2E"))
                     if row.get(key) is not None]
            if row.get("mem_mib") is not None:
                parts.append(f"{row['mem_type']} Δ {row['mem_mib']:.2f} MiB")
            if row.get("binary_count") is not None:
                parts.append(f"{row['binary_count']} Triton binaries")
            if row.get("spills") is not None:
                parts.append(f"{row['spills']} spills")
            self.line(label + " | " + " | ".join(parts))
            if row.get("compute_samples"):
                self.line("    compute " + _stats(row["compute_samples"]))
            if row.get("e2e_samples") and row["mem_type"] == "VRAM":
                self.line("    E2E     " + _stats(row["e2e_samples"]))
        else:
            self.line(label)
        if row.get("notes"):
            self.line(f"    {row['notes']}")

    def close(self):
        self.text.close()
        self.csv.close()


def _cpu_worker(case, output):
    # The parent sets thread-related environment variables before this process
    # imports any native libraries and assigns one logical CPU per physical core.
    os.sched_setaffinity(0, case["cpus"])
    import numpy as np
    from _v12_tri_common import alpha_panel, configure_numba, first_ic_row, macd_panel, macd_params, summarize_ic

    engine, track = case["engine"], case["track"]
    t, n, p = case["T"], case["N"], case["P"]
    cores = len(case["cpus"])
    if track == "A":
        from _v12_tri_kunquant import prepare_alpha

        panel = alpha_panel(t, n)
        _limit_address_space(_host_budget())
        work, compile_s, notes = prepare_alpha(panel, cores=cores)
        del panel
    else:
        close, future = macd_panel(t, n)
        params = macd_params(p)
        configure_numba(cores)
        if engine == "VectorBT":
            from _v12_tri_vectorbt import grid_workspace_bytes, prepare_grid

            mode, backend = case["mode"].split("-", 1)
            need = grid_workspace_bytes(t, n, params, cores=cores, backend=backend, mode=mode)
            headroom = _host_budget()
            if mode == "wide" and need > headroom:
                return {"status": "SKIPPED_PREFLIGHT",
                        "notes": f"Estimated workspace {need / MIB:.0f} MiB exceeds guarded host headroom {headroom / MIB:.0f} MiB."}
            work, compile_s, notes = prepare_grid(close, future, params, cores=cores,
                                                   backend=backend, mode=mode)
            # JIT imports and thread stacks reserve address space before any full-size workspace exists.
            _limit_address_space(_host_budget())
            notes += " The workspace guard is applied after JIT preparation, with two glibc malloc arenas."
        else:
            from _v12_tri_kunquant import prepare_grid

            _limit_address_space(_host_budget())
            work, compile_s, notes = prepare_grid(close, future, params, cores=cores)

    def run():
        result = work()
        if track == "B":
            # GPU grid_search produces the daily series and all-period stats.
            summary = summarize_ic(result, first_ic_row(params))
            return result, summary
        return result

    run()
    gc.collect()
    libc = ctypes.CDLL(None)
    if hasattr(libc, "malloc_trim"):
        libc.malloc_trim(0)
    Path("/proc/self/clear_refs").write_text("5\n")
    rss_start = _process_memory()["VmRSS"]
    samples, target = [], 5
    result = None
    while len(samples) < target:
        del result
        start = perf_counter()
        result = run()
        samples.append(perf_counter() - start)
        if len(samples) == 1 and samples[0] > 5.0:
            target = 3
    peak = _process_memory()["VmHWM"]
    status = "OK"
    if track == "A":
        if any(array.shape != (t, n) for array in result.values()):
            raise ValueError("KunQuant returned a panel that does not match T,N")
        if len(result) != 101:
            status = "PARTIAL"
        notes += f" Returned {len(result)}/101 factors."
        np.savez(output, **{name: result[name] for name in SELECTED if name in result})
    else:
        daily, summary = result
        if daily.shape != (p, t):
            raise ValueError("CPU grid returned an invalid IC shape")
        np.savez(output, daily=daily, summary=summary)
    notes += f" Timed RSS baseline {rss_start / MIB:.2f} MiB, high-water {peak / MIB:.2f} MiB."
    return {"status": status, "compile_s": compile_s, "compute_s": median(samples), "e2e_s": median(samples),
            "compute_samples": samples, "mem_mib": max(0, peak - rss_start) / MIB, "notes": notes}


def _run_worker(case_file, result_file, array_file):
    try:
        result = _cpu_worker(json.loads(Path(case_file).read_text()), array_file)
    except MemoryError as error:
        result = {"status": "OOM", "notes": str(error) or type(error).__name__}
    Path(result_file).write_text(json.dumps(result))


def _cpu_case(track, engine, mode, t, n, p, cpus, directory):
    from numpy import load

    form = {"track": track, "engine": engine, "mode": mode, "T": t, "N": n, "P": p,
            "mem_type": "RSS", "cpus": cpus}
    required = "vectorbt" if engine == "VectorBT" else "KunQuant"
    if importlib.util.find_spec(required) is None:
        command = VBT_INSTALL if engine == "VectorBT" else KUN_INSTALL
        return form | {"status": "SKIPPED_DEPENDENCY", "notes": command}, {}
    if track == "B" and importlib.util.find_spec("numba") is None:
        return form | {"status": "SKIPPED_DEPENDENCY", "notes": "python -m pip install numba"}, {}
    if mode.endswith("-talib") and importlib.util.find_spec("talib") is None:
        return form | {"status": "SKIPPED_DEPENDENCY", "notes": "python -m pip install TA-Lib"}, {}
    case_path, result_path, array_path = (directory / name for name in ("case.json", "result.json", "output.npz"))
    result_path.unlink(missing_ok=True)
    array_path.unlink(missing_ok=True)
    case_path.write_text(json.dumps(form))
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[name] = str(len(cpus))
    if engine == "VectorBT" or (track == "A" and n == ALPHA_SHAPES[-1][1]):
        env["MALLOC_ARENA_MAX"] = "2"
    completed = subprocess.run([sys.executable, __file__, "--cpu-worker", str(case_path), str(result_path), str(array_path)],
                               env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip()
        oom = any(marker in detail for marker in ("Unable to allocate", "std::bad_alloc", "Cannot allocate memory"))
        return form | {"status": "OOM" if oom else "ERROR",
                       "notes": f"Child exited {completed.returncode}. {detail[-1800:]}"}, {}
    row = form | json.loads(result_path.read_text())
    if array_path.exists():
        with load(array_path) as stored:
            return row, {name: stored[name] for name in stored.files}
    return row, {}


def _compare(actual, ref):
    import numpy as np

    a, b = np.asarray(actual), np.asarray(ref)
    if a.shape != b.shape:
        raise ValueError(f"Different comparison shapes: {a.shape} and {b.shape}")
    av, bv = np.isfinite(a), np.isfinite(b)
    pair = av & bv
    diff = np.abs(a[pair].astype(np.float64) - b[pair])
    count = int(pair.sum())
    return (float(diff.max()) if count else None, float(diff.mean()) if count else None,
            count, int((av != bv).sum()))


def _ratio(report, gpu, cpu):
    if not gpu.get("e2e_s") or not cpu.get("e2e_s"):
        return
    speed = cpu["e2e_s"] / gpu["e2e_s"]
    peak = gpu.get("mem_mib")
    memory = f", RSS / VRAM {cpu['mem_mib'] / peak:.2f}×" if peak and cpu.get("mem_mib") is not None else ""
    report.line(f"    {gpu['mode']} vs {cpu['engine']} {cpu['mode']}: E2E {speed:.2f}×{memory}")


def _alpha_agreement(report, gpu_pair, kun_output):
    import numpy as np

    row, output = gpu_pair
    maxima = []
    for name in SELECTED:
        if name not in kun_output or name not in output:
            continue
        maximum, mean, count, mask_diff = _compare(output[name], kun_output[name])
        if maximum is not None:
            maxima.append(maximum)
        label = f"max {maximum:.6g}, mean {mean:.6g}" if count else "no common finite samples"
        report.line(f"    {row['mode']:<16} {name}: {label}, common {count}, finite-mask differences {mask_diff}, "
                    f"infinities GPU/KunQuant {np.isinf(output[name]).sum()}/{np.isinf(kun_output[name]).sum()}")
        if name == "alpha001" and count:
            adjusted, _, _, _ = _compare(output[name], kun_output[name].astype(np.float64) - 0.5)
            report.line(f"      alpha001 subtracting the omitted KunQuant rank offset 0.5: max {adjusted:.6g}.")
    if maxima:
        row["max_err"] = max(maxima)


def _alpha(report, args, cpus, directory):
    from _v12_tri_common import alpha_panel

    if args.gpu:
        from _v12_tri_cuda import run_alpha

    report.line("\nA. WorldQuant Alpha101")
    report.line("  Stats cover complete hot sweeps; E2E transfers all 101 outputs. Alpha errors use overlapping finite cells, with mask differences shown.")
    report.line("  Spot checks preserve each engine's formulas. In particular, official KunQuant may round fractional windows, use shares ADV,")
    report.line("  replace undefined terms or use a different time-rank scale. Rows with differing conventions are diagnostic, not parity claims.")
    for t, n in (((320, 128),) if args.smoke else ALPHA_SHAPES):
        if args.assets and n not in args.assets:
            continue
        report.line(f"\n[T,N]=[{t},{n}], 101 factors")
        kun, kun_output = (None, {})
        if args.kunquant:
            kun, kun_output = _cpu_case("A", "KunQuant", "aot", t, n, 101, cpus, directory)
            report.record(kun)
        if args.gpu:
            panel = alpha_panel(t, n)
            results = run_alpha(panel, repeats=5, selected=SELECTED)
            for row, output in results:
                row.update(track="A", engine="Sandevistan", T=t, N=n, P=101, mem_type="VRAM")
                if kun_output:
                    _alpha_agreement(report, (row, output), kun_output)
                report.record(row)
                if kun:
                    _ratio(report, row, kun)
            if len(results) == 2:
                a, b = results[0][1], results[1][1]
                differences = [_compare(a[name], b[name]) for name in SELECTED if name in a and name in b]
                maxima = [item[0] for item in differences if item[0] is not None]
                if maxima:
                    report.line(f"    GPU sequential vs CSE over spot checks: max {max(maxima):.6g}, "
                                f"{sum(item[3] for item in differences)} finite-mask differences.")



def _grid(report, args, cpus, directory):
    from _v12_tri_common import macd_panel, macd_params

    if args.gpu:
        from _v12_tri_cuda import run_grid

    report.line("\nB. MACD histogram plus daily pairwise-finite Pearson IC")
    report.line("  Aligned triplets; summaries use the maximum grid warm-up; reference is VectorBT with TA-Lib FP64 MACD.")
    report.line("  Native VectorBT recursive EMA and SMA-seeded TA-Lib can differ near warm-up. Errors cover every common finite daily IC.")
    shapes = ((128, 32),) if args.smoke else GRID_SHAPES
    counts = (4,) if args.smoke else GRID_COUNTS
    for t, n in shapes:
        if args.assets and n not in args.assets:
            continue
        close, future = macd_panel(t, n)
        for p in counts:
            if args.params and p not in args.params:
                continue
            report.line(f"\n[T,N]=[{t},{n}], P={p}")
            candidates = []
            if args.vectorbt:
                for mode in ("wide-numba", "wide-talib", "stream-numba", "stream-talib"):
                    info, values = _cpu_case("B", "VectorBT", mode, t, n, p, cpus, directory)
                    candidates.append((info, values))
            if args.kunquant:
                info, values = _cpu_case("B", "KunQuant", "aot", t, n, p, cpus, directory)
                candidates.append((info, values))
            reference = next((values["daily"] for mode in ("stream-talib", "wide-talib")
                              for row, values in candidates if row["mode"] == mode and "daily" in values), None)
            gpu_rows = []
            if args.gpu:
                for dtype in ("float64", "float32"):
                    row, values = run_grid(close, future, macd_params(p), dtype=dtype, repeats=5)
                    row.update(track="B", engine="Sandevistan", T=t, N=n, P=p, mem_type="VRAM")
                    candidates.append((row, {"daily": values} if values is not None else {}))
                    gpu_rows.append(row)
            for row, values in candidates:
                if reference is not None and "daily" in values:
                    maximum, _, count, mismatch = _compare(values["daily"], reference)
                    row["max_err"] = maximum
                    row["notes"] = row.get("notes", "") + (
                        f" TA-Lib IC max abs error {maximum:.6g}; {count} common finite, {mismatch} finite-mask differences."
                        if maximum is not None else f" No common finite IC; {mismatch} finite-mask differences."
                    )
                report.record(row)
            for gpu_row in gpu_rows:
                for cpu_row, _ in candidates:
                    if cpu_row["engine"] != "Sandevistan":
                        _ratio(report, gpu_row, cpu_row)


def _hardware(report, cpus, physical, logical, gpu):
    import numpy as np

    report.line("Sandevistan v1.2 | Three-engine benchmark")
    report.line(f"CPU {_cpu_name()} | {physical} physical cores, {logical} allowed logical CPUs; {len(cpus)} physical worker cores")
    report.line(f"Worker logical CPU representatives: {','.join(map(str, cpus))}")
    report.line(f"RAM {_meminfo()['MemTotal'] / MIB:.0f} MiB | {platform.platform()} | Python {platform.python_version()}")
    if gpu:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable. Use --engines kunquant vectorbt for CPU tracks.")
        device = torch.cuda.get_device_properties(0)
        report.line(f"GPU {device.name} | VRAM {device.total_memory / MIB:.0f} MiB | CUDA {torch.version.cuda}")
    report.line(f"Sandevistan source {Path(__file__).resolve().parents[1]} | NumPy {np.__version__}")
    report.line(" | ".join(f"{display} {_installed(package)}" for display, package in
                           (("PyTorch", "torch"), ("Triton", "triton"), ("VectorBT", "vectorbt"), ("Numba", "numba"),
                            ("TA-Lib", "TA-Lib"), ("KunQuant", "KunQuant"))))
    report.line("Protocol: 1+ warmup, 5 measured trials (3 if the first CPU trial takes >5 s); median, population SD and range.")
    report.line("  CPU E2E starts and ends on host. GPU-only starts on device; GPU E2E includes H2D, computation, D2H.")
    report.line("  Host inputs are prepared outside timing. RSS is a child-process high-water increase after warmup and allocator trim.")
    report.line(f"  Host memory guard retains {HOST_RESERVE / MIB:.0f} MiB of headroom. VRAM measures allocator peak above live GPU inputs.")
    report.line("  RSS / VRAM compares increments in different memory pools. Transfer and scheduling differences are included only in E2E.")
    report.line("  Inputs are seeded synthetic panels (NumPy PCG64: Alpha101 12002, MACD 12001). MACD labels are next-day close returns.")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--cpu-worker":
        _run_worker(*sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("a", "b", "all"), default="all")
    parser.add_argument("--engines", nargs="+", choices=("gpu", "kunquant", "vectorbt"),
                        default=("gpu", "kunquant", "vectorbt"))
    parser.add_argument("--assets", type=int, nargs="+", help="filter panel widths")
    parser.add_argument("--params", type=int, nargs="+", help="filter B parameter counts")
    parser.add_argument("--smoke", action="store_true", help="check adapter wiring on small data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts")
    args = parser.parse_args()
    args.gpu, args.kunquant, args.vectorbt = (engine in args.engines for engine in ("gpu", "kunquant", "vectorbt"))
    physical, logical, cpus = _cpu_topology()
    report = Report(args.output_dir)
    try:
        _hardware(report, cpus, physical, logical, args.gpu)
        with TemporaryDirectory(prefix="sdv-tri-") as tmp:
            if args.track in ("a", "all"):
                _alpha(report, args, cpus, Path(tmp))
            if args.track in ("b", "all"):
                _grid(report, args, cpus, Path(tmp))
    finally:
        report.close()


if __name__ == "__main__":
    main()
