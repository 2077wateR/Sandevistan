"""Measure real market resampling and CUDA upload in separate Linux processes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


MIB = 1024**2
GIB = 1024**3
FIELDS = ("open", "high", "low", "close", "volume", "amount")


@dataclass(frozen=True)
class Case:
    freq: str
    session: str
    start: str
    end: str
    days: int
    intraday_minutes: int | None = None


CASES = {
    "daily-322": Case("1d", "calendar", "2023-09-01", "2025-01-01", 322),
    "15m": Case("15m", "cn_a", "2024-01-01", "2024-01-31", 22, 15),
    "60m": Case("60m", "cn_a", "2024-01-01", "2024-01-31", 22, 60),
    "daily-full": Case("1d", "calendar", "2020-01-01", "2026-04-17", 1523),
}


def _memory_value(path: str, key: str) -> int:
    for line in Path(path).read_text().splitlines():
        name, _, value = line.partition(":")
        if name == key:
            return int(value.split()[0]) * 1024
    raise RuntimeError(f"{key} unavailable in {path}")


def _load_once(source: Path, cache_dir: Path, case: Case, cache_hit: bool) -> dict:
    import numpy as np
    import torch

    import sandevistan as sdv

    torch.cuda.init()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    gpu_free_before, gpu_total = torch.cuda.mem_get_info()
    rss_before = _memory_value("/proc/self/status", "VmRSS")
    host_available_before = _memory_value("/proc/meminfo", "MemAvailable")
    started = perf_counter()
    market = sdv.load(
        source, freq=case.freq, session=case.session, fields=FIELDS,
        start_date=case.start, end_date=case.end, cache_dir=cache_dir, device="cuda",
    )
    torch.cuda.synchronize()
    seconds = perf_counter() - started
    rss_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    gpu_peak_allocated = torch.cuda.max_memory_allocated()
    gpu_peak_reserved = torch.cuda.max_memory_reserved()

    polars = sys.modules.get("polars")
    if (polars is None) != cache_hit:
        raise RuntimeError("Polars import state disagrees with the expected cache state")
    if market.device.type != "cuda" or tuple(market.inputs) != FIELDS:
        raise RuntimeError(f"Unexpected device or input fields: {market.device}, {tuple(market.inputs)}")

    calendar_days = market.dates.astype("datetime64[D]")
    offset = market.dates - calendar_days
    unique_days, counts = np.unique(calendar_days, return_counts=True)
    if case.intraday_minutes is None:
        np.testing.assert_array_equal(offset, np.zeros(len(calendar_days), dtype="timedelta64[ns]"))
        per_day = 1
    else:
        width = case.intraday_minutes
        minutes = np.arange(width, 121, width)
        closes = np.concatenate((9 * 60 + 30 + minutes, 13 * 60 + minutes))
        per_day = len(closes)
        np.testing.assert_array_equal(offset, np.tile(closes.astype("timedelta64[m]"), len(unique_days)))
    np.testing.assert_array_equal(counts, np.full(len(unique_days), per_day))
    if market.annual_periods != 252 * per_day:
        raise RuntimeError(f"Unexpected annual periods: {market.annual_periods}")

    return {
        "seconds": seconds, "rss_before": rss_before, "rss_peak": rss_peak,
        "host_available_before": host_available_before,
        "gpu_free_before": gpu_free_before, "gpu_total": gpu_total,
        "gpu_peak_allocated": gpu_peak_allocated, "gpu_peak_reserved": gpu_peak_reserved,
        "gpu_name": torch.cuda.get_device_name(),
        "torch_version": torch.__version__, "torch_cuda": torch.version.cuda,
        "polars_version": None if polars is None else polars.__version__,
        "polars_threads": None if polars is None else polars.thread_pool_size(),
        "dates": unique_days.astype(str).tolist(), "bars": len(market.dates),
        "assets": len(market.codes), "bars_per_day": per_day,
        "annual_periods": market.annual_periods,
    }


def _worker(source: Path, cache_dir: Path, name: str, *, cache_hit: bool = False) -> dict:
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--source", str(source),
        "--worker", name, "--cache-dir", str(cache_dir),
    ]
    if cache_hit:
        cmd.append("--cache-hit")
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(result.stdout)


def _source_files(source: Path) -> dict[date, Path]:
    by_day = {}
    files = sorted(source.rglob("*.parquet"))
    for path in files:
        day = date.fromisoformat(path.stem)
        if day in by_day:
            raise ValueError(f"Duplicate source date {day.isoformat()} in {source}")
        if path.stat().st_size > 0:
            by_day[day] = path
    if not by_day:
        raise ValueError(f"No dated Parquet files under {source}")
    return by_day


def _print_measure(emit, label: str, stats: dict, source_dates: list[str]) -> None:
    if stats["dates"] != source_dates:
        raise RuntimeError(f"{label} output trading dates disagree with dated source files")
    emit(
        f"  {label} | {stats['seconds']:.6f} s | "
        f"process peak RSS {stats['rss_peak'] / MIB:.1f} MiB "
        f"(pre-load {stats['rss_before'] / MIB:.1f} MiB) | "
        f"host available before load {stats['host_available_before'] / MIB:.1f} MiB"
    )
    emit(
        f"  CUDA allocator peak {stats['gpu_peak_allocated'] / MIB:.1f} MiB allocated, "
        f"{stats['gpu_peak_reserved'] / MIB:.1f} MiB reserved | GPU free before load "
        f"{stats['gpu_free_before'] / MIB:.1f} / {stats['gpu_total'] / MIB:.1f} MiB"
    )
    emit(
        f"  CUDA panels {stats['bars']:,} x {stats['assets']:,} "
        f"({stats['bars_per_day']} bars/day, {stats['annual_periods']} annual periods) | "
        f"{stats['gpu_name']}, PyTorch {stats['torch_version']} (CUDA {stats['torch_cuda']})"
    )
    if stats["polars_version"] is None:
        emit("  Cache hit confirmed by a successful load in a fresh process with Polars unimported.")
    else:
        emit(f"  Polars {stats['polars_version']}, {stats['polars_threads']} threads.")


def _run(source: Path, case_names: list[str], output: Path) -> None:
    files = _source_files(source)
    cpu_name = next(
        (line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
         if line.startswith("model name")),
        "unknown CPU",
    )
    host_memory = _memory_value("/proc/meminfo", "MemTotal")
    windows = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as report, TemporaryDirectory(prefix="sdv-v152-bench-") as tmp:
        def emit(line: str = "") -> None:
            print(line, file=report, flush=True)
            print(line, flush=True)

        emit("Sandevistan v1.5.2 native minute resampling benchmark")
        emit(f"Run at {datetime.now().astimezone().isoformat(timespec='seconds')}")
        emit(f"Host {cpu_name}, {len(os.sched_getaffinity(0))} logical CPUs, {host_memory / GIB:.2f} GiB RAM")
        emit(f"Source {source} | {len(files):,} unique dated Parquet files | fields {', '.join(FIELDS)}")
        emit(f"POLARS_MAX_THREADS={os.environ.get('POLARS_MAX_THREADS', '(unset)')}")
        emit("Each timing uses a fresh process and includes sdv.load plus synchronized CUDA transfer.")
        emit("Imports and CUDA initialization are excluded. RSS is the process high-water mark.")
        emit("First loads use empty application caches. The OS page cache is unmanaged.")
        emit("The 15m and 60m cases use the same calendar month across all assets in each daily file.")
        for name in case_names:
            case = CASES[name]
            start, end = date.fromisoformat(case.start), date.fromisoformat(case.end)
            selected = sorted((day, path) for day, path in files.items() if start <= day <= end)
            if len(selected) != case.days:
                raise ValueError(f"{name} expected {case.days} daily files, found {len(selected)}")
            dates = [day.isoformat() for day, _ in selected]
            paths = [path for _, path in selected]
            windows[name] = paths
            size = sum(path.stat().st_size for path in paths)
            emit()
            emit(f"{name} | freq={case.freq}, session={case.session} | inclusive {case.start} .. {case.end}")
            emit(f"  Source {len(paths):,} days/files, {dates[0]} .. {dates[-1]}, {size / GIB:.3f} GiB on disk")
            cache_dir = Path(tmp) / name
            try:
                first = _worker(source, cache_dir, name)
                _print_measure(emit, "First load", first, dates)
                if name == "daily-322":
                    hit = _worker(source, cache_dir, name, cache_hit=True)
                    _print_measure(emit, "Second load, mmap cache", hit, dates)
                    emit(f"  First load / cache hit {first['seconds'] / hit['seconds']:.2f}x")
            except subprocess.CalledProcessError as exc:
                emit(f"  FAILED | loader subprocess exit status {exc.returncode}")
                raise
            emit("  PASS | synchronized CUDA load completed without OOM.")

        # Count using a zero-column scan after the timed runs to keep this metadata
        # read from warming the source footer pages before each first load.
        import polars as pl

        emit()
        emit("Exact source row counts from Parquet metadata")
        for name, paths in windows.items():
            rows = pl.scan_parquet(paths, glob=False).select(pl.len()).collect().item()
            emit(f"  {name:<11} {rows:>15,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/v1.5.2_bench_report.txt"))
    parser.add_argument("--case", choices=CASES, action="append", help="Run only this case; repeat to select several.")
    parser.add_argument("--worker", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--cache-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--cache-hit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    source = args.source.resolve()
    if args.worker is not None:
        print(json.dumps(_load_once(source, args.cache_dir, CASES[args.worker], args.cache_hit)))
        return
    _run(source, list(dict.fromkeys(args.case or CASES)), args.output)


if __name__ == "__main__":
    main()
