"""Stream synthetic full-market data into distributed dual-A100 acceptance runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

import sandevistan as sdv


_SHAPES = {
    "daily": (1_523, 5_718),
    "5m": (73_104, 5_718),
    "1m": (120_000, 5_718),
    "smoke": (400, 5_718),
}
_DEFAULT_DIMS = {
    "daily": (32, 32, 16),   # Tier 1: P = 16,384
    "5m": (8, 8, 8),         # Tier 2: P = 512 (override with --grid-dims 16,16,8 for 2,048)
    "1m": (8, 8, 8),         # Tier 3: P = 512 (override with --grid-dims 16,8,8 for 1,024)
    "smoke": (2, 2, 2),      # Smoke:  P = 8
}
_FIELDS = ("open", "high", "low", "close", "volume")
_MIB = 1024**2
_MAX_VRAM_MIB = 34_000
_A100_TOTAL_MIB = 40_536.0
# Approximate memory traffic per cell for reversal (5 input reads + intermediate + 2x cs_rank + IC = ~36 B/cell).
_REVERSAL_BYTES_PER_CELL = 36.0


def _prepare_data(directory: Path, shape: tuple[int, int]) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: directory / f"{name}.npy" for name in (*_FIELDS, "fwd_ret")}
    ready = directory / "ready.json"
    if not ready.exists() or json.loads(ready.read_text()) != list(shape) or not all(p.is_file() for p in paths.values()):
        data = {
            name: np.lib.format.open_memmap(path, dtype=np.float32, mode="w+", shape=shape)
            for name, path in paths.items()
        }
        rng = np.random.default_rng(1606)
        t, n = shape
        base = rng.uniform(50, 150, size=n).astype(np.float32)
        for start in range(0, t, 208):
            stop = min(start + 208, t)
            block = (stop - start, n)
            close = base + rng.standard_normal(block, dtype=np.float32) * np.float32(1.2)
            opening = close + rng.standard_normal(block, dtype=np.float32) * np.float32(0.2)
            spread = rng.random(block, dtype=np.float32) + np.float32(0.03)
            data["open"][start:stop] = opening
            data["high"][start:stop] = np.maximum(close, opening) + spread
            data["low"][start:stop] = np.minimum(close, opening) - spread
            data["close"][start:stop] = close
            data["volume"][start:stop] = rng.random(block, dtype=np.float32) * np.float32(1_000_000)
            data["fwd_ret"][start:stop - 1] = close[1:] / close[:-1] - 1
            if start:
                data["fwd_ret"][start - 1] = close[0] / data["close"][start - 1] - 1
        data["fwd_ret"][-1] = np.nan
        for panel in data.values():
            panel.flush()
        ready.write_text(json.dumps(list(shape)), encoding="utf-8")
    return {"inputs": {name: paths[name] for name in _FIELDS}, "fwd_ret": paths["fwd_ret"]}


def reversal(data):
    prior_return = data.close / sdv.delay(data.close, 180) - 1.0
    body = (data.close - data.open) / (data.high - data.low)
    signal = prior_return + sdv.param("tilt") * body
    liquid = sdv.where(sdv.ge(data.volume, sdv.param("min_volume")), signal, float("nan"))
    ranks = sdv.cs_rank(liquid, ties="average")
    eligible = sdv.where(ranks > sdv.param("exclude"), liquid, float("nan"))
    return -sdv.cs_rank(eligible, ties="average")


def _parse_dims(spec: str | None, axis_size: int | None, scenario: str) -> tuple[int, int, int]:
    if spec is not None:
        parts = tuple(int(x.strip()) for x in spec.split(","))
        if len(parts) != 3 or min(parts) < 1:
            raise ValueError("--grid-dims must be three positive integers like 32,32,16")
        return parts
    if axis_size is not None:
        return (axis_size, axis_size, axis_size)
    return _DEFAULT_DIMS[scenario]


def _benchmark(label: str, shape: tuple[int, int], dims: tuple[int, int, int], num_gpus: int,
               directory: Path, micro_batch_size: int | None, baseline_sec: float | None = None,
               *, reuse_params: bool = True) -> dict:
    d0, d1, d2 = dims
    params = {
        "min_volume": np.linspace(40_000, 340_000, d0),
        "tilt": np.linspace(-0.035, 0.035, d1),
        "exclude": np.linspace(0.06, 0.23, d2),
    }
    t, n = shape
    count = d0 * d1 * d2
    print(f"\n{label} | {t:,} bars × {n:,} assets | {count:,} Cartesian combinations ({d0}×{d1}×{d2})"
          f" | parameter reuse {'on' if reuse_params else 'off'}", flush=True)
    began = perf_counter()
    source = _prepare_data(directory / f"{t}x{n}", shape)
    print(f"  Synthetic panel preparation {perf_counter() - began:.3f} s.", flush=True)
    print(f"  Five FP32 inputs {5*t*n*4/_MIB:,.1f} MiB plus {t*n*4/_MIB:,.1f} MiB of return labels per worker.",
          flush=True)

    started = perf_counter()
    result = sdv.cluster_grid_search(
        reversal, params, source, num_gpus=num_gpus, micro_batch_size=micro_batch_size,
        metrics=("ic",), slices={"all": (0, t), "early": (0, t // 2), "late": (t // 2, t)},
        warmup_bars=180, config=sdv.CompileConfig(compute_dtype="float32", reuse_param_subgraphs=reuse_params),
        vram_safety_margin_mb=4096,
    )
    wall = perf_counter() - started
    expected_shape = (d0, d1, d2, 3, 1)
    if result.summary.shape != expected_shape or not np.isfinite(result.summary).all():
        raise RuntimeError(f"Invalid result shape or scores: {result.summary.shape}")
    if result.total_combos != count or sum(worker["combos_done"] for worker in result.worker_stats) != count:
        raise RuntimeError(f"Workers did not complete all {count} combinations")
    if label != "smoke" and count >= num_gpus and any(not worker["combos_done"] for worker in result.worker_stats):
        raise RuntimeError("At least one allocated GPU did not process any combinations")

    total_cells = count * t * n
    compute_sec = max(worker["compute_sec"] for worker in result.worker_stats)
    cells_per_sec_e2e = total_cells / result.elapsed_sec / 1e9
    cells_per_sec_compute = total_cells / compute_sec / 1e9
    est_bw_gbs = (total_cells * _REVERSAL_BYTES_PER_CELL) / compute_sec / 1e9
    peak = max(worker["peak_vram_mb"] for worker in result.worker_stats)
    vram_pct = peak / _A100_TOTAL_MIB * 100.0
    batch_counts = [worker["batches_done"] for worker in result.worker_stats]
    batch_skew = max(batch_counts) - min(batch_counts)

    print(f"  Completed {result.total_combos:,} candidates | cluster elapsed {result.elapsed_sec:.3f} s | "
          f"full call {wall:.3f} s | compute {compute_sec:.3f} s | "
          f"{result.throughput_combos_per_sec:.3f} combinations/s.", flush=True)
    print(f"  Effective cell throughput: {cells_per_sec_e2e:.3f} B cells/s (e2e) | "
          f"{cells_per_sec_compute:.3f} B cells/s (compute) | "
          f"est. aggregate HBM BW {est_bw_gbs:,.1f} GB/s | batch skew {batch_skew}.", flush=True)
    if baseline_sec is not None and baseline_sec > 0:
        print(f"  Cross-gen speedup vs baseline ({baseline_sec:.3f} s): "
              f"{baseline_sec / result.elapsed_sec:.2f}x (e2e) | "
              f"{baseline_sec / compute_sec:.2f}x (compute).", flush=True)
    for worker in result.worker_stats:
        print(f"  Worker {json.dumps(worker, sort_keys=True)}", flush=True)
    if peak > _MAX_VRAM_MIB:
        raise RuntimeError(f"Measured peak {peak:,.2f} MiB exceeds {_MAX_VRAM_MIB:,} MiB")
    print(f"  PASS | peak CUDA allocation {peak:,.2f} MiB ({vram_pct:.2f}% of {_A100_TOTAL_MIB:,.0f} MiB) <= {_MAX_VRAM_MIB:,} MiB.",
          flush=True)
    return {
        "scenario": label,
        "shape": list(shape),
        "combos": count,
        "num_gpus": num_gpus,
        "elapsed_sec": round(result.elapsed_sec, 4),
        "compute_sec": round(compute_sec, 4),
        "combos_per_sec": round(result.throughput_combos_per_sec, 4),
        "billion_cells_per_sec_e2e": round(cells_per_sec_e2e, 4),
        "billion_cells_per_sec_compute": round(cells_per_sec_compute, 4),
        "est_hbm_bw_gbs": round(est_bw_gbs, 1),
        "peak_vram_mb": round(peak, 2),
        "vram_pct_of_40536": round(vram_pct, 2),
        "batch_skew": batch_skew,
        "param_reuse": reuse_params,
        "prefix_cache_hits": sum(worker["prefix_cache_hits"] for worker in result.worker_stats),
        "workers": result.worker_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=_SHAPES, action="append", help="Default runs daily, 5m and 1m.")
    parser.add_argument("--axis-size", type=int, help="Override cubic grid side length for all scenarios.")
    parser.add_argument("--grid-dims", type=str, help="Override 3D grid dimensions as D0,D1,D2 (e.g. 32,32,16).")
    parser.add_argument("--num-gpus", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--baseline-sec", type=float, help="Optional single-GPU reference time for speedup ratio.")
    parser.add_argument("--disable-param-reuse", action="store_true", help="Run the parameter reuse ablation.")
    parser.add_argument("--json-output", type=Path, help="Write the scenario and per-worker measurements as JSON.")
    parser.add_argument("--data-dir", type=Path, help="Reuse the generated read-only NumPy panels for later runs.")
    args = parser.parse_args()
    if args.num_gpus < 1 or (args.axis_size is not None and args.axis_size < 1):
        parser.error("axis size and device count must be positive")
    if torch.cuda.device_count() < args.num_gpus:
        parser.error(f"Requested {args.num_gpus} GPUs, but CUDA sees {torch.cuda.device_count()}")
    print(f"Sandevistan v1.7 native distributed reversal | PyTorch {torch.__version__}", flush=True)
    for index in range(args.num_gpus):
        gpu = torch.cuda.get_device_properties(index)
        print(f"GPU {index} {gpu.name}, sm_{gpu.major}{gpu.minor}, {gpu.multi_processor_count} SMs, "
              f"{gpu.total_memory/_MIB:,.0f} MiB.", flush=True)
    results = []
    with TemporaryDirectory(prefix="sdv-v17-panels-") as temporary:
        directory = args.data_dir or Path(temporary)
        for scenario in args.scenario or ("daily", "5m", "1m"):
            dims = _parse_dims(args.grid_dims, args.axis_size, scenario)
            result = _benchmark(scenario, _SHAPES[scenario], dims, args.num_gpus, directory,
                                args.micro_batch_size, args.baseline_sec if scenario == "daily" else None,
                                reuse_params=not args.disable_param_reuse)
            results.append(result)
    if args.json_output is not None:
        args.json_output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
