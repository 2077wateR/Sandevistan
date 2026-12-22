"""Unified cross-GPU dual-card benchmark suite (T1 + G1..G5 + M1..M3).

Covers both synthetic hardware-scaling baselines (D1..D3) and frozen real A-share
datasets (D4 daily 2020-2026, D5 5-minute 2025) across Grid Search (G1..G5) and
Multi-Factor Evaluation (M1..M3), with per-phase timing breakdowns, 1-GPU vs 2-GPU
scaling efficiency, physical VRAM tracking, and FP64 vs FP32 selection agreement.

Also includes `--compare <summary1.json> <summary2.json> ...` to synthesize a
cross-GPU Markdown comparison table from multiple machine runs.
"""

from __future__ import annotations

from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import triton

import sandevistan as sdv
from sandevistan._device_model import device_profile
from sandevistan.cluster import LazyParamChunker, _load_device_data, _mapping_manifest, _summary
from sandevistan.partition import _partition
from sandevistan.runtime import _grid_peak_planes
from benchmarks.bench_v18_multi_factor_cse import _SCENARIOS, _factors
from benchmarks.bench_v19_adaptive_multi_gpu import (
    SMOKE_SHAPES,
    _compare,
    _physical_evidence,
    _single_data,
    _single_grid,
    _stats,
    _tune,
    sample_vram,
)
from benchmarks.export_real_bench_datasets import (
    ALL_INPUT_FIELDS,
    DEFAULT_OUT as DEFAULT_REAL_DIR,
    load_real_dataset,
)
from benchmarks.stress.run_all_stress import ROOT, source_manifest
from benchmarks.stress.run_factor_zoo import libraries, market_zoo
from benchmarks.stress.run_grid_endurance import FULL_SHAPES, market_source, write_json
from benchmarks.stress.strategies_grid import STRATEGIES


STEM = "dual_gpu_matrix"
MIB = 1024**2
GIB = 1024**3
HIGH_VRAM_THRESHOLD_GIB = 16.0
ALL_GROUPS = ("T1", "G1", "G2", "G3", "G4", "G5", "M1", "M2", "M3")
STRAT_BY_KEY = {strategy.key: strategy for strategy in STRATEGIES}
PV_FIELDS = set(ALL_INPUT_FIELDS)
ALPHA158_FIELDS = ("open", "high", "low", "close", "volume", "vwap")


def _clean_float(value: float | None) -> float | None:
    if value is None:
        return None
    val = float(value)
    return val if math.isfinite(val) else None


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return _clean_float(float(obj))
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _rank_1d(values: np.ndarray) -> np.ndarray:
    """Average-tie ranks for 1D finite float64 array (pure NumPy, no SciPy needed)."""
    n = values.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman_corr(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.size < 2:
        return None
    rl, rr = _rank_1d(left), _rank_1d(right)
    dl, dr = rl - rl.mean(), rr - rr.mean()
    denom = float(np.sqrt(np.dot(dl, dl) * np.dot(dr, dr)))
    if denom <= 0.0:
        return None
    return float(np.dot(dl, dr) / denom)


def _selection_quality(reference: np.ndarray, observed: np.ndarray, metrics: tuple[str, ...]) -> dict:
    """Compare FP64 reference vs FP32 observed scores for errors, rank correlation, and Top-K overlap."""
    ref = np.asarray(reference, dtype=np.float64)
    obs = np.asarray(observed, dtype=np.float64)
    per_metric = {}
    for index, metric in enumerate(metrics):
        # Take the first slice ("all") along the second-to-last axis if shape is (..., slices, metrics).
        if ref.ndim >= 2:
            r_vec = ref[..., 0, index].reshape(-1)
            o_vec = obs[..., 0, index].reshape(-1)
        else:
            r_vec = ref.reshape(-1)
            o_vec = obs.reshape(-1)
        valid_r = np.isfinite(r_vec)
        valid_o = np.isfinite(o_vec)
        overlap = valid_r & valid_o
        mismatches = int(np.count_nonzero(valid_r != valid_o))
        common_count = int(np.count_nonzero(overlap))
        r_ok = r_vec[overlap]
        o_ok = o_vec[overlap]
        diffs = np.abs(r_ok - o_ok)
        max_abs = float(diffs.max()) if diffs.size else 0.0
        p99_abs = float(np.percentile(diffs, 99)) if diffs.size else 0.0
        mean_abs = float(diffs.mean()) if diffs.size else 0.0
        spearman = _spearman_corr(r_ok, o_ok) if common_count >= 2 else None

        top_overlap = {}
        top1_gap = None
        if common_count >= 1:
            # Rank by highest score (for IC/RankIC/Sharpe/TopK).
            r_order = np.argsort(-r_ok, kind="mergesort")
            o_order = np.argsort(-o_ok, kind="mergesort")
            for k in (10, 20, 50):
                kk = min(k, common_count)
                if kk >= 1:
                    shared = len(set(r_order[:kk].tolist()) & set(o_order[:kk].tolist()))
                    top_overlap[f"top{k}"] = round(shared / kk, 4)
            top1_gap = float(r_ok[r_order[0]] - r_ok[o_order[0]])

        per_metric[metric] = {
            "total_candidates": int(r_vec.size),
            "common_finite": common_count,
            "finite_mask_mismatches": mismatches,
            "max_abs_error": _clean_float(max_abs),
            "p99_abs_error": _clean_float(p99_abs),
            "mean_abs_error": _clean_float(mean_abs),
            "spearman_rank_corr": _clean_float(spearman),
            "top_k_overlap": top_overlap,
            "top1_ref_score_gap": _clean_float(top1_gap),
        }
    return per_metric


def _enrich_stats(stats: dict, *, single_sec: float | None = None,
                  single_compute_sec: float | None = None) -> dict:
    workers = stats.get("worker_stats") or []
    load_max = max((float(w.get("load_sec", 0.0)) for w in workers), default=0.0)
    compute_max = max((float(w.get("compute_sec", 0.0)) for w in workers), default=0.0)
    peak_phys = max((int(dev["peak_mib"]) for dev in (stats.get("physical_vram") or {}).values()), default=0)
    peak_alloc = max((float(w.get("peak_vram_mb", 0.0)) for w in workers), default=0.0)
    oom_total = sum(int(w.get("oom_retries", 0)) for w in workers)
    spills_total = sum(sum(int(v) for v in (w.get("kernel_spills") or {}).values()) for w in workers)
    stage_totals = sum(int(w.get("stages_total", 0)) for w in workers)
    stage_skipped = sum(int(w.get("stages_skipped", 0)) for w in workers)
    cache_peak = max((float(w.get("factor_cache_peak_mb", 0.0)) for w in workers), default=0.0)

    out = dict(stats)
    out["load_sec_max"] = round(load_max, 4)
    out["compute_sec_max"] = round(compute_max, 4)
    out["peak_physical_vram_mib"] = peak_phys
    out["peak_allocated_vram_mib"] = round(peak_alloc, 2)
    out["oom_retries_total"] = oom_total
    out["kernel_spills_total"] = spills_total
    out["stage_skip_ratio_agg"] = round(stage_skipped / stage_totals, 4) if stage_totals else None
    out["factor_cache_peak_mib"] = round(cache_peak, 2) if cache_peak else None
    if single_sec is not None and single_sec > 0:
        out["speedup_vs_single_e2e"] = round(single_sec / max(stats["seconds"], 1e-9), 4)
        out["speedup_vs_single_dispatch"] = round(single_sec / max(stats["dispatch_sec"], 1e-9), 4)
    if single_compute_sec is not None and compute_max > 0:
        out["speedup_vs_single_compute"] = round(single_compute_sec / compute_max, 4)
    return out


def _pure_pv_factors(families: tuple[str, ...] = ("alpha101", "alpha158", "alpha191")) -> dict:
    """Return all factors from the selected libraries that only require price-volume + derived fields."""
    dummy = {key: torch.ones((8, 4), dtype=torch.float32) for key in PV_FIELDS}

    class _Probe(dict):
        def __getitem__(self, key):
            if key not in self:
                raise KeyError(key)
            return super().__getitem__(key)

    selected = {}
    for family, registry, _, _ in libraries(families):
        for name, builder in registry.items():
            try:
                builder(_Probe(dummy))
            except KeyError:
                continue
            selected[f"{family}.{name}"] = builder
    return selected


def _factor_memory_audit(factors, source, shape, cuda_bytes):
    panel_bytes = math.prod(shape) * 4
    inputs = {name: torch.empty((8, 4)) for name in source["inputs"]}
    peaks = {
        name: _grid_peak_planes(_partition(builder(inputs)), shape[1], batch_planes=1, static_planes=1)
        for name, builder in factors.items()
    }
    largest = max(peaks, key=peaks.get)
    peak_bytes = (peaks[largest] + len(inputs) + 1) * panel_bytes
    return {
        "peak_factor": largest,
        "peak_live_planes": peaks[largest],
        "graph_and_inputs_mib": round(peak_bytes / MIB, 2),
        "device_total_mib": round(cuda_bytes / MIB, 2),
        "graph_exceeds_device": peak_bytes > cuda_bytes,
    }


def _smoke_trim_factors(factors: dict, per_family: int = 6) -> dict:
    counts: dict[str, int] = {}
    out = {}
    for name, builder in factors.items():
        fam = name.split(".", 1)[0]
        if counts.get(fam, 0) < per_family:
            out[name] = builder
            counts[fam] = counts.get(fam, 0) + 1
    return out


@contextmanager
def _real_source_context(real_dir: Path, dataset_name: str, *, fields: tuple[str, ...] | None,
                         include_mask: bool, smoke: bool, smoke_shape: tuple[int, int], verify: bool):
    """Yield `(source_dict, shape, manifest)` for a frozen real A-share dataset, slicing if smoke."""
    folder = real_dir / dataset_name
    source, manifest = load_real_dataset(folder, fields=fields, include_tradable_mask=include_mask, verify=verify)
    full_shape = tuple(int(x) for x in manifest["shape"])
    if not smoke:
        yield source, full_shape, manifest
        return

    rows = min(full_shape[0], smoke_shape[0])
    cols = min(full_shape[1], smoke_shape[1])
    # Pick the tail rows (most recent bars with maximum active listed stocks) and first `cols` stocks
    # that have high valid close coverage so real-market smoke checks have meaningful finite metrics.
    close_mm = np.load(folder / "close.npy", mmap_mode="r")
    tail = np.asarray(close_mm[-rows:], dtype=np.float32)
    valid_counts = np.count_nonzero(np.isfinite(tail), axis=0)
    col_idx = np.argsort(-valid_counts, kind="mergesort")[:cols]
    col_idx.sort()
    del tail, close_mm

    with TemporaryDirectory(prefix=f"sdv-real-smoke-{dataset_name}-") as tmp:
        tmp_path = Path(tmp)
        sliced_inputs = {}
        for key, path in source["inputs"].items():
            arr = np.load(path, mmap_mode="r")
            sub = np.ascontiguousarray(arr[-rows:, col_idx])
            out = tmp_path / f"{key}.npy"
            np.save(out, sub, allow_pickle=False)
            sliced_inputs[key] = out
        fwd = np.ascontiguousarray(np.load(source["fwd_ret"], mmap_mode="r")[-rows:, col_idx])
        fwd_path = tmp_path / "fwd_ret.npy"
        np.save(fwd_path, fwd, allow_pickle=False)
        sliced_source = {
            "inputs": sliced_inputs,
            "fwd_ret": fwd_path,
            "annual_periods": source["annual_periods"],
        }
        if "tradable_mask" in source:
            mask = np.ascontiguousarray(np.load(source["tradable_mask"], mmap_mode="r")[-rows:, col_idx])
            mask_path = tmp_path / "tradable_mask.npy"
            np.save(mask_path, mask, allow_pickle=False)
            sliced_source["tradable_mask"] = mask_path
        yield sliced_source, (rows, cols), manifest


def _grid_cluster_run(args, strategy, source, axes, shape, *, dtype: str, scheduling: str):
    with sample_vram() as samples:
        result = sdv.cluster_grid_search(
            strategy.builder,
            axes,
            source,
            metrics=strategy.metrics,
            num_gpus=args.gpus,
            config=sdv.CompileConfig(compute_dtype=dtype),
            portfolio_config=strategy.portfolio(shape[1]),
            fuse_online_ic=strategy.online or strategy.key == "S15a",
            scheduling=scheduling,
            placement="local",
            record_kernel_spills=True,
        )
        sleep(0.4)
    physical = _physical_evidence(samples, result.worker_stats)
    return result, _stats(result, physical)


def _run_grid_task(
    args,
    strategy,
    source,
    shape: tuple[int, int],
    *,
    dataset_label: str,
    compare_static: bool = False,
    run_fp32: bool = False,
    run_single: bool = True,
    axes_override: dict | None = None,
) -> dict:
    raw_axes = axes_override if axes_override is not None else strategy.axes
    axes = {name: values[:2] if args.smoke else values for name, values in raw_axes.items()}
    single_time = single_compute_sec = None
    reference64 = None
    if run_single:
        reference64, single_time, single_compute_sec = _single_grid(
            strategy, source, axes, shape, "float64", include_compute_time=True,
        )

    row: dict = {
        "kind": "grid",
        "dataset": dataset_label,
        "strategy": strategy.key,
        "label": strategy.label,
        "shape": list(shape),
        "metrics": list(strategy.metrics),
        "combos": int(np.prod([len(v) for v in axes.values()], dtype=np.int64)),
        "single_fp64_sec": round(single_time, 4) if single_time is not None else None,
        "runs": {},
    }

    policies = ("static", "guided") if compare_static else ("guided",)
    guided64_result = None
    for policy in policies:
        result, stats = _grid_cluster_run(args, strategy, source, axes, shape, dtype="float64", scheduling=policy)
        if policy == "guided":
            guided64_result = result
        if reference64 is not None:
            cross_arch = len({w["arch"] for w in result.worker_stats} | {device_profile(0).arch}) > 1
            checks = _compare(reference64, result.summary, strategy.metrics, cross_arch=cross_arch)
            stats["comparison_vs_single"] = checks
            stats["pass"] &= all(item["pass"] for item in checks.values())
        row["runs"][f"fp64_{policy}"] = _enrich_stats(
            stats, single_sec=single_time, single_compute_sec=single_compute_sec,
        )

    if compare_static:
        st = row["runs"]["fp64_static"]
        gd = row["runs"]["fp64_guided"]
        row["guided_over_static"] = round(st["seconds"] / max(gd["seconds"], 1e-9), 4)
        row["tail_skew_reduction_sec"] = round(st["tail_skew_sec"] - gd["tail_skew_sec"], 6)

    if run_fp32:
        fp32_result, fp32_stats = _grid_cluster_run(args, strategy, source, axes, shape, dtype="float32", scheduling="guided")
        ref_arr = guided64_result.summary if guided64_result is not None else reference64
        if ref_arr is not None:
            fp32_stats["fp32_vs_fp64_quality"] = _selection_quality(ref_arr, fp32_result.summary, strategy.metrics)
        row["runs"]["fp32_guided"] = _enrich_stats(fp32_stats, single_sec=None)
        if guided64_result is not None:
            row["fp32_over_fp64_speedup"] = round(
                row["runs"]["fp64_guided"]["seconds"] / max(row["runs"]["fp32_guided"]["seconds"], 1e-9), 4
            )
            row["fp32_over_fp64_compute_speedup"] = round(
                row["runs"]["fp64_guided"]["compute_sec_max"] / max(row["runs"]["fp32_guided"]["compute_sec_max"], 1e-9), 4
            )

    row["pass"] = all(run["pass"] for run in row["runs"].values())
    return row


def _run_factor_task(
    args,
    factors: dict,
    source: dict,
    shape: tuple[int, int],
    *,
    dataset_label: str,
    task_label: str,
    metrics: tuple[str, ...] = ("ic", "rank_ic"),
    run_baseline_no_reuse: bool = True,
    run_fp32: bool = True,
    run_single: bool = True,
) -> dict:
    if args.smoke:
        factors = _smoke_trim_factors(factors, per_family=6)
    slices = {"all": (0, shape[0]), "first": (0, shape[0] // 2), "second": (shape[0] // 2, shape[0])}
    options = {"metrics": metrics, "slices": slices, "warmup_bars": 0}

    single_sec = single_compute_sec = None
    reference64 = None
    if run_single:
        started = perf_counter()
        with _single_data(source) as data:
            compute_started = perf_counter()
            reference64 = sdv.eval_factors(
                factors, data.fwd_ret, data=data, reuse_factor_stages=True,
                config=sdv.CompileConfig(compute_dtype="float64"), **options,
            ).summary.cpu().numpy()
            single_compute_sec = perf_counter() - compute_started
            del data
        torch.cuda.empty_cache()
        single_sec = perf_counter() - started

    row: dict = {
        "kind": "multi_factor",
        "dataset": dataset_label,
        "label": task_label,
        "shape": list(shape),
        "factor_count": len(factors),
        "metrics": list(metrics),
        "single_fp64_reuse_sec": round(single_sec, 4) if single_sec is not None else None,
        "runs": {},
    }

    configs: list[tuple[str, str, bool]] = []
    if run_baseline_no_reuse:
        configs.append(("fp64_no_reuse", "float64", False))
    configs.append(("fp64_reuse", "float64", True))
    if run_fp32:
        configs.append(("fp32_reuse", "float32", True))

    ref_cluster64 = None
    for run_name, dtype, reuse in configs:
        with sample_vram() as samples:
            result = sdv.cluster_eval_factors(
                factors,
                source,
                num_gpus=args.gpus,
                reuse_factor_stages=reuse,
                config=sdv.CompileConfig(compute_dtype=dtype),
                placement="local",
                record_kernel_spills=True,
                **options,
            )
            sleep(0.4)
        stats = _stats(result, _physical_evidence(samples, result.worker_stats))
        if dtype == "float64":
            if reference64 is not None:
                cross_arch = len({w["arch"] for w in result.worker_stats} | {device_profile(0).arch}) > 1
                checks = _compare(reference64, result.summary, metrics, cross_arch=cross_arch)
                stats["comparison_vs_single"] = checks
                stats["pass"] &= all(item["pass"] for item in checks.values())
            if reuse:
                ref_cluster64 = result.summary
        else:
            ref_arr = ref_cluster64 if ref_cluster64 is not None else reference64
            if ref_arr is not None:
                stats["fp32_vs_fp64_quality"] = _selection_quality(ref_arr, result.summary, metrics)
        reference_run = dtype == "float64" and reuse
        row["runs"][run_name] = _enrich_stats(
            stats, single_sec=single_sec if reference_run else None,
            single_compute_sec=single_compute_sec if reference_run else None,
        )

    if "fp64_no_reuse" in row["runs"] and "fp64_reuse" in row["runs"]:
        base = row["runs"]["fp64_no_reuse"]
        imp = row["runs"]["fp64_reuse"]
        row["cse_reuse_speedup_e2e"] = round(base["seconds"] / max(imp["seconds"], 1e-9), 4)
        row["cse_reuse_speedup_dispatch"] = round(base["dispatch_sec"] / max(imp["dispatch_sec"], 1e-9), 4)
    if "fp64_reuse" in row["runs"] and "fp32_reuse" in row["runs"]:
        r64 = row["runs"]["fp64_reuse"]
        r32 = row["runs"]["fp32_reuse"]
        row["fp32_over_fp64_speedup"] = round(r64["seconds"] / max(r32["seconds"], 1e-9), 4)
        row["fp32_over_fp64_compute_speedup"] = round(
            r64["compute_sec_max"] / max(r32["compute_sec_max"], 1e-9), 4
        )

    row["pass"] = all(run["pass"] for run in row["runs"].values())
    return row


def _parse_g3_dims(spec: str | None) -> tuple[int, int, int] | None:
    if spec is None:
        return None
    parts = tuple(int(x.strip()) for x in spec.split(","))
    if len(parts) != 3 or min(parts) < 1:
        raise ValueError("--g3-dims must be three positive integers like 8,8,8 or 16,16,8")
    return parts


def _gpu_inventory(num_gpus: int) -> list[dict]:
    items = []
    for idx in range(num_gpus):
        prof = device_profile(idx)
        items.append({
            "index": idx,
            "name": prof.name,
            "arch": list(prof.arch),
            "sm_count": prof.sm_count,
            "total_vram_mib": round(prof.total_memory / MIB, 1),
            "total_vram_gib": round(prof.total_memory / GIB, 2),
            "l2_cache_mib": round(prof.l2_cache_size / MIB, 2),
        })
    return items


def _fmt(val, suffix="", digits=2) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{digits}f}{suffix}"
    return f"{val}{suffix}"


def _render_markdown(payload: dict) -> str:
    gpus = payload.get("devices") or []
    gpu_summary = ", ".join(f"{g['name']} ({g['total_vram_gib']:.1f} GiB, sm_{g['arch'][0]}{g['arch'][1]})" for g in gpus)
    lines = [
        f"# Sandevistan Cross-GPU Dual-Card Benchmark Report",
        "",
        f"- **Host**: `{payload.get('hostname')}` | **Scale**: `{payload.get('scale')}` | **GPUs**: `{payload.get('gpus')}` ({gpu_summary})",
        f"- **Runtime**: PyTorch `{payload.get('torch')}`, Triton `{payload.get('triton')}`, Ray `{payload.get('ray')}`",
        f"- **Source SHA256**: `{payload.get('source_sha256')}` | **Overall**: `{'PASS' if payload.get('pass') else 'FAIL'}`",
    ]
    real_manifests = payload.get("real_datasets") or {}
    if real_manifests:
        for name, meta in real_manifests.items():
            lines.append(
                f"- **Real Dataset `{name}`**: `{meta['shape'][0]:,} × {meta['shape'][1]:,}` "
                f"({meta['total_mib']:.1f} MiB, sha256=`{meta['dataset_sha256'][:12]}`)"
            )
    lines.append("")

    # T1 section
    t1 = (payload.get("tests") or {}).get("T1", {}).get("calibration")
    if t1:
        lines.extend(["## T1: Device Calibration", ""])
        if "error" in t1:
            lines.append(f"- **FAIL**: `{t1['error']}`")
        else:
            lines.append("| GPU | Arch | SMs | Cold (ms) | Warmed Timing (ms) | Cache Hit (ms) | Status |")
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
            for dev in t1.get("devices", ()):
                d = dev["device"]
                lines.append(
                    f"| {d['name']} | sm_{d['arch'][0]}{d['arch'][1]} | {d['sm_count']} | "
                    f"{dev['cold_profile_ms']:.2f} | {dev['warmed_measurement_ms']:.2f} | "
                    f"{dev['cache_hit_ms']:.3f} | {'PASS' if dev['pass'] else 'FAIL'} |"
                )
        lines.append("")

    # Grid & Multi-Factor summary table
    lines.extend([
        "## Benchmark Matrix (G1–G5 Grid Search & M1–M3 Multi-Factor)",
        "",
        "| Group | Task | Dataset | Shape | Run | E2E (s) | Dispatch (s) | Compute (s) | Load (s) | Throughput | 1vN E2E | 1vN Compute | Tail Skew (ms) | Peak Phys VRAM | Status |",
        "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for group in ALL_GROUPS:
        if group == "T1":
            continue
        tasks = (payload.get("tests") or {}).get(group) or {}
        for name, row in tasks.items():
            if row.get("skipped"):
                lines.append(
                    f"| {group} | {name} | {row.get('dataset', '—')} | — | SKIPPED | — | — | — | — | — | — | — | — | — | SKIP ({row.get('reason', '')}) |"
                )
                continue
            if "error" in row:
                lines.append(f"| {group} | {name} | — | — | ERROR | — | — | — | — | — | — | — | — | — | FAIL (`{row['error']}`) |")
                continue
            shape_str = f"{row['shape'][0]:,}×{row['shape'][1]:,}"
            unit = "c/s" if row.get("kind") == "grid" else "f/s"
            for run_name, stats in (row.get("runs") or {}).items():
                lines.append(
                    f"| {group} | {name} | {row.get('dataset')} | {shape_str} | `{run_name}` | "
                    f"{_fmt(stats.get('seconds'))} | {_fmt(stats.get('dispatch_sec'))} | "
                    f"{_fmt(stats.get('compute_sec_max'))} | {_fmt(stats.get('load_sec_max'))} | "
                    f"{_fmt(stats.get('throughput'), ' ' + unit, 1)} | "
                    f"{_fmt(stats.get('speedup_vs_single_e2e'), '×')} | "
                    f"{_fmt(stats.get('speedup_vs_single_compute'), '×')} | "
                    f"{_fmt((stats.get('tail_skew_sec') or 0.0) * 1000.0, '', 2)} | "
                    f"{stats.get('peak_physical_vram_mib', 0):,} MiB | "
                    f"{'PASS' if stats.get('pass') else 'FAIL'} |"
                )
    lines.append("")

    for tasks in (payload.get("tests") or {}).values():
        for task, row in tasks.items():
            audit = row.get("memory_audit")
            if audit:
                diagnosis = ("single-factor graph exceeds device capacity" if audit["graph_exceeds_device"]
                             else "graph estimate fits; check metric scratch, cache and allocator overhead on failure")
                lines.append(
                    f"- **{task} memory audit** — {audit['peak_factor']} uses up to "
                    f"{audit['peak_live_planes']} live planes. Graph plus resident inputs "
                    f"{audit['graph_and_inputs_mib']:,.2f} MiB / {audit['device_total_mib']:,.2f} MiB "
                    f"({diagnosis})."
                )
                lines.append("")

    # FP32 vs FP64 quality table (especially valuable on real D4/D5)
    quality_rows = []
    for group in ALL_GROUPS:
        tasks = (payload.get("tests") or {}).get(group) or {}
        for name, row in tasks.items():
            for run_name, stats in (row.get("runs") or {}).items():
                q = stats.get("fp32_vs_fp64_quality")
                if not q:
                    continue
                for metric, m in q.items():
                    quality_rows.append((
                        group, name, row.get("dataset", ""), metric,
                        row.get("fp32_over_fp64_speedup"),
                        row.get("fp32_over_fp64_compute_speedup"),
                        m,
                    ))
    if quality_rows:
        lines.extend([
            "## FP32 vs FP64 Precision & Selection Quality",
            "",
            "| Group | Task | Dataset | Metric | FP32 E2E Speedup | FP32 Compute Speedup | Max Abs Err | P99 Abs Err | Spearman Corr | Top-10 Overlap | Top-50 Overlap | Finite Mismatches |",
            "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for group, name, ds, metric, e2e_sp, cmp_sp, m in quality_rows:
            tk = m.get("top_k_overlap") or {}
            lines.append(
                f"| {group} | {name} | {ds} | `{metric}` | {_fmt(e2e_sp, '×')} | {_fmt(cmp_sp, '×')} | "
                f"{_fmt(m.get('max_abs_error'), '', 6)} | {_fmt(m.get('p99_abs_error'), '', 6)} | "
                f"{_fmt(m.get('spearman_rank_corr'), '', 6)} | {_fmt(tk.get('top10'), '', 3)} | "
                f"{_fmt(tk.get('top50'), '', 3)} | {m.get('finite_mask_mismatches', 0)} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _compare_summaries(paths: list[Path], out_path: Path | None) -> int:
    summaries = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    labels = []
    for s in summaries:
        devs = s.get("devices") or []
        name = devs[0]["name"] if devs else s.get("hostname", "unknown")
        short = name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
        labels.append(f"{s.get('gpus', '?')}× {short}")

    # Collect ordered list of (group, task, run_name)
    keys: list[tuple[str, str, str]] = []
    seen = set()
    for s in summaries:
        for group in ALL_GROUPS:
            if group == "T1":
                continue
            for task, row in ((s.get("tests") or {}).get(group) or {}).items():
                for run_name in (row.get("runs") or {}):
                    k = (group, task, run_name)
                    if k not in seen:
                        seen.add(k)
                        keys.append(k)

    header = "| Group | Task | Run | " + " | ".join(f"{lbl} (E2E / Compute / VRAM / 1vN E2E\\|Compute)" for lbl in labels) + " |"
    sep = "| :--- | :--- | :--- | " + " | ".join(":---:" for _ in labels) + " |"
    lines = ["# Cross-GPU Dual-Card Comparison", "", header, sep]
    for group, task, run_name in keys:
        cells = []
        for s in summaries:
            row = ((s.get("tests") or {}).get(group) or {}).get(task)
            if not row:
                cells.append("—")
            elif row.get("skipped"):
                cells.append("SKIP")
            elif "error" in row:
                cells.append("FAIL")
            else:
                st = (row.get("runs") or {}).get(run_name)
                if not st:
                    cells.append("—")
                else:
                    e2e = _fmt(st.get("seconds"), "s")
                    vram = f"{st.get('peak_physical_vram_mib', 0)}M"
                    sp = _fmt(st.get("speedup_vs_single_e2e"), "×")
                    compute = _fmt(st.get("compute_sec_max"), "s")
                    compute_sp = _fmt(st.get("speedup_vs_single_compute"), "×")
                    cells.append(f"{e2e} / {compute} / {vram} / {sp}\\|{compute_sp}")
        lines.append(f"| {group} | {task} | `{run_name}` | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote cross-GPU comparison table to {out_path}", flush=True)
    else:
        print(text, flush=True)
    return 0


def run(args) -> int:
    import ray

    if torch.cuda.device_count() < args.gpus:
        raise RuntimeError(f"Requested {args.gpus} GPUs, found {torch.cuda.device_count()}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_text = source_manifest()
    (args.out_dir / f"{STEM}_source.sha256").write_text(source_text, encoding="utf-8")
    devices = _gpu_inventory(args.gpus)
    min_vram_gib = min(d["total_vram_gib"] for d in devices)

    payload: dict = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "source_sha256": sha256(source_text.encode("utf-8")).hexdigest(),
        "scale": "smoke" if args.smoke else "full",
        "torch": torch.__version__,
        "triton": triton.__version__,
        "ray": ray.__version__,
        "gpus": args.gpus,
        "devices": devices,
        "groups": list(args.groups),
        "real_datasets": {},
        "tests": {},
    }

    def checkpoint():
        clean = _sanitize_json(payload)
        write_json(args.out_dir / f"{STEM}_summary.json", clean)
        (args.out_dir / f"{STEM}_report.md").write_text(_render_markdown(clean), encoding="utf-8")

    def record(group: str, name: str, fn, *pos, memory_audit=None, **kw):
        print(f"[{group}] {name} ...", flush=True)
        try:
            row = fn(*pos, **kw)
        except Exception as exc:
            row = {"pass": False, "error": str(exc), "traceback": traceback.format_exc()}
        if memory_audit:
            row["memory_audit"] = memory_audit
        payload["tests"].setdefault(group, {})[name] = row
        status = "SKIP" if row.get("skipped") else ("PASS" if row.get("pass") else "FAIL")
        print(f"[{group}] {name} -> {status}", flush=True)
        checkpoint()

    # T1: Calibration
    if "T1" in args.groups:
        def _t1():
            rows = _tune(args.gpus)
            return {"devices": rows, "pass": all(r["pass"] for r in rows)}
        record("T1", "calibration", _t1)

    need_ray = any(g != "T1" for g in args.groups)
    owns_ray = need_ray and not ray.is_initialized()
    if owns_ray:
        ray.init(include_dashboard=False)

    shapes = SMOKE_SHAPES if args.smoke else FULL_SHAPES
    g3_dims = _parse_g3_dims(args.g3_dims)
    run_single = not args.skip_single_ref

    try:
        # G1: D1 Synthetic Daily Grid Search (S01, S09, S14, S16)
        if "G1" in args.groups:
            for key in ("S01", "S09", "S14", "S16"):
                strat = STRAT_BY_KEY[key]
                def _g1(s=strat):
                    src = market_source(args.synth_dir, s.tier, shapes, s.key == "S14")
                    if s.key == "S01":
                        src["inputs"] = {"close": src["inputs"]["close"]}
                    return _run_grid_task(
                        args, s, src, shapes[s.tier],
                        dataset_label="D1_synth_daily",
                        compare_static=True,
                        run_fp32=(s.key in ("S01", "S09")),
                        run_single=run_single,
                    )
                record("G1", key, _g1)

        # G2: D2 Synthetic 5m Single-Field (S15a)
        if "G2" in args.groups:
            strat = STRAT_BY_KEY["S15a"]
            def _g2():
                src = market_source(args.synth_dir, strat.tier, shapes, False)
                src["inputs"] = {"close": src["inputs"]["close"]}
                return _run_grid_task(
                    args, strat, src, shapes[strat.tier],
                    dataset_label="D2_synth_5m_1field",
                    compare_static=False,
                    run_fp32=False,
                    run_single=run_single,
                )
            record("G2", "S15a", _g2)

        # G3: D3 Synthetic 5m Full-5-Field (S15b, ~9.6 GiB)
        if "G3" in args.groups:
            strat = STRAT_BY_KEY["S15b"]
            if (args.skip_high_vram or (not args.smoke and min_vram_gib < HIGH_VRAM_THRESHOLD_GIB)) and not args.force_g3:
                payload["tests"].setdefault("G3", {})["S15b"] = {
                    "kind": "grid",
                    "dataset": "D3_synth_5m_5fields",
                    "skipped": True,
                    "pass": True,
                    "reason": f"min GPU VRAM {min_vram_gib:.1f} GiB < {HIGH_VRAM_THRESHOLD_GIB:.0f} GiB (pass --force-g3 to run)",
                }
                print(f"[G3] S15b -> SKIP (VRAM {min_vram_gib:.1f} GiB < 16 GiB)", flush=True)
                checkpoint()
            else:
                def _g3():
                    src = market_source(args.synth_dir, strat.tier, shapes, False)
                    axes_ov = None
                    if g3_dims is not None:
                        axes_ov = {
                            "min_volume": tuple(np.linspace(40_000, 340_000, g3_dims[0])),
                            "tilt": tuple(np.linspace(-0.035, 0.035, g3_dims[1])),
                            "exclude": tuple(np.linspace(0.06, 0.23, g3_dims[2])),
                        }
                    return _run_grid_task(
                        args, strat, src, shapes[strat.tier],
                        dataset_label="D3_synth_5m_5fields",
                        compare_static=False,
                        run_fp32=True,
                        run_single=run_single,
                        axes_override=axes_ov,
                    )
                record("G3", "S15b", _g3)

        # G4: D4 Real A-Share Daily Grid Search (S01, S09, S14)
        if "G4" in args.groups:
            for key in ("S01", "S09", "S14"):
                strat = STRAT_BY_KEY[key]
                fields = ("close",) if key == "S01" else ("open", "high", "low", "close", "volume")
                def _g4(s=strat, f=fields):
                    with _real_source_context(
                        args.real_dir, "real_daily",
                        fields=f, include_mask=(s.key == "S14"),
                        smoke=args.smoke, smoke_shape=SMOKE_SHAPES["daily"],
                        verify=args.verify_real_data,
                    ) as (src, sh, manifest):
                        payload["real_datasets"]["real_daily"] = {
                            "shape": manifest["shape"],
                            "total_mib": manifest["total_mib"],
                            "dataset_sha256": manifest["dataset_sha256"],
                        }
                        return _run_grid_task(
                            args, s, src, sh,
                            dataset_label="D4_real_daily",
                            compare_static=False,
                            run_fp32=True,
                            run_single=run_single,
                        )
                record("G4", key, _g4)

        # G5: D5 Real A-Share 5m 2025 Grid Search (S15a, S15b)
        if "G5" in args.groups:
            for key in ("S15a", "S15b"):
                base_strat = STRAT_BY_KEY[key]
                strat = replace(base_strat, metrics=("ic", "rank_ic")) if key == "S15b" else base_strat
                fields = ("close",) if key == "S15a" else ("open", "high", "low", "close", "volume")
                def _g5(s=strat, f=fields):
                    with _real_source_context(
                        args.real_dir, "real_5m_2025",
                        fields=f, include_mask=False,
                        smoke=args.smoke, smoke_shape=SMOKE_SHAPES["5m"],
                        verify=args.verify_real_data,
                    ) as (src, sh, manifest):
                        payload["real_datasets"]["real_5m_2025"] = {
                            "shape": manifest["shape"],
                            "total_mib": manifest["total_mib"],
                            "dataset_sha256": manifest["dataset_sha256"],
                        }
                        return _run_grid_task(
                            args, s, src, sh,
                            dataset_label="D5_real_5m_2025",
                            compare_static=False,
                            run_fp32=True,
                            run_single=run_single,
                        )
                record("G5", key, _g5)

        # M1: D1 Synthetic Multi-Factor (B1 435 factors, B2 1,035 factors)
        if "M1" in args.groups:
            for key in ("B1", "B2"):
                scenario = _SCENARIOS[key]
                def _m1(sc=scenario):
                    sh = (512, 129) if args.smoke else sc.shape
                    src = market_zoo(args.synth_dir, sh)
                    return _run_factor_task(
                        args, _factors(sc), src, sh,
                        dataset_label=f"D1_synth_{sc.name}",
                        task_label=f"{sc.name} ({sc.count} synthetic factors)",
                        metrics=sc.metrics,
                        run_baseline_no_reuse=True,
                        run_fp32=(sc.name == "B1"),
                        run_single=run_single,
                    )
                record("M1", key, _m1)

        # M2: D4 Real A-Share Daily Multi-Factor (~416 pure price-volume factors)
        if "M2" in args.groups:
            def _m2():
                factors = _pure_pv_factors(("alpha101", "alpha158", "alpha191"))
                with _real_source_context(
                    args.real_dir, "real_daily",
                    fields=ALL_INPUT_FIELDS, include_mask=False,
                    smoke=args.smoke, smoke_shape=SMOKE_SHAPES["daily"],
                    verify=args.verify_real_data,
                ) as (src, sh, manifest):
                    payload["real_datasets"]["real_daily"] = {
                        "shape": manifest["shape"],
                        "total_mib": manifest["total_mib"],
                        "dataset_sha256": manifest["dataset_sha256"],
                    }
                    return _run_factor_task(
                        args, factors, src, sh,
                        dataset_label="D4_real_daily",
                        task_label=f"Pure-PV Zoo ({len(factors)} real daily factors)",
                        metrics=("ic", "rank_ic"),
                        run_baseline_no_reuse=True,
                        run_fp32=True,
                        run_single=run_single,
                    )
            record("M2", "real_daily_pv_zoo", _m2)

        # M3: D5 Real A-Share 5m 2025 Multi-Factor (Alpha158, 148 pure price-volume factors)
        if "M3" in args.groups:
            audit = {}

            def _m3():
                factors = _pure_pv_factors(("alpha158",))
                with _real_source_context(
                    args.real_dir, "real_5m_2025",
                    fields=ALPHA158_FIELDS, include_mask=False,
                    smoke=args.smoke, smoke_shape=SMOKE_SHAPES["5m"],
                    verify=args.verify_real_data,
                ) as (src, sh, manifest):
                    payload["real_datasets"]["real_5m_2025"] = {
                        "shape": manifest["shape"],
                        "total_mib": manifest["total_mib"],
                        "dataset_sha256": manifest["dataset_sha256"],
                    }
                    measured_factors = _smoke_trim_factors(factors) if args.smoke else factors
                    audit.update(_factor_memory_audit(measured_factors, src, sh, min_vram_gib * GIB))
                    return _run_factor_task(
                        args, factors, src, sh,
                        dataset_label="D5_real_5m_2025",
                        task_label=f"Alpha158 ({len(factors)} real 5m factors)",
                        metrics=("ic", "rank_ic"),
                        run_baseline_no_reuse=False,
                        run_fp32=True,
                        run_single=run_single,
                    )
            record("M3", "real_5m_alpha158", _m3, memory_audit=audit)
    finally:
        if owns_ray:
            ray.shutdown()

    payload["source_unchanged"] = source_text == source_manifest()
    payload["pass"] = payload["source_unchanged"] and all(
        row.get("pass", False) for group_rows in payload["tests"].values() for row in group_rows.values()
    )
    checkpoint()
    print(f"Summary written to {args.out_dir / f'{STEM}_summary.json'}", flush=True)
    print(f"Report written to  {args.out_dir / f'{STEM}_report.md'}", flush=True)
    return int(not payload["pass"])


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=2, help="Number of GPUs (default: 2)")
    parser.add_argument("--allow-single-gpu", action="store_true", help="Allow 1-GPU local smoke or single-card runs")
    parser.add_argument("--smoke", action="store_true", help="Run trimmed shapes/axes/factors for fast verification")
    parser.add_argument("--groups", nargs="+", choices=ALL_GROUPS, default=list(ALL_GROUPS),
                        help="Subset of benchmark groups to execute (default: all T1 + G1..G5 + M1..M3)")
    parser.add_argument("--synth-dir", type=Path, default=ROOT / "cache" / "v1.9_adaptive",
                        help="Cache directory for synthetic panels (reuses v1.9_adaptive cache by default)")
    parser.add_argument("--real-dir", type=Path, default=DEFAULT_REAL_DIR,
                        help="Directory containing frozen real_daily and real_5m_2025 exported panels")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / STEM,
                        help="Output directory for JSON summary and Markdown report")
    parser.add_argument("--verify-real-data", action="store_true",
                        help="Verify SHA256 of real dataset files before running (recommended on remote hosts)")
    parser.add_argument("--skip-single-ref", action="store_true",
                        help="Skip single-GPU FP64 reference timing/parity runs (faster, omits 1vN speedup)")
    parser.add_argument("--skip-high-vram", action="store_true", help="Always skip G3 (9.6 GiB 5m 5-field)")
    parser.add_argument("--force-g3", action="store_true", help="Force G3 even on < 16 GiB GPUs")
    parser.add_argument("--g3-dims", type=str, default=None,
                        help="Override G3 (S15b) 3D grid dims as D0,D1,D2 (e.g. 16,16,8 for 2,048 combos)")
    parser.add_argument("--compare", type=Path, nargs="+",
                        help="Compare multiple dual_gpu_matrix_summary.json files into one Markdown table")
    parser.add_argument("--compare-out", type=Path, default=None,
                        help="Optional path to write the --compare Markdown table")
    args = parser.parse_args(argv)

    if args.compare:
        return _compare_summaries(args.compare, args.compare_out)

    if args.gpus < 1 or (args.gpus == 1 and not args.allow_single_gpu):
        parser.error("Use --gpus 2 for dual-GPU runs, or pass --allow-single-gpu for single-GPU verification")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
