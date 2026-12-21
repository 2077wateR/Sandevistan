"""Compare single-device factor evaluation with cross-factor reuse off and on."""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import gc
import json
import sys
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import triton
from triton.runtime.jit import JITFunction

import sandevistan as sdv
from sandevistan import _factor_metrics, runtime as _runtime
from benchmarks.stress.fuzz_ast import _cuda_allocations
from benchmarks.stress.run_all_stress import ROOT, source_manifest
from benchmarks.stress.run_factor_zoo import FAMILIES, libraries, market_zoo
from benchmarks.stress.run_grid_endurance import write_json


_STEM = "v1.8_local_cse"
_MIB = 1024**2
_EXPLORED_WINDOWS = (5, 7, 10, 13, 16, 20, 25, 32, 45, 60)


@dataclass(frozen=True)
class Scenario:
    name: str
    shape: tuple[int, int]
    count: int
    metrics: tuple[str, ...]
    max_mib: int
    target_skip_ratio: float | None = None


_SCENARIOS = {
    "B1": Scenario("B1", (1523, 5718), 435, ("ic", "rank_ic"), 6500, 0.45),
    "B2": Scenario("B2", (1024, 2048), 1035, ("ic", "rank_ic"), 6000, 0.55),
    "B3": Scenario("B3", (1523, 5718), 101, ("ic", "long_short"), 6500),
}


def _mined_factor(panel, *, family, window, mixing):
    close, volume, returns, high, low, opening = (
        sdv.shift(panel[name], 0) for name in ("close", "volume", "returns", "high", "low", "open")
    )
    rank = partial(sdv.cs_rank, ties="average")
    liquidity = rank(sdv.rolling_mean(sdv.log(1 + volume), window))
    if family == "momentum":
        trend = close / sdv.delay(close, window) - 1
        score = rank(sdv.rolling_mean(trend, 5) / (0.001 + sdv.rolling_std(returns, window)))
    elif family == "volume_return":
        log_vol = sdv.log(1 + volume)
        score = rank(sdv.rolling_corr(returns, log_vol, window) + sdv.rolling_cov(returns, log_vol, window))
    elif family == "range":
        lower, upper = sdv.rolling_min(low, window), sdv.rolling_max(high, window)
        score = rank((close - lower) / (0.001 + upper - lower) + sdv.rolling_mean(close / opening - 1, 5))
    elif family == "industry_relative":
        trend = sdv.rolling_mean(returns, window) / (0.001 + sdv.rolling_std(returns, window))
        score = rank(sdv.cs_demean(trend, panel["industry"]))
    elif family == "volatility":
        slow_vol = sdv.rolling_std(returns, window)
        intraday_range = (high - low) / close
        score = rank(sdv.ts_rank(slow_vol, 7) - sdv.decay_linear(intraday_range, window))
    else:
        fast = sdv.ewm_mean(returns, span=window, adjust=False)
        slow = sdv.ewm_mean(returns, span=2 * window, adjust=False)
        score = rank((fast - slow) / (0.001 + sdv.rolling_std(returns, window)))
    return mixing * score + (1.0 - mixing) * liquidity


def _factors(scenario):
    selection = ("alpha101",) if scenario.name == "B3" else FAMILIES
    factors = {f"{family}.{name}": builder for family, registry, _, _ in libraries(selection)
               for name, builder in registry.items()}
    if scenario.name == "B2":
        templates = ("momentum", "volume_return", "range", "industry_relative", "volatility", "ema")
        for family in templates:
            for window in _EXPLORED_WINDOWS:
                for index in range(10):
                    name = f"mined.{family}.{window}.{index}"
                    factors[name] = partial(_mined_factor, family=family, window=window, mixing=0.1 + 0.08 * index)
    if len(factors) != scenario.count:
        raise ValueError(f"{scenario.name} expects {scenario.count} factors, constructed {len(factors)}")
    return factors


def _load_panels(data_dir, shape, device):
    source = market_zoo(data_dir, shape)

    def load(path):
        # Copy-on-write mappings expose a writable CPU view without changing the source files.
        return torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False)).to(device)

    panel = {name: load(path) for name, path in source["inputs"].items()}
    return panel, load(source["fwd_ret"])


@contextmanager
def _observe_execution(records, return_sort):
    # GluonJITFunction inherits JITFunction.run in the supported Triton runtime.
    original = JITFunction.run
    prepare = _runtime._prepare_return_order
    prepare_wide = _factor_metrics.prepare_wide_return_order

    def launch(kernel, *args, grid, warmup, **kwargs):
        binary = original(kernel, *args, grid=grid, warmup=warmup, **kwargs)
        if not warmup and binary is not None:
            name = f"{binary.name}:{binary.hash[:12]}"
            entry = records.get(name)
            if entry is None:
                records[name] = {"name": binary.name, "spills": int(binary.n_spills), "launches": 1}
            else:
                entry["launches"] += 1
        return binary

    def order(returns, *args, **kwargs):
        result = prepare(returns, *args, **kwargs)
        return_sort["narrow_attempts"] += 1
        return_sort["narrow_prepared"] += int(result is not None)
        return result

    def wide_order(returns, *args, **kwargs):
        result = prepare_wide(returns, *args, **kwargs)
        return_sort["wide_prepared"] += int(result is not None)
        return result

    with (patch.object(JITFunction, "run", launch), patch.object(_runtime, "_prepare_return_order", order),
          patch.object(_factor_metrics, "prepare_wide_return_order", wide_order)):
        yield


def _host_metrics(result):
    arrays = {}

    def save(name, value):
        if value is None:
            return
        if isinstance(value, torch.Tensor):
            arrays[name] = value.detach().cpu().contiguous().numpy()
        elif isinstance(value, Mapping):
            for key, item in value.items():
                save(f"{name}.{key}", item)
        elif is_dataclass(value):
            for field in fields(value):
                save(f"{name}.{field.name}", getattr(value, field.name))
        else:
            raise TypeError(f"Unexpected metric field {name} of type {type(value).__name__}")

    for attr in ("summary", "ic", "rank_ic", "ic_slices", "rank_ic_slices", "portfolio"):
        save(attr, getattr(result, attr))
    return arrays


def _metric_differences(expected, observed):
    keys_match = expected.keys() == observed.keys()
    errors, bits, mask_errors = {}, 0, 0
    peak_error = 0.0
    finite_cells = 0
    for key in expected.keys() & observed.keys():
        left, right = expected[key], observed[key]
        if left.shape != right.shape or left.dtype != right.dtype:
            errors[key] = {"shapes": (left.shape, right.shape), "dtypes": (str(left.dtype), str(right.dtype))}
            continue
        # Compare storage bytes, including signed zeros and NaN payloads.
        left_bytes = left.reshape(-1).view(np.uint8).reshape(left.size, left.dtype.itemsize)
        right_bytes = right.reshape(-1).view(np.uint8).reshape(right.size, right.dtype.itemsize)
        bit_mismatches = int(np.any(left_bytes != right_bytes, axis=1).sum())
        valid = np.isfinite(left) & np.isfinite(right)
        with np.errstate(invalid="ignore", over="ignore"):
            abs_error = float(np.abs(left[valid].astype(np.float64) - right[valid]).max(initial=0))
        # JSON reports infinity as a structured failure instead of a nonstandard value.
        abs_error = abs_error if np.isfinite(abs_error) else sys.float_info.max
        special = int(((np.isnan(left) != np.isnan(right)) | (np.isposinf(left) != np.isposinf(right)) |
                       (np.isneginf(left) != np.isneginf(right))).sum())
        bits += bit_mismatches
        mask_errors += special
        finite_cells += int(valid.sum())
        peak_error = max(peak_error, abs_error)
        if bit_mismatches or special:
            errors[key] = {"bit_mismatches": bit_mismatches, "mask_mismatches": special, "max_abs_error": abs_error}
    return {"pass": keys_match and not errors, "max_abs_error": peak_error, "tensors_compared": len(expected.keys() & observed.keys()),
            "finite_cells": finite_cells, "bit_mismatches": bits, "mask_mismatches": mask_errors,
            "missing_fields": sorted(expected.keys() - observed.keys()),
            "extra_fields": sorted(observed.keys() - expected.keys()), "different_fields": errors}


def _measure(factors, returns, options, enabled, *, observe_kernels=False):
    device = returns.device
    before = _cuda_allocations(device)
    torch.cuda.reset_peak_memory_stats(device)
    binaries = {}
    return_sort = {"narrow_attempts": 0, "narrow_prepared": 0, "wide_prepared": 0}
    with _observe_execution(binaries, return_sort) if observe_kernels else nullcontext():
        started = perf_counter()
        result = sdv.eval_factors(factors, returns, reuse_factor_stages=enabled, **options)
        torch.cuda.synchronize(device)
        seconds = perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device)
    names = result.names
    metrics = _host_metrics(result)
    cache = {key: value.item() if isinstance(value, np.generic) else value for key, value in result.cache_stats.items()}
    del result
    gc.collect()
    after = _cuda_allocations(device)
    report = {"seconds": seconds, "factors_per_second": len(factors) / seconds,
              "billion_cells_per_second": len(factors) * returns.numel() / seconds / 1e9,
              "peak_allocated_mib": peak / _MIB, "cache_stats": cache,
              "before_allocations": before, "after_allocations": after,
              "raw_growth_bytes": after["allocated_bytes"] - before["allocated_bytes"],
              "growth_bytes": after["other_bytes"] - before["other_bytes"]}
    if observe_kernels:
        return_sort["effective_sorts"] = return_sort["narrow_prepared"] + return_sort["wide_prepared"]
        report.update(binary_launches=sum(rec["launches"] for rec in binaries.values()),
                      binaries=len(binaries), return_sort=return_sort,
                      spill_kernels={key: rec["spills"] for key, rec in binaries.items() if rec["spills"]})
    return report, names, metrics, binaries


def _run_scenario(scenario, shape, args, data_dir):
    device = torch.device(args.device)
    factors = _factors(scenario)
    panel, returns = _load_panels(data_dir, shape, device)
    options = {"data": panel, "metrics": scenario.metrics, "warmup_bars": 0,
               "slices": {"all": (0, shape[0]), "train": (0, shape[0] // 2), "oos": (shape[0] // 2, shape[0])},
               "config": sdv.CompileConfig(compute_dtype=args.compute_dtype),
               "cache_vram_mb": args.cache_vram_mb, "vram_safety_margin_mb": args.vram_safety_margin_mb}
    if "long_short" in scenario.metrics:
        options["portfolio_config"] = sdv.PortfolioConfig(mode="long_short", rebalance_every=5)
    labels = {False: "reuse_disabled", True: "reuse_enabled"}
    runs = {label: {"first": None, "warm": []} for label in labels.values()}
    fingerprints = {}
    reference = None
    initial = _cuda_allocations(device)
    for iteration in range(args.warm_runs + 1):
        for enabled in ((False, True) if iteration % 2 == 0 else (True, False)):
            label = labels[enabled]
            phase = "first" if iteration == 0 else f"warm {iteration}"
            print(f"{scenario.name} {label} {phase}: {len(factors)} factors, {shape[0]} × {shape[1]}", flush=True)
            measured, names, metrics, binaries = _measure(factors, returns, options, enabled, observe_kernels=iteration == 0)
            expected_shape = (len(factors), len(options["slices"]), len(scenario.metrics))
            if names != tuple(factors) or metrics.get("summary", np.empty(0)).shape != expected_shape:
                raise ValueError(f"{scenario.name} returned the wrong factor order or summary shape")
            required = {"summary", "ic"}
            if "rank_ic" in scenario.metrics:
                required.update(("rank_ic", "ic_slices.all.ic_mean", "rank_ic_slices.all.ic_mean"))
            if "long_short" in scenario.metrics:
                required.update(("portfolio.summary.all.annual_return", "portfolio.summary.all.sharpe",
                                 "portfolio.summary.all.max_drawdown"))
            if required - metrics.keys():
                raise ValueError(f"{scenario.name} omitted outputs: {sorted(required - metrics.keys())}")
            if reference is None:
                reference = metrics
            measured["comparison"] = _metric_differences(reference, metrics)
            if iteration == 0:
                runs[label]["first"] = measured
                fingerprints[label] = {record["name"] for record in binaries.values()}
            else:
                runs[label]["warm"].append(measured)
            print(f"{scenario.name} {label} {phase}: {measured['seconds']:.3f}s, "
                  f"peak {measured['peak_allocated_mib']:.1f} MiB, {measured['cache_stats']}", flush=True)
            del metrics
    final = _cuda_allocations(device)
    off, on = (runs[labels[value]] for value in (False, True))
    warmed = on["first"]["after_allocations"]
    for run in (off, on):
        run["warm_median_seconds"] = median(sample["seconds"] for sample in run["warm"])
    observed = (off["first"], on["first"], *off["warm"], *on["warm"])
    speedup = off["warm_median_seconds"] / on["warm_median_seconds"]
    stats = on["warm"][-1]["cache_stats"]
    skip_ratio = stats["stages_skipped"] / max(stats["stages_total"], 1)
    new_kernels = fingerprints[labels[True]] - fingerprints[labels[False]]
    new_fused = sorted(name for name in new_kernels if name.startswith(("pointwise_kernel_", "fused_kernel_")))
    ranked = "rank_ic" in scenario.metrics
    shared_order = all(sample["return_sort"]["effective_sorts"] == int(ranked)
                       and sample["cache_stats"]["shared_return_order"] == ranked
                       for sample in (off["first"], on["first"]))
    checks = {"bitwise_equal": all(sample["comparison"]["pass"] for sample in observed),
              "zero_spills": all(sample["binaries"] and not sample["spill_kernels"] for sample in (off["first"], on["first"])),
              "zero_new_fusion": not new_fused,
              "shared_return_order": shared_order,
              "within_peak_mib": all(sample["peak_allocated_mib"] <= scenario.max_mib for sample in observed),
              "zero_allocation_growth": final["other_bytes"] == initial["other_bytes"] and
              all(sample["growth_bytes"] == 0 for sample in observed),
              "zero_warm_raw_allocation_growth": final["allocated_bytes"] == warmed["allocated_bytes"]}
    if not args.smoke:
        if scenario.target_skip_ratio is not None:
            checks["target_stage_skip_ratio"] = skip_ratio >= scenario.target_skip_ratio
            checks["positive_warm_speedup"] = speedup > 1.0
    return {"case": scenario.name, "shape": shape, "factors": len(factors), "metrics": scenario.metrics,
            "peak_mib_limit": scenario.max_mib, "target_skip_ratio": scenario.target_skip_ratio,
            "warm_speedup": speedup, "stage_skip_ratio": skip_ratio, "new_enabled_kernel_names": sorted(new_kernels),
            "new_enabled_fused_kernels": new_fused, "initial_allocations": initial, "final_allocations": final,
            "new_allocation_bytes": final["other_bytes"] - initial["other_bytes"],
            "warm_raw_allocation_growth_bytes": final["allocated_bytes"] - warmed["allocated_bytes"],
            "runs": runs, "checks": checks, "pass": all(checks.values())}


def _text(payload):
    lines = ["Sandevistan v1.8 local multi-factor CSE benchmark",
             f"Source manifest SHA-256 {payload['source_sha256']}",
             f"Device {payload['device']} ({payload['total_mib']:.0f} MiB)",
             f"Python {payload['python']}  torch {payload['torch']}  Triton {payload['triton']}",
             f"Scale {payload['scale']}  compute_dtype {payload['compute_dtype']}",
             "Data: deterministic v1.7 market_zoo OHLCV (seed 1606) with derived labels and market fields.",
             "First call for each mode includes binary inspection and may use existing disk/in-process compilation caches.",
             "Warm timings exclude instrumentation and output comparison. Peak is torch.cuda.max_memory_allocated.",
             "The adjusted leak check excludes the bounded rank workspace. After warm-up, raw memory_allocated must also stay flat.",
             "All slice metrics and portfolio tensors are compared as raw bytes, including NaN masks and signed zeros.", ""]
    for case in payload["scenarios"]:
        if "error" in case:
            lines.extend((f"{case['case']} ERROR", case["error"], ""))
            continue
        lines.append(f"{case['case']} {'PASS' if case['pass'] else 'FAIL'} — {case['factors']} factors, "
                     f"{case['shape'][0]} × {case['shape'][1]}")
        for mode, data in case["runs"].items():
            warm = data["warm"]
            lines.append(f"  {mode}: first {data['first']['seconds']:.3f}s, warm median {data['warm_median_seconds']:.3f}s, "
                         f"warm peak {max(sample['peak_allocated_mib'] for sample in warm):.2f} MiB, "
                         f"warm {median(sample['factors_per_second'] for sample in warm):.2f} factors/s")
        lines.append(f"  Warm speedup {case['warm_speedup']:.3f}×, stage skip {case['stage_skip_ratio']:.2%}, "
                     f"active allocation growth {case['new_allocation_bytes']} bytes")
        order = case["runs"]["reuse_enabled"]["first"]["return_sort"]
        lines.append(f"  Return order: {order['effective_sorts']} effective sorts "
                     f"({order['narrow_prepared']} narrow, {order['wide_prepared']} wide)")
        lines.append(f"  Checks {json.dumps(case['checks'], sort_keys=True)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _save(payload, out_dir):
    write_json(out_dir / f"{_STEM}_summary.json", payload)
    (out_dir / f"{_STEM}_report.txt").write_text(_text(payload), encoding="utf-8")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory for deterministic input panels; defaults to temporary storage")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--scenario", choices=_SCENARIOS, nargs="+", default=tuple(_SCENARIOS))
    parser.add_argument("--smoke", action="store_true", help="Keep all factors but cap panels at 256 rows by 64 columns")
    parser.add_argument("--warm-runs", type=int, default=1)
    parser.add_argument("--source-manifest", type=Path, help="Compare against a previously sealed workspace manifest")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--compute-dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--cache-vram-mb", type=int, help="Override the automatic cross-factor cache budget")
    parser.add_argument("--vram-safety-margin-mb", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.warm_runs < 1:
        parser.error("--warm-runs must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("This benchmark needs a local CUDA device")
    args.device = torch.device("cuda", device.index if device.index is not None else torch.cuda.current_device())
    manifest = source_manifest()
    if args.source_manifest is not None and args.source_manifest.read_text(encoding="utf-8") != manifest:
        parser.error("The supplied source manifest differs from the workspace")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{_STEM}_source.sha256").write_text(manifest, encoding="utf-8")
    payload = {"source_sha256": sha256(manifest.encode()).hexdigest(), "device": torch.cuda.get_device_name(args.device),
               "total_mib": torch.cuda.get_device_properties(args.device).total_memory / _MIB,
               "python": sys.version.split()[0], "torch": torch.__version__, "triton": triton.__version__,
               "scale": "smoke" if args.smoke else "full", "compute_dtype": args.compute_dtype,
               "scenarios": [], "pass": False}
    print(f"Source manifest SHA-256 {payload['source_sha256']}", flush=True)
    storage = TemporaryDirectory(prefix="sdv-v18-panels-") if args.data_dir is None else nullcontext(args.data_dir)
    with storage as data_dir, torch.cuda.device(args.device):
        for name in dict.fromkeys(args.scenario):
            scenario = _SCENARIOS[name]
            try:
                result = _run_scenario(scenario, (256, 64) if args.smoke else scenario.shape, args, Path(data_dir))
            except Exception:
                result = {"case": name, "pass": False, "error": traceback.format_exc()}
                print(result["error"], file=sys.stderr, flush=True)
            payload["scenarios"].append(result)
            if source_manifest() != manifest:
                raise RuntimeError("The workspace changed during the source-sealed benchmark")
            payload["pass"] = all(case["pass"] for case in payload["scenarios"])
            _save(payload, args.out_dir)
            gc.collect()
            torch.cuda.empty_cache()
    return int(not payload["pass"])


if __name__ == "__main__":
    raise SystemExit(main())
