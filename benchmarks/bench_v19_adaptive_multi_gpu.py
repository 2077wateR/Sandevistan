"""Run the v1.9 CUDA calibration, memory, scheduling and precision matrix."""

from __future__ import annotations

from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from subprocess import PIPE, Popen
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, sleep
import traceback
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import triton

import sandevistan as sdv
from sandevistan._autotune import calibrate_device
from sandevistan._device_model import device_profile, memory_reserve, MIB
from sandevistan.cluster import LazyParamChunker, _load_device_data, _mapping_manifest, _summary
from benchmarks.bench_v18_multi_factor_cse import _SCENARIOS, _factors
from benchmarks.stress.run_all_stress import ROOT, source_manifest
from benchmarks.stress.run_factor_zoo import market_zoo
from benchmarks.stress.run_grid_endurance import FULL_SHAPES, market_source, max_error, write_json
from benchmarks.stress.strategies_grid import STRATEGIES


STEM = "v1.9_adaptive"
GRID_CASES = {strategy.key: strategy for strategy in STRATEGIES
              if strategy.key in ("S01", "S09", "S14", "S15a", "S16")}
SMOKE_SHAPES = {"daily": (512, 129), "5m": (256, 97)}


@contextmanager
def sample_vram():
    """Collect per-board physical peaks at 50 ms on the driver node."""
    command = ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total",
               "--format=csv,noheader,nounits", "--loop-ms=50"]
    samples = {}
    ready = Event()
    with Popen(command, stdout=PIPE, stderr=PIPE, text=True) as child:
        def sample():
            for line in child.stdout:
                fields = [item.strip() for item in line.split(",")]
                if len(fields) != 4 or not all(item.isdecimal() for item in fields[2:]):
                    continue
                index, uuid, used, total = fields
                used, total = int(used), int(total)
                entry = samples.setdefault(index, {"uuid": uuid, "baseline_mib": used, "peak_mib": used,
                                                   "total_mib": total, "samples": 0})
                entry["last_mib"] = used
                entry["peak_mib"] = max(entry["peak_mib"], used)
                entry["samples"] += 1
                ready.set()

        reader = Thread(target=sample, daemon=True)
        reader.start()
        try:
            if not ready.wait(5):
                raise RuntimeError("nvidia-smi did not provide physical GPU memory samples")
            yield samples
        finally:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=5)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
                reader.join(timeout=2)


def _physical_evidence(samples, workers):
    devices = {alias: (index, row) for index, row in samples.items() for alias in (index, row["uuid"])}
    evidence = {}
    for worker in workers:
        index, row = devices[str(worker["phys_gpu_id"])]
        limit = min(worker["peak_limit_mb"], row["total_mib"] - memory_reserve(row["total_mib"] * MIB) / MIB)
        evidence[index] = {**row, "limit_mib": limit, "under_limit": row["peak_mib"] < limit,
                           "settled_growth_mib": row["last_mib"] - row["baseline_mib"]}
    return evidence


def _grid_result(args, strategy, source, axes, shape, *, dtype="float64", scheduling="guided", fractions=None):
    with sample_vram() as samples:
        result = sdv.cluster_grid_search(
            strategy.builder, axes, source, metrics=strategy.metrics, num_gpus=args.gpus,
            config=sdv.CompileConfig(compute_dtype=dtype), portfolio_config=strategy.portfolio(shape[1]),
            fuse_online_ic=strategy.online or strategy.key == "S15a", scheduling=scheduling,
            worker_memory_fractions=fractions, placement="local", record_kernel_spills=True,
        )
        # Ray actor teardown is asynchronous. Sample stabilization after
        # actor termination in the same monitoring session.
        sleep(0.4)
    physical = _physical_evidence(samples, result.worker_stats)
    return result, _stats(result, physical)


def _stats(result, physical):
    workers = result.worker_stats
    done = sum(w["combos_done"] for w in workers)
    return {"seconds": result.elapsed_sec, "dispatch_sec": result.dispatch_elapsed_sec, "count": result.total_combos,
            "throughput": result.throughput_combos_per_sec, "worker_stats": workers, "physical_vram": physical,
            "tail_skew_sec": max((w["finish_offset_sec"] or 0 for w in workers), default=0),
            "pass": (done == result.total_combos and bool(physical)
                     and all(device["under_limit"] for device in physical.values())
                     and all(not w["kernel_spills"] and not w["oom_retries"]
                             and (not w["combos_done"] or w["kernels_observed"]) for w in workers))}


@contextmanager
def _single_data(source):
    with TemporaryDirectory(prefix="sdv-v19-single-") as folder:
        data = _load_device_data(_mapping_manifest(source, Path(folder)))
        yield data


def _single_grid(strategy, source, axes, shape, dtype, *, include_compute_time=False):
    chunker = LazyParamChunker(tuple(axes), tuple(np.asarray(axis) for axis in axes.values()), 1)
    columns = chunker.block(0, chunker.total)
    started = perf_counter()
    portfolio = strategy.portfolio(shape[1])
    with _single_data(source) as data:
        compute_started = perf_counter()
        result = sdv.grid_search(
            strategy.builder(data), columns, data.fwd_ret,
            metrics=strategy.metrics, config=sdv.CompileConfig(compute_dtype=dtype),
            portfolio_config=portfolio, tradable_mask=data.tradable_mask if portfolio else None,
            fuse_online_ic=strategy.online or strategy.key == "S15a",
        )
        summary = _summary(result, strategy.metrics, {"all": (0, shape[0])})
        compute_sec = perf_counter() - compute_started
        del result, data
    torch.cuda.empty_cache()
    result = summary.reshape(*chunker.sizes, 1, len(strategy.metrics)), perf_counter() - started
    return (*result, compute_sec) if include_compute_time else result


def _compare(reference, observed, metrics, *, cross_arch=False):
    checks = {}
    for index, metric in enumerate(metrics):
        expected = np.ascontiguousarray(reference[..., index], dtype=np.float64)
        actual = np.ascontiguousarray(observed[..., index], dtype=np.float64)
        error = max_error(expected, actual)
        finite = np.isfinite(expected)
        equal_bits = np.array_equal(expected[finite].view(np.uint64), actual[finite].view(np.uint64))
        sharpe = metric not in ("ic", "rank_ic")
        checks[metric] = {"max_abs_error": error, "finite_bits_equal": equal_bits,
                          "pass": (error < 1e-12 if sharpe or cross_arch else equal_bits)}
    return checks


def _precision_difference(reference, observed):
    valid_reference, valid_observed = np.isfinite(reference), np.isfinite(observed)
    overlap = valid_reference & valid_observed
    return {"finite_mask_mismatches": int(np.count_nonzero(valid_reference != valid_observed)),
            "max_abs_error_common_finite": float(np.max(np.abs(reference[overlap] - observed[overlap]), initial=0))}


def _tune(gpus):
    rows = []
    with TemporaryDirectory(prefix="sdv-v19-cold-profile-") as folder, patch.dict(os.environ, {
        "SANDEVISTAN_PROFILE_DIR": folder, "SANDEVISTAN_AUTOTUNE": "1",
    }):
        for index in range(gpus):
            # Use a separate empty profile per physical GPU, even on a
            # homogeneous node. Production workers share a fingerprint.
            path = Path(folder) / str(index)
            os.environ["SANDEVISTAN_PROFILE_DIR"] = str(path)
            config = device_profile(index)
            start = perf_counter()
            profile = calibrate_device(index)
            total_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            warm = calibrate_device(index)
            hit_ms = (perf_counter() - start) * 1000
            sections = [profile[name] for name in ("launch", "rank", "spearman")]
            timing = sum(section["timed_ms"] for section in sections)
            sort_speedups = {}
            for name in ("rank", "spearman"):
                measured = profile[name]["measurements"]
                sort_speedups[name] = {
                    key.removesuffix(".bitonic"): value["ms"] / measured[radix]["ms"]
                    for key, value in measured.items() if key.endswith(".bitonic")
                    for radix in (key.removesuffix(".bitonic") + ".radix",)
                    if radix in measured and measured[radix]["ms"] > 0
                }
            selected = profile["launch"]["selected"]
            rows.append({"device": asdict(config), "profile": profile, "cold_profile_ms": total_ms,
                         "warmed_measurement_ms": timing, "cache_hit_ms": hit_ms, "sort_speedups": sort_speedups,
                         "cold_under_200_ms": total_ms < 200,
                         "pass": (profile == warm and len(list(path.glob("*.json"))) == 1 and timing < 200
                                  and set(selected) == {"normal", "float32", "float64"}
                                  and all(item["spills"] == 0 for item in selected.values())
                                  and all(sort_speedups.values()))})
    return rows


def _startup(gpus):
    from sandevistan import _autotune, cross_triton
    from sandevistan._launch import _profile

    shape = (256, 5718)
    rows, width = shape
    results = []
    with TemporaryDirectory(prefix="sdv-v19-startup-") as folder, patch.dict(os.environ, {
        "SANDEVISTAN_AUTOTUNE": "1", "SANDEVISTAN_RANK_ALGO": "auto",
    }):
        for index in range(gpus):
            os.environ["SANDEVISTAN_PROFILE_DIR"] = str(Path(folder) / str(index))
            device = torch.device("cuda", index)
            start = perf_counter()
            config = device_profile(index)
            generator = torch.Generator(device=device).manual_seed(1901)
            panel = torch.rand(shape, device=device, generator=generator)
            returns = torch.rand(shape, device=device, generator=generator)
            torch.cuda.synchronize(device)
            setup_ms = (perf_counter() - start) * 1000
            expression = sdv.ema(panel, sdv.param("period"))
            operations = {
                "rank": lambda: sdv.compute(sdv.cs_rank(panel, ties="average")),
                "spearman": lambda: sdv.cs_ic(panel, returns, method="spearman"),
                "grid": lambda: sdv.grid_search(expression, {"period": [5, 10]}, returns,
                                                warmup_bars=30, fuse_online_ic=True).daily_ic,
            }
            compiled = []

            def observe_compile(*, src, cache_hit, **_):
                if not cache_hit:
                    compiled.append(src.name)

            def timed(operation):
                begin = perf_counter()
                value = operation()
                torch.cuda.synchronize(device)
                return value, (perf_counter() - begin) * 1000

            with patch.object(_autotune, "calibrate_device", wraps=_autotune.calibrate_device) as calibration, \
                    patch.object(triton.knobs.compilation, "listener", observe_compile):
                start = perf_counter()
                launch = _profile(device)
                rank = cross_triton._use_rank_radix(device, width, rows)
                spearman = cross_triton._use_rank_radix(device, width, rows, spearman=True)
                dispatch_ms = (perf_counter() - start) * 1000
                first = {name: timed(operation) for name, operation in operations.items()}
                cold_compiles = compiled.copy()
                checks = {}
                for name, operation in operations.items():
                    measurements = [timed(operation) for _ in range(5)]
                    torch.testing.assert_close(first[name][0], measurements[-1][0], rtol=0, atol=0, equal_nan=True)
                    checks[name] = {"first_ms": first[name][1], "warm_median_ms": median(ms for _, ms in measurements)}

            cold_ms = setup_ms + dispatch_ms + sum(row["first_ms"] for row in checks.values())
            results.append({
                "device": asdict(config), "shape": shape, "setup_ms": setup_ms, "dispatch_ms": dispatch_ms,
                "cold_start_ms": cold_ms, "dispatch_under_200_ms": dispatch_ms < 200,
                "cold_under_200_ms": cold_ms < 200, "rank": "radix" if rank else "bitonic",
                "spearman": "radix" if spearman else "bitonic", "launch": launch, "operations": checks,
                "compiled_kernels": cold_compiles, "calibration_calls": calibration.call_count,
                "pass": calibration.call_count == 0 and dispatch_ms < 200,
            })
    return results


def _grid_case(args, strategy, matrix, *, fractions):
    shapes = SMOKE_SHAPES if args.smoke else FULL_SHAPES
    shape = shapes[strategy.tier]
    axes = {name: values[:2] if args.smoke else values for name, values in strategy.axes.items()}
    source = market_source(args.data_dir, strategy.tier, shapes, strategy.key == "S14")
    if strategy.key in ("S01", "S15a"):
        source["inputs"] = {"close": source["inputs"]["close"]}
    reference, single_time = _single_grid(strategy, source, axes, shape, "float64")
    row = {"strategy": strategy.key, "shape": shape, "single_sec": single_time, "runs": {}}
    for policy in ("static", "guided") if matrix else ("guided",):
        result, stats = _grid_result(args, strategy, source, axes, shape, scheduling=policy, fractions=fractions)
        cross_arch = len({worker["arch"] for worker in result.worker_stats} | {device_profile(0).arch}) > 1
        checks = _compare(reference, result.summary, strategy.metrics, cross_arch=cross_arch)
        stats["comparison"] = checks
        stats["pass"] &= all(item["pass"] for item in checks.values())
        stats["speedup_vs_single"] = single_time / result.elapsed_sec
        row["runs"][policy] = stats
    if matrix:
        static, guided = (row["runs"][kind] for kind in ("static", "guided"))
        row["guided_over_static"] = static["seconds"] / guided["seconds"]
        row["tail_skew_reduction_sec"] = static["tail_skew_sec"] - guided["tail_skew_sec"]
        row["guided_dispatch_speedup"] = static["dispatch_sec"] / guided["dispatch_sec"]
        row["performance"] = {"faster_than_single": guided["speedup_vs_single"] > 1,
                              "faster_than_static": row["guided_over_static"] > 1,
                              "lower_tail_skew": row["tail_skew_reduction_sec"] > 0}
    row["pass"] = all(stats["pass"] for stats in row["runs"].values())
    return row


def _factor_case(args, key, *, fractions=None, precision=False):
    scenario = _SCENARIOS[key]
    factors = _factors(scenario)
    shape = (512, 129) if args.smoke else scenario.shape
    if args.smoke:
        per_family = 6
        families = ("alpha101.", "alpha158.", "alpha191.", "mined.")
        factors = {
            name: builder for family in families
            for name, builder in [(n, b) for n, b in factors.items() if n.startswith(family)][:per_family]
        }
    source = market_zoo(args.data_dir, shape)
    slices = {"all": (0, shape[0]), "first": (0, shape[0] // 2), "second": (shape[0] // 2, shape[0])}
    # Match the v1.8 factor benchmark windows. Operators contribute only
    # finite daily scores and some factors have a lookback beyond mid-panel.
    options = {"metrics": scenario.metrics, "slices": slices, "warmup_bars": 0}
    started = perf_counter()
    with _single_data(source) as data:
        reference = sdv.eval_factors(factors, data.fwd_ret, data=data, reuse_factor_stages=False,
                                     **options).summary.cpu().numpy()
    torch.cuda.empty_cache()
    row = {"scenario": key, "shape": shape, "single_sec": perf_counter() - started, "runs": {}}
    matrix = (("float64", True), ("float32", True)) if precision else (("float64", False), ("float64", True))
    for dtype, reuse in matrix:
        with sample_vram() as samples:
            result = sdv.cluster_eval_factors(
                factors, source, num_gpus=args.gpus, reuse_factor_stages=reuse, config=sdv.CompileConfig(compute_dtype=dtype),
                worker_memory_fractions=fractions, placement="local", record_kernel_spills=True, **options,
            )
            sleep(0.4)
        stats = _stats(result, _physical_evidence(samples, result.worker_stats))
        if dtype == "float64":
            cross_arch = len({worker["arch"] for worker in result.worker_stats} | {device_profile(0).arch}) > 1
            stats["comparison"] = _compare(reference, result.summary, scenario.metrics, cross_arch=cross_arch)
            stats["pass"] &= all(item["pass"] for item in stats["comparison"].values())
            reference64 = result.summary
        else:
            stats["precision_difference"] = _precision_difference(reference64, result.summary)
        row["runs"][dtype if precision else "reuse" if reuse else "baseline"] = stats
    baseline, improved = row["runs"].values()
    row["speedup"] = baseline["seconds"] / improved["seconds"]
    row["dispatch_speedup"] = baseline["dispatch_sec"] / improved["dispatch_sec"]
    row["pass"] = all(stats["pass"] for stats in row["runs"].values())
    return row


def _precision_grid(args, strategy):
    shapes = SMOKE_SHAPES if args.smoke else FULL_SHAPES
    shape = shapes[strategy.tier]
    axes = {name: values[:2] if args.smoke else values for name, values in strategy.axes.items()}
    source = market_source(args.data_dir, strategy.tier, shapes)
    high, high_stats = _grid_result(args, strategy, source, axes, shape, dtype="float64")
    low, low_stats = _grid_result(args, strategy, source, axes, shape, dtype="float32")
    return {"strategy": strategy.key, "shape": shape, "float64": high_stats, "float32": low_stats,
            "speedup": high.elapsed_sec / low.elapsed_sec,
            "precision_difference": _precision_difference(high.summary, low.summary),
            "pass": high_stats["pass"] and low_stats["pass"]}


def run(args):
    import ray

    if torch.cuda.device_count() < args.gpus:
        raise RuntimeError(f"Requested {args.gpus} GPUs, found {torch.cuda.device_count()}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source = source_manifest()
    (args.out_dir / f"{STEM}_source.sha256").write_text(source, encoding="utf-8")
    payload = {"source_sha256": sha256(source.encode()).hexdigest(), "scale": "smoke" if args.smoke else "full",
               "torch": torch.__version__, "triton": triton.__version__, "gpus": args.gpus,
               "limited_fractions": args.limited_fractions, "tests": {}}

    def checkpoint():
        write_json(args.out_dir / f"{STEM}_summary.json", payload)
        lines = [f"Sandevistan v1.9 | {payload['scale']} | {args.gpus} GPUs", f"Source {payload['source_sha256']}"]
        for test, rows in payload["tests"].items():
            lines.extend(f"{test} {name} {'PASS' if row.get('pass') else 'FAIL'}"
                         + (f" {row['error']}" if "error" in row else "") for name, row in rows.items())
        calibration = payload["tests"].get("T1", {}).get("calibration", {})
        for device in calibration.get("devices", ()):
            lines.append(f"T1 {device['device']['name']} | cold {device['cold_profile_ms']:.2f} ms | "
                         f"warmed timing {device['warmed_measurement_ms']:.2f} ms | "
                         f"cache hit {device['cache_hit_ms']:.3f} ms")
        startup = payload["tests"].get("T1", {}).get("cold_start", {})
        for device in startup.get("devices", ()):
            lines.append(f"T1 {device['device']['name']} | dispatch {device['dispatch_ms']:.3f} ms | "
                         f"cold workloads {device['cold_start_ms']:.2f} ms | "
                         f"calibration calls {device['calibration_calls']}")
        (args.out_dir / f"{STEM}_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def record(test, name, function, *positional, **keywords):
        print(f"{test} {name}", flush=True)
        try:
            row = function(*positional, **keywords)
        except Exception as error:
            row = {"pass": False, "error": str(error), "traceback": traceback.format_exc()}
        payload["tests"].setdefault(test, {})[name] = row
        checkpoint()

    if "T1" in args.tests:
        def measure_t1():
            rows = (_startup if args.t1_startup else _tune)(args.gpus)
            return {"devices": rows, "pass": all(row["pass"] for row in rows)}

        record("T1", "cold_start" if args.t1_startup else "calibration", measure_t1)
    owns_ray = any(test != "T1" for test in args.tests) and not ray.is_initialized()
    if owns_ray:
        ray.init(include_dashboard=False)
    profiles = [("default", None)]
    if args.limited_fractions:
        profiles.append(("limited", args.limited_fractions))
    try:
        for key in ("S01", "S15a"):
            if "T2" in args.tests:
                record("T2", key, _grid_case, args, GRID_CASES[key], False, fractions=None)
        if "T3" in args.tests:
            for profile, fractions in profiles:
                for key, strategy in GRID_CASES.items():
                    record("T3", f"{profile}.{key}", _grid_case, args, strategy, True, fractions=fractions)
        if "T4" in args.tests:
            for profile, fractions in profiles:
                for key in ("B1", "B2"):
                    record("T4", f"{profile}.{key}", _factor_case, args, key, fractions=fractions)
        if "T5" in args.tests:
            for key in ("S01", "S09"):
                record("T5", key, _precision_grid, args, GRID_CASES[key])
            record("T5", "B1", _factor_case, args, "B1", precision=True)
    finally:
        if owns_ray:
            ray.shutdown()
    payload["source_unchanged"] = source == source_manifest()
    payload["pass"] = payload["source_unchanged"] and all(row["pass"] for rows in payload["tests"].values()
                                                          for row in rows.values())
    checkpoint()
    return int(not payload["pass"])


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--allow-single-gpu", action="store_true", help="Allow single-card smoke checks")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--t1-startup", action="store_true",
                        help="Measure first workloads through the normal dispatch path instead of the calibration sweep")
    parser.add_argument("--tests", nargs="+", choices=("T1", "T2", "T3", "T4", "T5"),
                        default=("T1", "T2", "T3", "T4", "T5"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "cache" / STEM)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--limited-fractions", type=float, nargs="+",
                        help="Run additional cases with these actual worker CUDA allocator limits")
    args = parser.parse_args(argv)
    if args.gpus < 1 or (args.gpus == 1 and not (args.allow_single_gpu and args.smoke or args.tests == ["T1"])):
        parser.error("Use two GPUs for the full matrix or --smoke --allow-single-gpu for local verification")
    if args.limited_fractions and (len(args.limited_fractions) != args.gpus
                                  or any(not 0 < value <= 1 for value in args.limited_fractions)):
        parser.error("Supply one memory fraction in (0, 1] for each GPU")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
