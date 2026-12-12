"""Per-factor mathematical checks and dual-GPU throughput for the factor zoo."""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch
import gc
import json
import traceback
import warnings

import numpy as np
import torch
from triton.runtime.jit import JITFunction

import sandevistan as sdv
from sandevistan.cluster import _load_device_data, _mapping_manifest, _summary
from benchmarks.bench_2x_a100_40g import _prepare_data
from benchmarks.stress.run_grid_endurance import MAX_PEAK_MIB, max_error, write_json


FIELDS = ("open", "high", "low", "close", "volume", "vwap", "returns", "cap",
          "sector", "industry", "subindustry", "bench_open", "bench_close", "amount")
LABELS = {"sector": 6, "industry": 13, "subindustry": 27}
FAMILIES = ("alpha101", "alpha158", "alpha191")
MIN_FULL_FACTORS = 434


def _market_extras(base, previous, ids, bench_index):
    close, opening, high, low, volume = (base[name] for name in ("close", "open", "high", "low", "volume"))
    lag = np.concatenate((previous, close[:-1]), axis=0)
    vwap = (opening + high + low + close) / np.float32(4)
    benchmark = (100.0 + 2.0 * np.sin(bench_index / 7) + 0.025 * bench_index)[:, None]
    return {"vwap": vwap, "amount": vwap * volume, "returns": close / lag - 1.0,
            "cap": close * (np.float32(1e6) + np.float32(15000) * ids),
            "bench_open": benchmark * (1.0 + 0.003 * np.cos(bench_index / 11)[:, None]),
            "bench_close": benchmark, **{name: ids % count for name, count in LABELS.items()}}


def oracle_panels(seed=1700, shape=(256, 64)):
    rows, cols = shape
    rng = np.random.default_rng(seed)
    drift = rng.normal(0.04, 0.8, shape).cumsum(axis=0)
    close = 100 + rng.uniform(-12, 12, cols) + drift + 1.6 * np.sin(np.arange(rows)[:, None] / 7.0)
    opening = close + rng.uniform(-1.5, 1.5, shape)
    high = np.maximum(close, opening) + rng.uniform(0.18, 1.6, shape)
    low = np.minimum(close, opening) - rng.uniform(0.18, 1.6, shape)
    volume = rng.uniform(0.12, 2.5, shape) * 1e5
    base = {name: values.astype(np.float32) for name, values in
            (('open', opening), ('high', high), ('low', low), ('close', close), ('volume', volume))}
    # Fixed local market disruptions leave enough valid history to exercise long windows.
    if rows > 30 and cols > 7:
        for values in base.values():
            values[10:13, 0] = np.nan
        base["volume"][18:20, 1] = 0
        for name in ("open", "high", "low", "close"):
            base[name][23, 2:5] = 109.0
        base["volume"][25, 4:8] = 50000.0
    with np.errstate(all="ignore"):
        extra = _market_extras(base, np.full((1, cols), np.nan, dtype=np.float32),
                               np.arange(cols, dtype=np.float32), np.arange(rows, dtype=np.float32))
    return {name: np.broadcast_to(values, shape).astype(np.int32 if name in LABELS else np.float32, copy=True)
            for name, values in (base | extra).items()}


def _recurring_liquidity_panel(panels):
    # Alpha096 needs three-bar price and liquidity rankings to vary repeatedly.
    # Keep the common panel and introduce that pattern on one liquid instrument.
    panel = {key: value.copy() for key, value in panels.items()}
    time = np.arange(len(panel["close"]), dtype=np.float64)
    cycle = np.sin(time * (6 * np.pi / 7))
    close = 100 + 2 * cycle + 0.001 * time
    for name, offset in (("close", 0), ("open", .1), ("high", .4), ("low", -.3)):
        panel[name][:, -1] = close + offset
    vwap = sum(panel[key][:, -1] for key in ("open", "high", "low", "close")) / 4
    volume = 12e6 * (1 + .25 * cycle) / vwap
    for name, values in (("vwap", vwap), ("volume", volume), ("amount", volume * vwap), ("cap", close * 1e6)):
        panel[name][:, -1] = values
    panel["returns"][0, -1] = np.nan
    panel["returns"][1:, -1] = panel["close"][1:, -1] / panel["close"][:-1, -1] - 1
    return panel


def market_zoo(root, shape):
    rows, cols = shape
    folder = root / f"{rows}x{cols}"
    source = _prepare_data(folder, shape)
    keys = set(FIELDS) - set(source["inputs"])
    paths = {key: folder / f"zoo-v2-{key}.npy" for key in sorted(keys)}
    ready = folder / "zoo-v2-ready"
    if not ready.is_file() or not all(path.exists() for path in paths.values()):
        fields = {key: np.load(path, mmap_mode="r") for key, path in source["inputs"].items()}
        targets = {key: np.lib.format.open_memmap(path, mode="w+", shape=shape,
                                                 dtype=np.int32 if key in LABELS else np.float32)
                   for key, path in paths.items()}
        ids = np.arange(cols, dtype=np.float32)
        for start in range(0, rows, 64):
            end = min(rows, start + 64)
            prior = fields["close"][start - 1:start] if start else np.full((1, cols), np.nan, dtype=np.float32)
            block = {key: value[start:end] for key, value in fields.items()}
            values = _market_extras(block, prior, ids, np.arange(start, end, dtype=np.float32))
            for key, target in targets.items():
                target[start:end] = values[key]
        for array in targets.values():
            array.flush()
        ready.write_text("ready\n", encoding="utf-8")
    source["inputs"].update(paths)
    return source


def libraries(selection):
    for family in selection:
        if family == "alpha101":
            from benchmarks.stress._alpha101_reference import reference
            oracle = {name: (lambda panel, builder=builder: reference(builder(
                {key: torch.from_numpy(value) for key, value in panel.items()})))
                      for name, builder in sdv.ALPHA101.items()}
            yield family, sdv.ALPHA101, oracle, {}
        elif family == "alpha158":
            from benchmarks.stress import alpha158
            yield family, alpha158.FACTORS, alpha158.REFERENCES, alpha158.UNSUPPORTED
        elif family == "alpha191":
            from benchmarks.stress import alpha191
            yield family, alpha191.FACTORS, alpha191.REFERENCES, alpha191.UNSUPPORTED


@contextmanager
def launched_kernels():
    kernels = set()
    original = JITFunction.run

    def record(kernel, *args, grid, warmup, **kwargs):
        binary = original(kernel, *args, grid=grid, warmup=warmup, **kwargs)
        if not warmup and binary is not None:
            kernels.add(binary)
        return binary

    with patch.object(JITFunction, "run", record):
        yield kernels


def _check_spills(result, kernels):
    spills = {}
    for kernel in kernels:
        if kernel.n_spills > 0:
            spills[kernel.name] = max(spills.get(kernel.name, 0), int(kernel.n_spills))
    return {**result, "pass": result["pass"] and not spills, "n_spills": max(spills.values(), default=0),
            "spill_kernels": spills, "kernels_observed": len(kernels)}


def compare(actual, expected, mode, *, round_output=True, relative_limit=3e-6, exact_mask=False):
    if actual.shape != expected.shape:
        raise ValueError(f"Reference shape {expected.shape} differs from GPU output {actual.shape}")
    # The public API stores output in FP32, including when intermediate math is FP64.
    if round_output:
        with np.errstate(over="ignore", invalid="ignore"):
            expected = np.asarray(expected, dtype=np.float32).astype(np.float64)
    actual = actual.astype(np.float64)
    mask, ref_mask = np.isfinite(actual), np.isfinite(expected)
    common = mask & ref_mask
    error = np.abs(actual[common] - expected[common])
    expected_values = np.abs(expected[common])
    relative = error / np.maximum(expected_values, 1e-30)
    tolerance = 1e-5 if mode == "float64" else 1e-4
    # Record an explicit large-result domain separately. This is the area in
    # which absolute error stops distinguishing the ratio from FP32 rounding.
    amplified = expected_values >= (100 if mode == "float64" else 1000)
    relative_ok = amplified & (relative <= relative_limit)
    conditional = np.where(relative_ok, 0.0, error)
    max_abs = float(error.max(initial=0))
    p99_abs = float(np.percentile(error, 99)) if error.size else 0.0
    normal_error = (float(conditional.max(initial=0)) if mode == "float64" else
                    float(np.percentile(conditional, 99)) if conditional.size else 0.0)
    exact_ratio = float((mask == ref_mask).mean())
    return {"max_abs_err": max_abs, "p99_abs_err": p99_abs, "max_rel_err": float(relative.max(initial=0)),
            "finite_mask_exact_ratio": exact_ratio, "common_finite": int(common.sum()),
            "shape": list(actual.shape), "normal_domain_error": normal_error,
            "amplified_points": int(np.count_nonzero(amplified & (error > tolerance))),
            "relative_accepted_points": int(np.count_nonzero((error > tolerance) & relative_ok)),
            "pass": bool(common.any() and normal_error <= tolerance and
                         exact_ratio >= (1.0 if exact_mask or mode == "float64" else .999))}


def _report(payload):
    lines = ["Sandevistan v1.7 factor zoo", f"Source manifest SHA-256 {payload['source_sha256']}",
             f"Scale {payload['scale']}",
             "Alpha101 uses the package formula registry and an independent NumPy execution oracle. Alpha158 and Alpha191 have separate NumPy/Pandas references.",
             "Both compute modes use the same FP32-representable inputs. GPU output storage is FP32.",
             "Alpha191 acceptance uses independent NumPy arithmetic with FP32 stage stores and an exact finite mask. The unrounded mathematical FP64 comparison is recorded separately.",
             "Any spill in a launched Triton or Gluon binary fails the factor and compute mode.", ""]
    for name, info in payload["families"].items():
        lines.append(f"{name} builders {info['available']} of {info['total']}, selected {info['selected']}, passed {info['passed']}")
        lines.extend(f"  {key} {value}" for key, value in info["unsupported"].items())
    lines.append("")
    if "stage1a" in payload:
        lines.extend(("Small-panel validation", json.dumps(payload["stage1a"], ensure_ascii=False), ""))
    if "cluster" in payload:
        lines.extend(("Cluster evaluation", json.dumps(payload["cluster"], ensure_ascii=False), ""))
    lines.append("Per-factor validation")
    lines.extend(json.dumps(row, ensure_ascii=False) for row in payload["factors"])
    return "\n".join(lines) + "\n"


def run(args):
    if args.gpus < 1 or torch.cuda.device_count() < args.gpus:
        raise RuntimeError(f"Requested {args.gpus} CUDA devices, visible {torch.cuda.device_count()}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"source_sha256": args.source_sha256, "scale": "smoke" if args.smoke else "full",
               "families": {}, "factors": []}
    report = args.out_dir / "v1.7_stress_factor_zoo_report.txt"
    json_path = args.out_dir / "v1.7_stress_factor_zoo.json"

    def checkpoint():
        write_json(json_path, summary)
        report.write_text(_report(summary), encoding="utf-8")

    inputs = oracle_panels(args.seed)
    cuda = {key: torch.from_numpy(values).to("cuda") for key, values in inputs.items()}
    cuda_inputs = cuda
    accepted = {}
    full_run = not (args.smoke or args.factor or args.limit is not None) and set(args.families) == set(FAMILIES)
    for family, registry, references, unsupported in libraries(args.families):
        staged_references = None
        if family == "alpha191":
            from benchmarks.stress.alpha191 import STAGED_REFERENCES

            staged_references = STAGED_REFERENCES
        keys = [name for name in registry if args.factor is None or name == args.factor]
        if args.limit is not None:
            keys = keys[:args.limit]
        elif args.smoke:
            keys = keys[:4]
        family_info = {"available": len(registry), "total": len(registry) + len(unsupported),
                       "selected": len(keys), "unsupported": unsupported, "passed": 0}
        summary["families"][family] = family_info
        for number, key in enumerate(keys, 1):
            row = {"family": family, "factor": key, "modes": {}}
            summary["factors"].append(row)
            special = family == "alpha101" and key == "alpha096"
            reference_inputs = _recurring_liquidity_panel(inputs) if special else inputs
            cuda_inputs = {name: torch.from_numpy(value).to("cuda") for name, value in reference_inputs.items()} if special else cuda
            row["panel"] = "recurring-price-and-liquidity" if special else "shared-adversarial"
            try:
                with warnings.catch_warnings(), np.errstate(all="ignore"):
                    warnings.simplefilter("ignore", RuntimeWarning)
                    golden = np.asarray(references[key](reference_inputs), dtype=np.float64)
            except Exception as exc:
                row["oracle_error"] = traceback.format_exc()
                print(f"{family}/{key} reference error {exc}", flush=True)
                continue
            for mode in ("float64", "float32"):
                result = {"compile_status": "ok"}
                row["modes"][mode] = result
                config = sdv.CompileConfig(compute_dtype=mode)
                try:
                    with launched_kernels() as kernels:
                        value = sdv.compute(registry[key](cuda_inputs), config=config)
                        actual = value.cpu().numpy()
                except Exception:
                    result.update(compile_status="error", error=traceback.format_exc(), **{"pass": False})
                    continue
                try:
                    if staged_references is None:
                        result.update(reference="independent_formula", **compare(actual, golden, mode))
                    else:
                        with np.errstate(all="ignore"):
                            staged = staged_references[key](reference_inputs, config)
                        result.update(reference="independent_fp32_staged", **compare(
                            actual, staged, mode, relative_limit=1e-6, exact_mask=True))
                        result["raw_fp64_reference"] = compare(actual, golden, mode, round_output=False)
                except Exception:
                    result.update(oracle_error=traceback.format_exc(), **{"pass": False})
                result.update(_check_spills(result, kernels))
            if all(mode["pass"] for mode in row["modes"].values()):
                accepted[f"{family}.{key}"] = registry[key]
                family_info["passed"] += 1
            if number % 20 == 0 or number == len(keys):
                print(f"{family} checked {number}/{len(keys)}, passed {family_info['passed']}", flush=True)
                checkpoint()
    del cuda, cuda_inputs
    gc.collect()
    torch.cuda.empty_cache()
    minimum = MIN_FULL_FACTORS if full_run else 1
    selected_count = sum(info["selected"] for info in summary["families"].values())
    math_pass = len(accepted) == selected_count and selected_count >= minimum
    summary["stage1a"] = {"status": "PASS" if math_pass else "FAIL", "passed": len(accepted),
                          "selected": selected_count, "minimum_factor_count": minimum}
    if not args.reference_only and not accepted:
        summary["cluster"] = {"status": "FAIL", "error": "No factor passed both comparison modes"}
    elif not args.reference_only:
        shape = (256, 67) if args.smoke else (1523, 5718)
        source = market_zoo(args.data_dir, shape)
        start, end = 0, shape[0]
        windows = {"all": (start, end), "train": (start, end // 2), "oos": (end // 2, end)}
        # Factor outputs mask their unavailable cells. A conservative graph
        # lookback would discard Alpha143's valid prefix despite its seed.
        options = {"metrics": ("ic", "rank_ic"), "slices": windows, "warmup_bars": 0,
                   "config": sdv.CompileConfig(compute_dtype="float64")}
        cluster = {"status": "RUNNING", "shape": shape, "factors": len(accepted), "warmup_bars": 0,
                   "slices": windows, "metrics": options["metrics"]}
        summary["cluster"] = cluster
        checkpoint()
        try:
            begin = monotonic()
            result = sdv.cluster_eval_factors(accepted, source, num_gpus=args.gpus, **options)
            elapsed = monotonic() - begin
            peak = max(worker["peak_vram_mb"] for worker in result.worker_stats)
            if peak > MAX_PEAK_MIB or sum(w["combos_done"] for w in result.worker_stats) != len(accepted):
                raise AssertionError("Distributed zoo VRAM or completed factor count gate failed")
            cluster.update(status="COMPARING", seconds=elapsed, factors_per_second=len(accepted) / elapsed,
                           billion_cells_per_second=len(accepted) * shape[0] * shape[1] / elapsed / 1e9,
                           peak_mib=peak, workers=result.worker_stats,
                           finite_summary_cells=int(np.isfinite(result.summary).sum()),
                           total_summary_cells=result.summary.size)
            checkpoint()
            rng = np.random.default_rng(args.seed + 2)
            selected = sorted(rng.choice(len(accepted), min(20, len(accepted)), replace=False))
            keys = tuple(accepted)
            with TemporaryDirectory(prefix="stress-zoo-single-") as scratch:
                panels = _load_device_data(_mapping_manifest(source, Path(scratch)))
            errors = {}
            for index in selected:
                expr = accepted[keys[index]](panels)
                single = sdv.grid_search(expr, {"unused": (0,)}, panels.fwd_ret, **options)
                errors[keys[index]] = max_error(result.summary[index], _summary(single, options["metrics"], windows)[0])
            cluster.update(status="PASS" if len(accepted) >= minimum and max(errors.values(), default=0) == 0 else "FAIL",
                           single_device_errors=errors)
        except Exception:
            cluster.update(status="FAIL", error=traceback.format_exc())
    checkpoint()
    return int(not math_pass or summary.get("cluster", {}).get("status") == "FAIL")


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1700)
    parser.add_argument("--source-sha256", default="unsealed")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--factor")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
