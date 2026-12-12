"""Run the production grids in one driver and one Ray session."""

from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import asdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import sleep
import gc
import json
import traceback

import numpy as np
import torch

import sandevistan as sdv
from sandevistan.cluster import _load_device_data, _mapping_manifest, _summary
from benchmarks.bench_2x_a100_40g import _prepare_data
from benchmarks.stress.strategies_grid import STRATEGIES


MIB = 1024**2
MAX_PEAK_MIB = 34_000
FULL_SHAPES = {"daily": (1523, 5718), "5m": (73104, 5718), "mtf": (12000, 2048)}
SMOKE_SHAPES = {"daily": (256, 67), "5m": (256, 74), "mtf": (512, 63)}
PORTFOLIO = {"long_short", "top_k"}


def write_json(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def rss_mib():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("Cannot sample driver RSS")


@contextmanager
def monitor_rss():
    observed = [rss_mib(), 0.0]
    stop = Event()

    def sample():
        while not stop.wait(0.025):
            observed[1] = max(observed[1], rss_mib())

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield observed
    finally:
        stop.set()
        thread.join()
        observed[1] = max(observed[1], observed[0], rss_mib())


def gpu_settled_mib(devices):
    """Measure device occupancy after actor teardown and driver cache release."""
    for index in range(devices):
        torch.cuda.synchronize(index)
    gc.collect()
    torch.cuda.empty_cache()
    loads = []
    for _ in range(3):
        loads.append([(total - free) / MIB for free, total in
                      (torch.cuda.mem_get_info(index) for index in range(devices))])
        sleep(0.12)
    return list(map(min, zip(*loads, strict=True)))


def market_source(root, tier, shapes, locked=False):
    rows, cols = shapes[tier]
    directory = root / f"{rows}x{cols}"
    source = _prepare_data(directory, (rows, cols))
    if tier == "mtf":
        source["dates"] = (np.datetime64("2024-01-02T09:30") + np.arange(rows).astype("timedelta64[m]"))
    if locked:
        path = directory / "stress-locked-15-percent.npy"
        if not path.exists():
            rng = np.random.default_rng(1714)
            mask = np.lib.format.open_memmap(path, mode="w+", dtype=bool, shape=(rows, cols))
            for start in range(0, rows, 128):
                stop = min(rows, start + 128)
                mask[start:stop] = rng.random((stop - start, cols), dtype=np.float32) >= 0.15
            mask.flush()
        source["tradable_mask"] = path
    return source


def sampled_grid(axes, limit):
    sizes = tuple(len(axis) for axis in axes.values())
    count = min(limit, int(np.prod(sizes, dtype=np.int64)))
    coordinates = np.unravel_index(np.arange(count), sizes)
    return {name: np.asarray(axis)[index] for (name, axis), index in zip(axes.items(), coordinates, strict=True)}


def max_error(left, right):
    left, right = np.broadcast_arrays(left, right)
    if not np.array_equal(np.isfinite(left), np.isfinite(right)):
        raise AssertionError("Finite masks differ between execution paths")
    mask = np.isfinite(left)
    return float(np.max(np.abs(left[mask] - right[mask]), initial=0))


def _talib_values(key, panel, params):
    import talib

    close, opening, high, low = (panel[field] for field in ("close", "open", "high", "low"))

    def per_column(function, *arrays, **kwargs):
        return np.stack([function(*column, **kwargs) for column in zip(*(a.T for a in arrays), strict=True)], axis=1)

    if key == "S01":
        def hist(values):
            return talib.MACD(values, fastperiod=int(params["fast"]), slowperiod=int(params["slow"]),
                              signalperiod=int(params["signal"]))[2]
        return per_column(hist, close)
    if key == "S02":
        rsi = per_column(talib.RSI, close, timeperiod=int(params["rsi"]))
        ema = per_column(talib.EMA, close, timeperiod=int(params["smooth"]))
        return np.where(rsi < params["limit"], close / ema - 1, (rsi - 50) / 100) * params["gain"]
    if key == "S03":
        atr = per_column(talib.ATR, high, low, close, timeperiod=int(params["period"]))
        lag = np.full_like(close, np.nan)
        lag[3:] = close[:-3]
        return params["gain"] * (close / lag - 1) / (atr / close + params["floor"])
    if key == "S05":
        middle = per_column(talib.SMA, close, timeperiod=20)
        width = per_column(talib.STDDEV, close, timeperiod=20) * (params["upper"] + params["lower"])
        return (middle - close) / (width + 1e-5) + params["tilt"] * (close / middle - 1)
    if key == "S14":
        mean = per_column(talib.EMA, close, timeperiod=int(params["period"]))
        return (close / mean - 1) + params["gap"] * (close / opening - 1) + params["volume"] * panel["volume"] / 1e6
    raise KeyError(key)


def _pandas_values(key, panel, params):
    import pandas as pd

    close, opening = (panel[field] for field in ("close", "open"))
    volume = panel["volume"]
    if key == "S09":
        # Compute the score with the declared FP32 operations. Intermediate
        # rounding can create or break ties before either independent rank.
        close, opening, high, low = (panel[name].astype(np.float32) for name in ("close", "open", "high", "low"))
        candle = (close - opening) / (high - low)
        delayed = pd.DataFrame(close).shift(180).to_numpy()
        signal = (close / delayed - np.float32(1)) + np.float32(params["tilt"]) * candle
        liquid = np.where(volume >= np.float32(params["min_volume"]), signal, np.float32(np.nan))
        rank = pd.DataFrame(liquid).rank(axis=1, pct=True).to_numpy(dtype=np.float32)
        eligible = np.where(rank > np.float32(params["exclude"]), liquid, np.float32(np.nan))
        return -pd.DataFrame(eligible).rank(axis=1, pct=True).to_numpy(dtype=np.float32)
    if key == "S10":
        anchor = pd.DataFrame(close).shift(5).to_numpy()
        raw = (close / anchor - 1 + params["body"] * (close / opening - 1)).astype(np.float32).astype(np.float64)
        median = np.nanmedian(raw, axis=1, keepdims=True)
        mad = np.nanmedian(np.abs(raw - median), axis=1, keepdims=True)
        clipped = np.where(mad > 0, np.clip(raw, median - 3 * mad, median + 3 * mad), raw).astype(np.float32)
        frame = pd.DataFrame(clipped.astype(np.float64))
        z = frame.sub(frame.mean(axis=1), axis=0).div(frame.std(axis=1, ddof=0), axis=0).to_numpy(dtype=np.float32)
        mass = np.nansum(np.abs(z).astype(np.float64), axis=1, keepdims=True)
        scaled = (z * (params["scale"] / np.where(mass > 0, mass, np.nan))).astype(np.float32)
        return scaled + params["volume"] * volume / 1e6
    raise KeyError(key)


def _reference_backtest():
    path = Path(__file__).resolve().parents[2] / "tests" / "_v15_backtest_reference.py"
    spec = spec_from_file_location("sdv_stress_backtest_reference", path)
    module = module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.backtest_numpy


def _external(strategy, source, expr, params, config, portfolio, warmup, cluster_scores):
    key = strategy.key
    if key not in {"S01", "S02", "S03", "S05", "S09", "S10", "S14"}:
        return None
    spec = {name: [values[0].item()] for name, values in params.items()}
    scalars = {name: values[0] for name, values in spec.items()}
    panel = {name: np.load(path, mmap_mode="r").astype(np.float64) for name, path in source["inputs"].items()}
    with np.errstate(all="ignore"):
        expected = (_pandas_values if key in {"S09", "S10"} else _talib_values)(key, panel, scalars)
    actual = sdv.compute_grid(expr, spec, config=config)[0].cpu().numpy()
    error = max_error(actual[warmup:], expected[warmup:])
    tolerance = 5e-4 if key in {"S01", "S02", "S03", "S05", "S10", "S14"} else 1e-5
    if error > tolerance:
        raise AssertionError(f"{key} independent factor reference max error {error:g} exceeds {tolerance:g}")
    evidence = {"oracle": "Pandas/NumPy" if key in {"S09", "S10"} else "TA-Lib/NumPy", "factor_max_abs": error,
                "factor_tolerance": tolerance, "sampled_parameters": scalars}
    if key in {"S10", "S14"}:
        options = asdict(portfolio)
        mask = source.get("tradable_mask")
        if mask is not None:
            options["tradable_mask"] = np.load(mask, mmap_mode="r")[warmup:]
        result = _reference_backtest()(actual[warmup:], np.load(source["fwd_ret"], mmap_mode="r")[warmup:], **options)
        position = next(idx for idx, metric in enumerate(strategy.metrics) if metric in PORTFOLIO)
        sharpe_error = max_error(result.summary["all"].sharpe, cluster_scores[0, 0, position])
        if sharpe_error >= 1e-5:
            raise AssertionError(f"{key} independent backtest Sharpe differs by {sharpe_error:g}")
        evidence["sharpe_max_abs"] = sharpe_error
    return evidence


def compare_sample(strategy, axes, source, scores, portfolio, mask_path, sample_size, online, cluster_batch):
    # Neutralization shares factorizations within the numerical batch. Match
    # batch shape when testing distribution independently of solve rounding.
    width = cluster_batch if strategy.key == "S12" else 4
    complete = ((sample_size + width - 1) // width) * width if strategy.key == "S12" else sample_size
    params = sampled_grid(axes, complete)
    with TemporaryDirectory(prefix="stress-reference-") as scratch:
        data = _load_device_data(_mapping_manifest(source, Path(scratch)))
    expr = strategy.builder(data)
    warmup = sdv.infer_lookback(expr, {name: [max(axis)] for name, axis in axes.items()})
    opts = {"metrics": strategy.metrics, "warmup_bars": warmup, "portfolio_config": portfolio,
            "tradable_mask": data.tradable_mask if mask_path is not None else None,
            "param_chunk_size": width, "aligned_params": True,
            "fuse_online_ic": online}
    active = sdv.CompileConfig(compute_dtype="float32")
    disabled = sdv.CompileConfig(compute_dtype="float32", reuse_param_subgraphs=False)
    single = sdv.grid_search(expr, params, data.fwd_ret, config=active, **opts)
    baseline = sdv.grid_search(expr, params, data.fwd_ret, config=disabled, **opts)
    one = _summary(single, strategy.metrics, ("all",))[:sample_size]
    off = _summary(baseline, strategy.metrics, ("all",))[:sample_size]
    reference = scores[:len(one)]
    errors = {metric: max_error(one[..., idx], reference[..., idx]) for idx, metric in enumerate(strategy.metrics)}
    for metric, diff in errors.items():
        limit = 1e-5 if metric in PORTFOLIO else 1e-6
        if diff >= limit:
            raise AssertionError(f"{strategy.key} single vs cluster {metric} {diff:g} exceeds {limit:g}")
    optimized = max_error(one, off)
    if not np.array_equal(one.view(np.uint32), off.view(np.uint32)):
        raise AssertionError(f"{strategy.key} changed bits under parameter reuse, max error {optimized:g}")
    external = _external(strategy, source, expr, params, active, portfolio, warmup, reference)
    return {"sample": len(one), "single_batch": width, "single_vs_cluster": errors, "reuse_max_abs": optimized,
            "reuse_bitwise": True, "external": external}


def _report(payload):
    lines = ["Sandevistan v1.7 grid endurance", f"Source manifest SHA-256 {payload['source_sha256']}",
             f"Scale {payload['scale']}  |  CUDA workers {payload['gpus']}",
             f"Passing combinations {sum(row.get('combinations', 0) for row in payload['workloads'] if row['status'] == 'PASS')}",
             "All workloads share one driver and one Ray session. Each API call retires its worker actors.", ""]
    for row in payload["workloads"]:
        lines.extend((f"{row['key']} {row['status']} {row['label']}", json.dumps(row, ensure_ascii=False), ""))
    if "end_occupancy_mib" in payload:
        lines.append(f"Baseline GPU occupancy MiB {payload['baseline_occupancy_mib']}, settled end {payload['end_occupancy_mib']}")
    return "\n".join(lines) + "\n"


def run(args):
    import ray
    from benchmarks.stress.fuzz_ast import _cuda_allocations, _warm_cuda_libraries

    if args.gpus < 1 or torch.cuda.device_count() < args.gpus:
        raise RuntimeError(f"Requested {args.gpus} GPUs, visible {torch.cuda.device_count()}")
    shapes = SMOKE_SHAPES if args.smoke else FULL_SHAPES
    chosen = set(args.strategies or (strategy.key for strategy in STRATEGIES))
    selected = [s for s in STRATEGIES if s.key in chosen or s.key.startswith("S15") and "S15" in chosen]
    if not selected or chosen - {s.key for s in STRATEGIES} - {"S15"}:
        raise ValueError("Unknown or empty strategy selection")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = args.out_dir / "v1.7_stress_grid_endurance_report.txt"
    json_path = args.out_dir / "v1.7_stress_grid_endurance.json"
    devices = [torch.device("cuda", i) for i in range(args.gpus)]
    for device in devices:
        _warm_cuda_libraries(device)
    baseline_allocated = [_cuda_allocations(device)["other_bytes"] for device in devices]
    payload = {"source_sha256": args.source_sha256, "scale": "smoke" if args.smoke else "full",
               "gpus": args.gpus, "workloads": [], "baseline_occupancy_mib": gpu_settled_mib(args.gpus),
               "baseline_adjusted_driver_cuda_bytes": baseline_allocated}

    def checkpoint():
        write_json(json_path, payload)
        report.write_text(_report(payload), encoding="utf-8")

    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(include_dashboard=False)
    try:
        for strategy in selected:
            row = {"key": strategy.key, "label": strategy.label, "shape": shapes[strategy.tier]}
            payload["workloads"].append(row)
            row["status"] = "RUNNING"
            checkpoint()
            print(f"{strategy.key} {strategy.label}", flush=True)
            try:
                axes = {name: values[:2] if args.smoke else values for name, values in strategy.axes.items()}
                source = market_source(args.data_dir, strategy.tier, shapes, strategy.key == "S14")
                portfolio = strategy.portfolio(shapes[strategy.tier][1])
                path = args.out_dir / "s16_summary.npy" if strategy.key == "S16" else None
                with monitor_rss() as rss:
                    result = sdv.cluster_grid_search(
                        strategy.builder, axes, source, metrics=strategy.metrics, num_gpus=args.gpus,
                        micro_batch_size=strategy.micro_batch_size,
                        config=sdv.CompileConfig(compute_dtype="float32"), portfolio_config=portfolio,
                        fuse_online_ic=True if strategy.online else "auto",
                        out_memmap_path=str(path) if path else None,
                    )
                peak = max(w["peak_vram_mb"] for w in result.worker_stats)
                if peak > MAX_PEAK_MIB or sum(w["combos_done"] for w in result.worker_stats) != result.total_combos:
                    raise AssertionError(f"Bad worker accounting or peak allocation {peak:.2f} MiB")
                scores = result.summary.reshape(result.total_combos, 1, len(strategy.metrics))
                if not np.isfinite(scores).all():
                    raise AssertionError("The grid contains nonfinite metric summaries")
                if path is not None:
                    reopened = np.load(path, mmap_mode="r", allow_pickle=False)
                    if not isinstance(reopened, np.memmap) or not np.array_equal(reopened, result.summary) or rss[1] - rss[0] >= 500:
                        raise AssertionError("S16 exceeded the RSS gate or failed the memmap round trip")
                    del reopened
                row.update(combinations=result.total_combos, seconds=result.elapsed_sec,
                           combos_per_second=result.throughput_combos_per_sec, peak_mib=peak,
                           driver_rss_increment_mib=rss[1] - rss[0], workers=result.worker_stats)
                if strategy.key <= "S14" and args.sample:
                    row["comparison"] = compare_sample(strategy, axes, source, scores, portfolio,
                                                       source.get("tradable_mask"), args.sample, strategy.online,
                                                       min(w["micro_batch_size"] for w in result.worker_stats))
                del scores, result
                row["status"] = "PASS"
            except Exception as exc:
                row.update(status="FAIL", reason=str(exc), traceback=traceback.format_exc())
            row["settled_device_occupancy_mib"] = gpu_settled_mib(args.gpus)
            row["adjusted_driver_cuda_bytes"] = [_cuda_allocations(device)["other_bytes"] for device in devices]
            checkpoint()
            print(f"{strategy.key} {row['status']} {row.get('seconds', '')} {row.get('reason', '')}", flush=True)
    finally:
        if owns_ray:
            ray.shutdown()
    payload["end_occupancy_mib"] = gpu_settled_mib(args.gpus)
    payload["end_growth_mib"] = [after - before for before, after in
                                 zip(payload["baseline_occupancy_mib"], payload["end_occupancy_mib"], strict=True)]
    payload["driver_cuda_growth_bytes"] = [_cuda_allocations(device)["other_bytes"] - baseline for device, baseline in
                                          zip(devices, baseline_allocated, strict=True)]
    checkpoint()
    return int(any(row["status"] != "PASS" for row in payload["workloads"]) or max(payload["driver_cuda_growth_bytes"]) > 0)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--source-sha256", default="unsealed")
    parser.add_argument("--gpus", type=int, default=2)
    parser.add_argument("--strategies", nargs="+")
    parser.add_argument("--sample", type=int, default=64)
    parser.add_argument("--smoke", action="store_true")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
