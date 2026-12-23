"""Isolated experiment C transport and native scoring A/B benchmark."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time

import numpy as np

import run_c_benchmark as c
from remote_scalar_kernels import append_summary


PREFIX = "C_Remote_AB"
MODES = ("baseline", "batch32", "scalar", "combined")
CURVES = ("gain", "draw", "daily", "turnover", "ic", "rankIc")
TIERS = (32_768, 100_000)


@contextmanager
def experiment_engine():
    from sandevistan import _remote_batch, _remote_period_grid
    from studio import engine

    original_evaluate = engine.evaluate
    original_rows = engine._rows
    original_build = _remote_period_grid.build_tiled_program
    original_limit = _remote_batch._SCORE_LIMIT
    scalar = False

    def build(worker, plan, prepared, split, config, data, start, portfolio, **options):
        program, slots, outputs = original_build(
            worker, plan, prepared, split, config, data, start, portfolio, **options
        )
        if scalar:
            days = len(data.fwd_ret) - start
            if (days != 440 or portfolio.mode != "top_k"
                    or set(outputs) != {"gross", "turnover", "ic", "rank_ic"}):
                raise ValueError("The scalar prototype only supports the experiment C portfolio window")
            outputs = append_summary(program, outputs, days, portfolio)
        return program, slots, outputs

    def rows(result, start, indices, formula, dates, *, binary=False):
        if isinstance(result, np.ndarray):
            assert scalar and result.shape == (len(indices), len(c.METRIC_KEYS)) and result.dtype == np.float64
            for index, values in zip(indices, result.tolist(), strict=True):
                yield {"id": index, "params": formula.combos[index],
                       "metrics": {key: value if math.isfinite(value) else None
                                   for key, value in zip(c.METRIC_KEYS, values, strict=True)}}
        else:
            yield from original_rows(result, start, indices, formula, dates, binary=binary)

    def evaluate(cfg, ordinal, *args, **kwargs):
        nonlocal scalar
        tag, mode, _ = cfg["name"].split("/")
        assert tag == PREFIX and mode in MODES
        remote = kwargs.get("package") is not None
        scalar = remote and mode in ("scalar", "combined")
        if remote and mode in ("batch32", "combined"):
            _remote_batch._SCORE_LIMIT = 32
        try:
            return original_evaluate(cfg, ordinal, *args, **kwargs)
        finally:
            scalar = False
            _remote_batch._SCORE_LIMIT = original_limit

    engine.evaluate = evaluate
    engine._rows = rows
    _remote_period_grid.build_tiled_program = build
    try:
        yield
    finally:
        engine.evaluate = original_evaluate
        engine._rows = original_rows
        _remote_period_grid.build_tiled_program = original_build


original_lane = c._lane_process_main


def experiment_lane(*args):
    with experiment_engine():
        original_lane(*args)


def config(tier, tag):
    return c.make_studio_cfg(tier["window"], tier["period"], tier["weight"], name=tag)


def bit_mismatches(actual, expected):
    assert actual.dtype == expected.dtype == np.float64 and actual.shape == expected.shape
    return actual.view(np.uint64) != expected.view(np.uint64)


def replay_curves(n, tier, sync, reference, metrics, destination, session):
    from studio import engine

    best = np.argsort(-metrics[:, 3], kind="stable")[:10]
    with np.load(reference / "artifacts" / f"1gpu_{n}_summary.npz", allow_pickle=False) as old:
        best_ids = old["param_ids"][best]
    with np.load(reference / "artifacts" / f"1gpu_{n}_top10_curves.npz", allow_pickle=False) as old:
        assert np.array_equal(best_ids, old["param_ids"])
        originals = {key: old[key] for key in CURVES}
    pending = [sorted(map(int, best))]
    emitted = {}

    def pull(_):
        return pending.pop() if pending else []

    def emit(**message):
        for row in message.get("batch", ()):
            assert row["id"] not in emitted
            emitted[row["id"]] = row

    start = time.perf_counter()
    info = engine.evaluate(config(tier, f"C_Remote_Replay_{n}"), 0, shard=[1, 2],
                           package=c._make_remote_package(sync), pull=pull, emit=emit,
                           binary_curves=True, session=session)
    elapsed = time.perf_counter() - start
    assert set(emitted) == set(best)
    replay = {key: np.stack([emitted[i]["curves"][key] for i in best]) for key in CURVES}
    replay_metrics = np.asarray([[emitted[i]["metrics"][key] for key in c.METRIC_KEYS] for i in best],
                                dtype=np.float64)
    diffs = {key: int(np.count_nonzero(bit_mismatches(replay[key], originals[key]))) for key in CURVES}
    stats = {"combos": n, "top10": best_ids.tolist(), "elapsed": elapsed, "transfer": info["transfer"],
             "curve_value_count": sum(v.size for v in replay.values()), "curve_bit_mismatches": diffs,
             "metric_bit_mismatches": int(np.count_nonzero(bit_mismatches(replay_metrics, metrics[best])))}
    assert not any(diffs.values()) and not stats["metric_bit_mismatches"], stats
    np.savez(destination / f"replay-{n}.npz", param_ids=best_ids, **replay)
    return stats


def main():
    from studio.resident import Session

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())["tiers"]
    sync = json.loads((args.reference / "market_sync.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    c._lane_process_main = experiment_lane
    cluster = c.DualGPUCluster(sync)
    rows = []

    def run(n, mode):
        tier = manifest[str(n)]
        return cluster.run_job(config(tier, f"{PREFIX}/{mode}/{n}"), n, len(tier["weight"]), poll_remote_mem=True)

    try:
        # Warm both native program formats, then use the same persistent workers.
        run(1024, "baseline")
        run(1024, "combined")
        for n in ((1024,) if args.pilot else TIERS):
            with np.load(args.reference / "artifacts" / f"1gpu_{n}_summary.npz", allow_pickle=False) as saved:
                reference_ids, reference_metrics = saved["param_ids"], saved["metrics"]
            for mode in MODES:
                print(f"START {mode} {n:,}", flush=True)
                metrics, info = run(n, mode)
                wrong = bit_mismatches(metrics, reference_metrics)
                by_metric = {key: int(count) for key, count in zip(c.METRIC_KEYS, wrong.sum(0), strict=True)}
                path = args.out / f"{mode}-{n}.npz"
                start = time.perf_counter()
                np.savez(path, param_ids=reference_ids, metrics=metrics)
                with np.load(path, allow_pickle=False) as saved:
                    assert np.array_equal(saved["param_ids"], reference_ids)
                    assert not bit_mismatches(saved["metrics"], metrics).any()
                readback = time.perf_counter() - start
                local, remote = info["lanes"]
                moved = remote["transfer"]["received"]
                remote_count = remote["combos_done"]
                payload_size = 128 if mode in ("scalar", "combined") else 440 * 4 * 8
                payload = remote_count * payload_size
                row = {"mode": mode, "combos": n, "elapsed": info["eval_s"] + readback,
                       "calc_s": info["eval_s"], "save_readback_s": readback,
                       "metric_mismatches": int(wrong.sum()), "mismatches_by_metric": by_metric,
                       "remote_metric_payload_bytes": payload, "remote_received_bytes": moved, "execution": info}
                rows.append(row)
                (args.out / "timings.json").write_text(json.dumps(rows, indent=2) + "\n")
                print(f"DONE {mode} {n:,}: {row['elapsed']:.3f}s, remote={remote_count:,}, "
                      f"received={moved:,} bytes, differing={row['metric_mismatches']}, "
                      f"score batch max={remote['transfer'].get('scoreMaxCombinations', 0)}", flush=True)
                assert local["combos_done"] > 0 and remote_count > 0 and local["combos_done"] + remote_count == n
                assert remote["periodExecution"]["periodProgramBuilds"] == 1 and moved >= payload
                if mode in ("scalar", "combined"):
                    assert moved < remote_count * 512 + 1_048_576, row
                assert not wrong.any(), by_metric
    finally:
        cluster.close()

    if not args.pilot:
        replays = []
        with Session() as session:
            for n in TIERS:
                with np.load(args.out / f"combined-{n}.npz", allow_pickle=False) as saved:
                    metrics = saved["metrics"]
                replays.append(replay_curves(n, manifest[str(n)], sync, args.reference, metrics, args.out, session))
        (args.out / "replay.json").write_text(json.dumps(replays, indent=2) + "\n")
    print("PASS all remote transport experiments", flush=True)


if __name__ == "__main__":
    main()
