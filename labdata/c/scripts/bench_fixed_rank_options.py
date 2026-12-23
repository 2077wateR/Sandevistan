"""Compare the isolate-only FixedRanks capacity and grid-order prototypes."""

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

import run_c_benchmark as c


TIERS = (32_768, 100_000)
MODES = ("baseline", "expanded", "tiled")
TILE_PERIODS = 10
CURVES = ("gain", "draw", "daily", "turnover", "ic", "rankIc")
DAYS = 440
ROOT = Path(__file__).resolve().parent
PREFIX = "C_Cache_AB"


class CountedEntries(OrderedDict):
    def __init__(self):
        super().__init__()
        self.hits = self.misses = self.evictions = self.peak = 0

    def __contains__(self, key):
        found = super().__contains__(key)
        self.peak = max(self.peak, len(self))
        self.hits += found
        self.misses += not found
        return found

    def popitem(self, last=True):
        self.evictions += 1
        return super().popitem(last=last)


def tiled_order(cfg):
    n_windows, n_periods, n_weights = (len(axis["values"]) for axis in cfg["axes"])
    ids = np.arange(n_windows * n_periods * n_weights).reshape(n_windows, n_periods, n_weights)
    return np.concatenate([
        ids[:, start:start + TILE_PERIODS, :].ravel()
        for start in range(0, n_periods, TILE_PERIODS)
    ]).tolist()


@contextmanager
def instrument_engine():
    from sandevistan._fixed_ranks import FixedRanks
    from studio import engine

    original_init = FixedRanks.__init__
    original_evaluate = engine.evaluate

    def evaluate(cfg, ordinal, *args, **kwargs):
        tag, topology, mode, count = cfg["name"].split("/")
        assert tag == PREFIX
        count = int(count)
        warm = mode == "warm"
        remote = kwargs.get("package") is not None
        cache = None

        def count_entries(instance):
            nonlocal cache
            original_init(instance)
            cache = instance.entries = CountedEntries()

        if mode == "tiled":
            order = tiled_order(cfg)

            def remap(pull):
                def mapped(window):
                    ids = pull(window)
                    if ids is None:
                        return None
                    # A claim can straddle a tile boundary. Studio requires
                    # ascending IDs within each claim, even across tiles.
                    return sorted(order[index] for index in ids)
                return mapped

            for key in ("pull", "prefetch"):
                if kwargs.get(key) is not None:
                    kwargs[key] = remap(kwargs[key])

        if not warm:
            emit = kwargs["emit"]
            signatures = np.zeros((count, 32), dtype=np.uint8)
            seen = np.zeros(count, dtype=bool)

            def capture(**msg):
                for row in msg.get("batch", ()):
                    index = row["id"]
                    assert 0 <= index < count and not seen[index], index
                    seen[index] = True
                    digest = hashlib.sha256()
                    for key in CURVES:
                        curve = row["curves"][key]
                        assert curve.shape == (DAYS,) and curve.dtype == np.float64
                        digest.update(curve)
                    for key, value in row["periods"].items():
                        digest.update(key.encode())
                        digest.update(np.float64(value).tobytes())
                    signatures[index] = np.frombuffer(digest.digest(), dtype=np.uint8)
                emit(**msg)

            kwargs["emit"] = capture

        variable = "SDV_C_FIXED_RANK_CACHE"
        previous = os.environ.get(variable)
        os.environ[variable] = mode
        FixedRanks.__init__ = count_entries
        try:
            result = original_evaluate(cfg, ordinal, *args, **kwargs)
            if cache is not None:
                result["periodExecution"].update(
                    fixedRankHits=cache.hits, fixedRankMisses=cache.misses,
                    fixedRankEvictions=cache.evictions, fixedRankPeakSlots=max(cache.peak, len(cache)),
                    fixedRankFinalSlots=len(cache),
                )
        finally:
            FixedRanks.__init__ = original_init
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous
        if not warm:
            lane = "ssh" if remote else "local"
            np.savez(ROOT / f"{topology}-{mode}-{count}-{lane}.npz", seen=seen, signatures=signatures)
        return result

    engine.evaluate = evaluate
    try:
        yield
    finally:
        engine.evaluate = original_evaluate


original_lane = c._lane_process_main


def instrumented_lane(*args):
    with instrument_engine():
        original_lane(*args)


def read_signatures(topology, mode, count):
    collected = np.zeros((count, 32), dtype=np.uint8)
    seen = np.zeros(count, dtype=bool)
    for lane in ("local", "ssh") if topology == "dual" else ("local",):
        path = ROOT / f"{topology}-{mode}-{count}-{lane}.npz"
        with np.load(path, allow_pickle=False) as data:
            mask = data["seen"]
            assert not np.any(seen & mask), (topology, mode, count, lane)
            collected[mask] = data["signatures"][mask]
            seen |= mask
        path.unlink()
    assert seen.all(), (topology, mode, count, np.count_nonzero(seen))
    return collected


def compare_bits(first, second):
    assert first.dtype == second.dtype == np.float64 and first.shape == second.shape
    return int(np.count_nonzero(first.view(np.uint64) != second.view(np.uint64)))


def main():
    from studio.resident import Session

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true", help="Run all paths on the 1,024-group gate.")
    parser.add_argument("--resume", action="store_true", help="Reuse successful cases in this output directory.")
    args = parser.parse_args()
    tiers = json.loads(args.manifest.read_text())["tiers"]
    sync = json.loads((args.reference / "market_sync.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    c._lane_process_main = instrumented_lane
    timings_path = args.out / "timings.json"
    rows = json.loads(timings_path.read_text()) if args.resume and timings_path.exists() else []
    finished = {(row["topology"], row["mode"], row["combos"]) for row in rows
                if row["metric_bit_mismatches"] == row["curve_period_fingerprint_mismatches"] == 0}
    rows = [row for row in rows if (row["topology"], row["mode"], row["combos"]) in finished]
    selected = (1024,) if args.pilot else TIERS

    def execute(topology, run_round):
        def run(n, mode):
            tier = tiers[str(n)]
            cfg = c.make_studio_cfg(tier["window"], tier["period"], tier["weight"],
                                    name=f"{PREFIX}/{topology}/{mode}/{n}")
            return run_round(cfg, n, len(tier["weight"]))

        run(1024, "warm")
        for n in selected:
            reference_file = args.reference / "artifacts" / f"1gpu_{n}_summary.npz"
            with np.load(reference_file, allow_pickle=False) as ref:
                reference_ids, reference_metrics = ref["param_ids"], ref["metrics"]
            for mode in MODES:
                storage = args.out / f"{topology}-{mode}-{n}.npz"
                if (topology, mode, n) in finished and storage.is_file():
                    continue
                print(f"START {topology} {mode} {n:,}", flush=True)
                values, data = run(n, mode)
                signatures = read_signatures(topology, mode, n)
                start = time.perf_counter()
                np.savez(storage, param_ids=reference_ids, metrics=values, signatures=signatures)
                with np.load(storage, allow_pickle=False) as saved:
                    assert np.array_equal(saved["param_ids"], reference_ids)
                    assert compare_bits(saved["metrics"], values) == 0
                    assert np.array_equal(saved["signatures"], signatures)
                io = time.perf_counter() - start
                baseline = args.out / f"single-baseline-{n}.npz"
                with np.load(baseline, allow_pickle=False) as base:
                    digest_mismatches = int(np.count_nonzero(np.any(base["signatures"] != signatures, axis=1)))
                metric_mismatches = compare_bits(reference_metrics, values)
                row = {"topology": topology, "mode": mode, "combos": n,
                       "calc_s": data["eval_s"], "save_readback_s": io, "e2e_s": data["eval_s"] + io,
                       "metric_bit_mismatches": metric_mismatches,
                       "curve_period_fingerprint_mismatches": digest_mismatches, "execution": data}
                rows.append(row)
                timings_path.write_text(json.dumps(rows, indent=2) + "\n")
                info = data["lanes"][0] if topology == "dual" else data
                counters = info["periodExecution"]
                print(f"DONE {topology} {mode} {n:,}: {row['e2e_s']:.3f}s, "
                      f"hits={counters['fixedRankHits']:,} misses={counters['fixedRankMisses']:,}, "
                      f"metric mismatches={metric_mismatches}, curve/period mismatches={digest_mismatches}", flush=True)
                assert counters["periodPlanBuilds"] == 1
                if topology == "dual":
                    assert all(lane["combos_done"] > 0 for lane in data["lanes"])
                    assert data["lanes"][1]["periodExecution"]["periodProgramBuilds"] == 1
                assert metric_mismatches == digest_mismatches == 0

    with instrument_engine(), Session() as session:
        execute("single", lambda cfg, n, _: c._run_1gpu_round(cfg, n, session))
    cluster = c.DualGPUCluster(sync)
    try:
        execute("dual", lambda cfg, n, group: cluster.run_job(cfg, n, group, poll_remote_mem=True))
    finally:
        cluster.close()
    print("PASS all metric, curve and period comparisons", flush=True)


if __name__ == "__main__":
    main()
