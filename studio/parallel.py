"""Split whole backtests across GPUs and restore their original grid order."""

import hashlib
import json
import math
from itertools import pairwise

import numpy as np

from .market import requested_ranges

# One native assignment can contain several device batches. Keep the
# transaction limit and the legacy project-worker contract at 32 rows.
REMOTE_CLAIM = 512
_TAPER_SECONDS = 10.
_DRAIN_SECONDS = 3.
_PREFETCH_DRAIN_SECONDS = 1.
_BATCH_SECONDS = .5
_NATIVE_BATCH_SECONDS = .75


def native_target(rate, minimum=32):
    """Bound native work without changing the 32-row result format."""
    return min(REMOTE_CLAIM, max(minimum, math.ceil(rate)))


def validate_shard(width, periods, rank, size):
    if not (type(rank) is int and type(size) is int and 0 <= rank < size <= width * periods):
        raise ValueError("显卡数量或任务分配无效")


class Guided:
    """One cursor for the whole job. Claims are serialized by the scheduler lock.

    Keep each worker moving forward through its panels. A late worker skips
    windows already claimed elsewhere, but keeps a first batch reserved.
    """

    def __init__(self, width, periods, size, *, pending=None, adaptive=False, group=1):
        validate_shard(width, periods, 0, size)
        self.width = width
        self.periods = periods
        self.left = [width] * periods if pending is None else list(pending)
        self.remaining = sum(self.left)
        share = max(1, self.remaining // (4 * size))
        self.probe = min(8, width, share)
        # Keep short probes even when the vector is wider. After the
        # probes, end claims at vector boundaries on fresh grids.
        full = self.remaining == width * periods
        self.group = group if full and 1 < group <= min(32, share) and width % group == 0 else 1
        if self.group <= self.probe:
            self.probe -= self.probe % self.group
        self.probes = [self.probe] * size
        self.reserved = min(size, self.remaining) * self.probe
        # Streaming validates each returning batch immediately and keeps no assignment history.
        self.assigned = [[[] for _ in range(periods)] for _ in range(size)] if pending is None else None
        self.window = [0] * size
        self.inflight = [None] * size
        self.rates = [0.] * size
        self.sample_seconds = [0.] * size
        self.startup = [0] * size
        self.window_start = [0] * size
        self.refill = [None] * size
        self.adaptive = adaptive
        self.samples = [0] * size
        self.probe_seconds = [0.] * size
        self.skipped = [False] * size

    def limit_probe(self, rank, limit):
        """Shrink only an unclaimed reservation, releasing the rest to peers."""
        if not self.samples[rank] and self.inflight[rank] is None and 0 < limit < self.probes[rank]:
            self.reserved -= self.probes[rank] - limit
            self.probes[rank] = limit

    def grow_probe(self, rank, requested):
        # Increase only this lane's first reservation, without taking rows
        # promised to other devices.
        probe = self.probes[rank]
        extra = min(32, requested, self.width // (2 * len(self.rates))) - probe
        if extra > 0 and self.remaining - self.reserved >= extra:
            self.probes[rank] += extra
            self.reserved += extra

    def prime(self, rank, window):
        """Start a large stream with real work and budget one native successor."""
        share = (self.left[window] - self.reserved) // len(self.rates)
        if share < 256:
            return
        groups = 32 // self.group if share >= 1024 else math.ceil(16 / self.group)
        first = groups * self.group
        if not self.samples[rank]:
            self.grow_probe(rank, first)
        # A different window can require a new program and market slice.
        self.window_start[rank] = self.samples[rank]
        self.startup[rank] = 2 * first

    def measure(self, rank, now):
        if self.inflight[rank] is None:
            return
        count, started = self.inflight[rank]
        seconds = max(1e-6, now - started)
        rate = count / seconds
        old = self.rates[rank]
        if not old:
            self.probe_seconds[rank] = seconds
        # Smooth work and time together. A buffered reply can arrive in
        # microseconds and should not outweigh an entire second of work.
        if self.assigned is not None:
            if old:
                rate = .65 * old + .35 * rate
        elif self.samples[rank] >= 2:
            prior = .65 * self.sample_seconds[rank]
            seconds = prior + .35 * seconds
            rate = (old * prior + .35 * count) / seconds
        self.sample_seconds[rank] = seconds
        self.rates[rank] = rate
        self.samples[rank] += 1
        self.inflight[rank] = None

    def _pool_rate(self, window, *, measured_only=False):
        # Estimate unknown peers from active workers. Once a steady sample
        # exists, don't let a short first response dominate the whole pool.
        active = [i for i, w in enumerate(self.window) if w <= window]
        fastest = max((self.rates[i] for i in active if self.samples[i] >= 2), default=0.)
        if not fastest:
            fastest = max((self.rates[i] for i in active), default=0.)
        unknown = 0. if measured_only else fastest
        return sum(min(self.rates[i] or unknown, fastest) for i in active)

    def _packet_size(self, rank, window, minimum):
        delay = self.refill[rank]
        rate = self.rates[rank]
        if delay is None:
            return native_target(rate, minimum)
        # Three quarters of a second of useful work, plus two refill intervals to cover
        # link jitter. Taper once per job, not at each window boundary.
        seconds = min(1.5, _NATIVE_BATCH_SECONDS + 2 * delay)
        remaining = self.remaining / self._pool_rate(window)
        scale = .5 + .5 * min(1., remaining / _TAPER_SECONDS)
        return native_target(rate * seconds * scale, 1)

    def _target(self, rank, window, bulk, initial):
        if self.assigned is not None or self.samples[rank] < 2:
            return initial
        if bulk:
            return self._packet_size(rank, window, initial)
        # Avoid a spiral of ever smaller launches on overhead-bound jobs.
        return min(32, max(self.probe, math.ceil(self.rates[rank] * _BATCH_SECONDS)))

    def _adaptive_count(self, rank, window, available, now, bulk, ahead):
        rate = self.rates[rank]
        peers = [
            i for i, r in enumerate(self.rates)
            if i != rank and self.window[i] == window and r > 0
        ]
        fastest = max([rate, *(self.rates[i] for i in peers)])
        # Stop only when an active, faster peer can drain the unclaimed
        # queue before this device could return even one more group.
        # Account for work still in flight on those peers, including a
        # long final batch on the fastest GPU.
        last = self.remaining == self.left[window]
        finish = (last and self.startup[rank] > 0 and self.samples[rank] >= 2
                  and available <= _DRAIN_SECONDS * self._pool_rate(window))
        pending = 0.
        if finish or (rate < fastest and (self.assigned is not None or last)):
            capacity = 0.
            for i in peers:
                count, started = self.inflight[i] or (0, now)
                busy = max(0., count / self.rates[i] - (now - started))
                # The live pipeline clears inflight on the last reply. An
                # overdue packet is not evidence of spare capacity.
                if ahead is not None and count and not busy:
                    continue
                if ahead and ahead[i]:
                    busy += len(ahead[i]) / self.rates[i]
                pending += busy * self.rates[i]
                capacity += max(0., self.group / rate - busy) * self.rates[i]
            if rate < fastest and available <= capacity:
                self.skipped[rank] = True
                return 0
        if self.assigned is None and self.samples[rank] >= 2:
            share = rate / self._pool_rate(window, measured_only=True)
        else:
            share = rate / (rate + sum(self.rates[i] for i in peers))
        # Do not reduce a cold start to single-row network round trips
        # while a representative steady-state batch still fits.
        initial = max(self.probes[rank], math.ceil(32 * rate / fastest))
        target = self._target(rank, window, bulk, initial)
        left = min(self.left[window], available)
        if finish:
            # Aim for a common finish, charging peers for their queued work.
            return min(target, math.ceil((left + pending) * share))
        count = left if not peers and self.assigned is None else math.ceil(left * share / 2)
        if self.probes[rank] >= 16 and not self.startup[rank]:
            # A warm native score group holds 16 rows. Avoid halving the tail
            # into many tiny device launches and durable transactions.
            count = max(16, count)
        return min(target, count)

    def _aligned_count(self, window, target):
        # A late probe may split a vector at any time. Include its
        # remainder in the next regular or prefetched claim.
        offset = self.width - self.left[window]
        first = self.group - offset % self.group
        return max(first, target - (offset + target) % self.group)

    def reserve_next(self, rank, window, *, outstanding=0):
        """Reserve a native packet without timing the unfinished one."""
        if self.window[rank] != window or not self.inflight[rank] or self.assigned is not None:
            return 0
        # Until the first steady sample, size B and C independently of A's
        # compilation/transfer time. Never wait for another rank to report.
        starting = self.samples[rank] - self.window_start[rank] < 2
        available = self.left[window] - self.reserved
        if starting:
            target = self.startup[rank]
            if not target or available < 128 * len(self.rates):
                return 0
            # The first probe stays short. A large free grid can keep the
            # successor stocked while that probe and its replies are timed.
            if self.adaptive and available >= 8 * REMOTE_CLAIM * len(self.rates):
                target *= 4
        else:
            target = self._packet_size(rank, window, self.probes[rank])
        target = self._aligned_count(window, target)
        if starting and target < 32:
            # A short probe on another lane can leave a partial vector.
            target += self.group
        # Keep room for other devices to claim work without leaving the
        # native pipeline empty as soon as the full-size packet no longer fits.
        if available < 2 * target and not starting:
            target = self._aligned_count(window, available // 2)
            if target < min(16, self.probes[rank]):
                return 0
        if (available < 2 * target or self.remaining + outstanding - self.reserved
                <= _PREFETCH_DRAIN_SECONDS * self._pool_rate(window)):
            return 0
        self.left[window] -= target
        self.remaining -= target
        return target

    def claim(self, rank, window, now, *, bulk=False, ahead=None):
        """Return a batch for this window, or [] to advance to the next."""
        validate_shard(self.width, self.periods, rank, len(self.rates))
        if type(window) is not int or window != self.window[rank] or window >= self.periods:
            raise ValueError("显卡任务分配无效")
        self.measure(rank, now)
        first = not self.rates[rank]
        available = self.remaining - max(0, self.reserved - (self.probes[rank] if first else 0))
        current = next((i for i, left in enumerate(self.left) if left), self.periods)
        offset = self.width - self.left[window]
        if current != window or available <= 0:
            self.window[rank] += 1
            return []
        if first:
            count = self.probes[rank]
            self.reserved -= count
        elif self.adaptive:
            count = self._adaptive_count(rank, window, available, now, bulk, ahead)
            if not count:
                self.window[rank] += 1
                return []
        else:
            # Like the native grid scheduler, treat unmeasured peers as fast
            # and shrink the tail so one slow device cannot hold a large batch.
            fastest = max(self.rates)
            share = self.rates[rank] / sum(rate or fastest for rate in self.rates)
            target = self._target(rank, window, bulk, 32)
            left = min(available, self.left[window]) if self.assigned is None else available
            count = min(target, math.ceil(left * share / 2))
        if not first:
            if bulk and self.startup[rank] and self.samples[rank] == self.window_start[rank]:
                count = min(count, self.startup[rank] // 2)
            count = self._aligned_count(window, count)
        count = min(count, self.width - offset, available)
        batch = list(range(offset, offset + count))
        self.skipped[rank] = False
        if self.assigned is not None:
            self.assigned[rank][window].extend(batch)
        self.left[window] -= count
        self.inflight[rank] = (count, now)
        self.remaining -= count
        return batch


def partition(width, periods, rank, size, allocation=None):
    """Contiguous slices per period. Rotate the extra rows to balance small grids."""
    validate_shard(width, periods, rank, size)
    if allocation is not None:
        if not (
            isinstance(allocation, list) and len(allocation) == periods
            and all(isinstance(row, list) and len(row) == size
                    and all(type(n) is int and n >= 0 for n in row) and sum(row) == width
                    for row in allocation)
            and all(any(row[i] for row in allocation) for i in range(size))
        ):
            raise ValueError("智能调度的任务分配无效")
        return [range(sum(row[:rank]), sum(row[:rank + 1])) for row in allocation]
    share, spare = divmod(width, size)
    ranges = []
    for i in range(periods):
        slot = (rank - i * spare) % size
        start = slot * share + min(slot, spare)
        ranges.append(range(start, start + share + int(slot < spare)))
    return ranges


def fingerprint(market):
    """Match actual inputs, including warmup, across independent installations."""
    h = hashlib.sha256()
    calendar = [market["offset"], market["baseDate"], market["dates"]]
    if "codes" in market:
        calendar.append(market["codes"])
    h.update(json.dumps(calendar, separators=(",", ":")).encode())
    for name, array in sorted({**market["panels"], "nextClose": market["nextClose"]}.items()):
        if not isinstance(array, np.ndarray):
            array = array.detach().cpu().numpy()
        array = np.ascontiguousarray(array)
        h.update(f"{name}:{array.dtype}:{array.shape}:".encode())
        h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def valid_benchmark(benchmark, days, *, enabled):
    if not enabled:
        return benchmark is None
    return (
        isinstance(benchmark, dict)
        and set(benchmark) == {"gain", "draw", "daily"}
        and all(len(series) == days for series in benchmark.values())
    )


def check_part(part, ids, combos, window, *, use_benchmark=True, allow_summary=False):
    rows = part["rows"]
    if len(rows) != len(ids) or any(
        type(row["id"]) is not int or row["id"] != i or row["params"] != combos[i]
        for row, i in zip(rows, ids)
    ):
        raise ValueError("返回的参数组合与分配不一致，请核对各节点的工作台版本")
    dates = part["dates"]
    required = {"gain", "draw", "daily", "ic", "rankIc", "turnover"}
    period_keys = {day[:n] for day in dates for n in (4, 7)}

    def valid_row(row):
        if "sharpe" not in row["metrics"]:
            return False
        if "curves" in row:
            return (set(row["curves"]) == required and set(row["periods"]) == period_keys
                    and all(len(series) == len(dates) for series in row["curves"].values()))
        return (allow_summary and row.keys() == {"id", "params", "metrics", "preview"}
                and isinstance(row["preview"], list) and len(row["preview"]) == min(32, len(dates))
                and all(type(v) in (int, float) and math.isfinite(v) for v in row["preview"]))

    if not (
        len(dates) >= 2
        and window["start"] <= part["baseDate"] < dates[0]
        and dates[-1] <= window["end"]
        and all(a < b for a, b in pairwise(dates))
        and valid_benchmark(part["benchmark"], len(dates), enabled=use_benchmark)
        and all(valid_row(row) for row in rows)
    ):
        raise ValueError("显卡返回的日期或逐日结果不完整")


def merge(results, cfg, combos, targets, seconds, *, guided=None):
    """Only publish when every GPU returned its exact, non-overlapping assignment."""
    windows = requested_ranges(cfg)
    use_benchmark = cfg.get("useBenchmark", True)
    size = len(targets)
    merged = [None] * len(windows)
    stats = []
    if not size or len(results) != size:
        raise ValueError("部分显卡未返回结果")
    source, inputs = None, None
    allocation = targets[0][1].get("allocation")
    if guided is not None and (
        allocation is not None or guided.remaining or len(guided.assigned) != size
        or any(w != len(windows) for w in guided.window)
        or any(sorted(i for lane in guided.assigned for i in lane[j]) != list(range(len(combos)))
               for j in range(len(windows)))
    ):
        raise ValueError("各显卡使用的任务分配不一致")
    for rank, (result, (node, request)) in enumerate(zip(results, targets)):
        if request.get("allocation") != allocation:
            raise ValueError("各显卡使用的任务分配不一致")
        expected = (guided.assigned[rank] if guided is not None
                    else partition(len(combos), len(windows), rank, size, allocation))
        if result.get("shard") != [rank, size] or result.get("config") != cfg:
            raise ValueError("未收到匹配的多卡结果，使用已有项目时请更新远端 Studio")
        if not (
            isinstance(result.get("device"), str)
            and result["device"]
            and type(result.get("seconds")) in (int, float)
            and math.isfinite(result["seconds"])
            and result["seconds"] >= 0
        ):
            raise ValueError("显卡返回的设备信息或用时无效")
        if len(result.get("parts", [])) != len(windows):
            raise ValueError("显卡返回的时段数量与请求不匹配")
        if not rank:
            source, inputs = result["source"], result.get("inputs")
        if (
            not isinstance(inputs, list)
            or len(inputs) != len(windows)
            or not all(isinstance(h, str) and len(h) == 64 for h in inputs)
            or result.get("inputs") != inputs
            or result["source"]["id"] != cfg["dataset"]
            or result["source"]["count"] != source["count"]
        ):
            raise ValueError("各显卡使用的行情不一致，请同步数据集或改用自动准备运行包")
        for j, (part, ids) in enumerate(zip(result["parts"], expected)):
            if not ids:
                if part is not None:
                    raise ValueError("显卡返回了未分配的时段")
                continue
            if not part:
                raise ValueError("显卡未返回分配的时段")
            check_part(part, ids, combos, windows[j], use_benchmark=use_benchmark)
            if merged[j] is None:
                merged[j] = {k: part[k] for k in ("baseDate", "dates", "benchmark")}
                merged[j]["rows"] = []
            elif (
                part["baseDate"] != merged[j]["baseDate"]
                or part["dates"] != merged[j]["dates"]
                or use_benchmark and any(
                    not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7)
                    for key, series in part["benchmark"].items()
                    for a, b in zip(series, merged[j]["benchmark"][key])
                )
            ):
                raise ValueError(f"时段 {j + 1} 的交易日或基准不一致，无法合并")
            merged[j]["rows"].extend(part["rows"])
        count = sum(map(len, expected))
        stats.append(
            {
                "node": node["name"] if node else None,
                "ordinal": request.get("package", request)["ordinal"],
                "device": result["device"],
                "seconds": result["seconds"],
                "done": count,
                "total": count,
                **({"packageReused": result["packageReused"]} if "packageReused" in result else {}),
                **({"transfer": result["transfer"]} if "package" in request and "transfer" in result else {}),
                **{k: result[k] for k in ("workSeconds", "workCells") if k in result and (not node or "package" in request)},
            }
        )
    for part in merged:
        part["rows"].sort(key=lambda row: row["id"])
    return {
        "config": cfg,
        "source": source,
        "seconds": round(seconds, 3),
        "device": f"{size} 卡并行",
        "ordinal": -1,
        "devices": stats,
        **merged[0],
        **({"extraResults": [w | r for w, r in zip(windows[1:], merged[1:])]} if len(windows) > 1 else {}),
    }
