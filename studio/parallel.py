"""Split whole backtests across GPUs and restore their original grid order."""

import hashlib
import json
import math
from itertools import pairwise

import numpy as np

from .market import requested_ranges

# One native assignment can contain several device batches. Keep the
# transaction limit and the legacy project-worker contract at 32 rows.
REMOTE_CLAIM = 256


def native_target(rate, minimum=32):
    """Aim for one second of work, bounded even for very fast links."""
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
        self.adaptive = adaptive
        self.samples = [0] * size
        self.probe_seconds = [0.] * size
        self.skipped = [False] * size

    def limit_probe(self, rank, limit):
        """Shrink only an unclaimed reservation, releasing the rest to peers."""
        if not self.samples[rank] and self.inflight[rank] is None and 0 < limit < self.probes[rank]:
            self.reserved -= self.probes[rank] - limit
            self.probes[rank] = limit

    def warm_probe(self, rank, cached):
        # No compile or panel transfer on hits. Increase only this lane's
        # first reservation, without taking rows promised to other devices.
        probe = self.probes[rank]
        extra = min(32, cached, self.width // (2 * len(self.rates))) - probe
        if extra > 0 and self.remaining - self.reserved >= extra:
            self.probes[rank] += extra
            self.reserved += extra

    def measure(self, rank, now):
        if self.inflight[rank] is None:
            return
        count, started = self.inflight[rank]
        seconds = max(1e-6, now - started)
        rate = count / seconds
        old = self.rates[rank]
        if not old:
            self.probe_seconds[rank] = seconds
        # Replace first-upload and compilation timing with the first steady
        # sample. Older non-streaming clients keep their original smoothing.
        steady = self.samples[rank] >= (1 if self.assigned is not None else 2)
        self.rates[rank] = .65 * old + .35 * rate if steady else rate
        self.samples[rank] += 1
        self.inflight[rank] = None

    def _adaptive_count(self, rank, window, available, now, bulk):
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
        if rate < fastest:
            capacity = 0.
            for i in peers:
                count, started = self.inflight[i] or (0, now)
                busy = max(0., count / self.rates[i] - (now - started))
                capacity += max(0., self.group / rate - busy) * self.rates[i]
            if available <= capacity:
                self.skipped[rank] = True
                return 0
        share = rate / (rate + sum(self.rates[i] for i in peers))
        # Do not reduce a cold start to single-row network round trips
        # while a representative steady-state batch still fits.
        target = max(self.probes[rank], math.ceil(32 * rate / fastest))
        if bulk:
            target = native_target(rate, target)
        count = math.ceil(min(self.left[window], available) * share / 2)
        if self.probes[rank] >= 16:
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

    def reserve_next(self, rank, window):
        """Reserve a native packet without timing the unfinished one."""
        if (self.window[rank] != window or self.samples[rank] < 2
                or not self.inflight[rank] or self.assigned is not None):
            return 0
        target = native_target(self.rates[rank], self.probes[rank])
        target = self._aligned_count(window, target)
        # Leave two seconds for the whole pool to rebalance the tail. In
        # particular do not take another worker's initial reservation.
        fastest = max(self.rates)
        rate = sum(r or fastest for r, w in zip(self.rates, self.window) if w <= window)
        if self.left[window] - self.reserved < target + math.ceil(2 * rate):
            return 0
        self.left[window] -= target
        self.remaining -= target
        return target

    def claim(self, rank, window, now, *, bulk=False):
        """Return a batch for this window, or [] to advance to the next."""
        validate_shard(self.width, self.periods, rank, len(self.rates))
        if type(window) is not int or window != self.window[rank] or window >= self.periods:
            raise ValueError("显卡任务分配无效")
        self.measure(rank, now)
        # Do not extrapolate SSH startup or first compilation to a large claim.
        bulk = bulk and self.samples[rank] >= 2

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
            count = self._adaptive_count(rank, window, available, now, bulk)
            if not count:
                self.window[rank] += 1
                return []
        else:
            # Like the native grid scheduler, treat unmeasured peers as fast
            # and shrink the tail so one slow device cannot hold a large batch.
            fastest = max(self.rates)
            share = self.rates[rank] / sum(rate or fastest for rate in self.rates)
            target = native_target(self.rates[rank]) if bulk else 32
            count = min(target, math.ceil(available * share / 2))
        if not first:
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


def check_part(part, ids, combos, window):
    rows = part["rows"]
    if len(rows) != len(ids) or any(
        type(row["id"]) is not int or row["id"] != i or row["params"] != combos[i]
        for row, i in zip(rows, ids)
    ):
        raise ValueError("返回的参数组合与分配不一致，请核对各节点的工作台版本")
    dates = part["dates"]
    required = {"gain", "draw", "daily", "ic", "rankIc", "turnover"}
    period_keys = {day[:n] for day in dates for n in (4, 7)}
    if not (
        len(dates) >= 2
        and window["start"] <= part["baseDate"] < dates[0]
        and dates[-1] <= window["end"]
        and all(a < b for a, b in pairwise(dates))
        and set(part["benchmark"]) == {"gain", "draw", "daily"}
        and all(len(series) == len(dates) for series in part["benchmark"].values())
        and all(
            set(row["curves"]) == required
            and "sharpe" in row["metrics"]
            and set(row["periods"]) == period_keys
            for row in rows
        )
        and all(len(series) == len(dates) for row in rows for series in row["curves"].values())
    ):
        raise ValueError("显卡返回的日期或逐日结果不完整")


def merge(results, cfg, combos, targets, seconds, *, guided=None):
    """Only publish when every GPU returned its exact, non-overlapping assignment."""
    windows = requested_ranges(cfg)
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
            check_part(part, ids, combos, windows[j])
            if merged[j] is None:
                merged[j] = {k: part[k] for k in ("baseDate", "dates", "benchmark")}
                merged[j]["rows"] = []
            elif (
                part["baseDate"] != merged[j]["baseDate"]
                or part["dates"] != merged[j]["dates"]
                or any(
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
