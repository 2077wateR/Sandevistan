"""Flow control for Studio's duplex GPU workers and one transactional writer."""

import math
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import islice
from queue import Empty, Queue
from threading import Condition, Thread
from time import monotonic

from . import curve_replay, parallel
from .records import file_lock
from .stream_store import Store

_NATIVE_WRITE_AHEAD = 8
_SAVE_BATCHES = 4
_SAVE_DELAY = .020


@dataclass(slots=True)
class _WriteBatch:
    rank: int
    prepared: tuple
    saved: Future


@dataclass(slots=True)
class _RegisterWindow:
    window: int
    event: dict
    saved: Future


class Pipeline:
    """Overlap GPU work and disk writes with a bounded per-device queue."""

    def __init__(self, path, scheduler, job, targets, combos):
        self.scheduler = scheduler
        self.job = job
        self.targets = targets
        self.lock = Condition()
        self.size = size = len(targets)
        with file_lock:
            cfg = targets[0][1]["config"]
            self.store = store = Store(path, job["id"], cfg, combos, resume=job["resuming"])
            native = [req for _, req in targets if req.get("package", {}).get("marketVersion")]
            if (native and cfg["mode"] in ("top_k", "long_short") and len(combos) > 256
                    and cfg["dataset"].startswith("csv-") and curve_replay.enabled(cfg)
                    and curve_replay.retain_market(path, cfg["dataset"], resume=job["resuming"])):
                for request in native:
                    request["summaryPreview"] = True
        self.periods = n = len(store.windows)
        self.window = [0] * size
        self.ready = [False] * size
        self.inflight = [set() for _ in targets]
        self.ahead = [None] * size
        self.preferred = [iter(()) for _ in targets]
        self.unclaimed = None
        self.last_claim = [None] * size
        self.last_rate = [0.] * size
        # 0 before the first reply, None while reading/validating its body.
        self.last_batch = [0.] * size
        self.refill_since = [None] * size
        self.recovered = []
        self.retired = set()
        self.pending = [deque() for _ in targets]
        self.write_depth = [_NATIVE_WRITE_AHEAD if "package" in request else 1 for _, request in targets]
        self.preparer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-prepare")
        # Each queued batch already holds a slot in pending for its device.
        self.save_queue = Queue()
        self.last_commit = time.monotonic()
        self.started = self.last_commit
        self.guided = None
        width = len(combos)
        if size > 1 and "scheduling" in job:
            self.guided = parallel.Guided(
                width, n, size, pending=[width - c for c in store.counts],
                adaptive=job["scheduling"]["mode"] == "auto", group=combos.group_size,
            )
        if size == 1 or self.guided:
            # Sparse resumes use the ordered SQL cursor to skip durable rows.
            native = any(req.get("package", {}).get("marketVersion") for _, req in targets)
            self.queue = [[store.missing(w, range(width)) if done else combos.blocks(separate_layouts=native)
                           for w, done in enumerate(store.counts)]]
        else:
            self.queue = [
                [store.missing(w, ids) for w, ids in enumerate(parallel.partition(width, n, rank, size))]
                for rank in range(size)
            ]
        with scheduler.lock:
            job.update(done=sum(store.counts), restored=sum(store.counts), counts=store.counts.copy())
            if self.guided:
                job["scheduling"].update(probe=self.guided.probe, measured=0)
        self.writer = Thread(target=self._save, name="studio-save", daemon=True)
        self.writer.start()

    def close(self):
        self.preparer.shutdown(wait=True)
        self.save_queue.put(None)
        self.writer.join()
        for lane in self.queue:
            for cursor in lane:
                cursor.close()
        self.store.close()

    def completed(self, futures):
        # Healthy large grids can run longer than 30 minutes. Time out on inactivity only.
        pending = set(futures)
        while pending:
            timeout = self.last_commit + 1800 - time.monotonic()
            if timeout <= 0:
                raise ValueError("回测长时间没有进度，已保留断点")
            done, pending = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            yield from done

    @staticmethod
    def _wait_write(writes):
        writes[0].result()
        writes.popleft()

    def flush(self, rank):
        writes = self.pending[rank]
        while writes:
            self._wait_write(writes)

    def begin_batch(self, rank):
        # Pin ownership before reading the binary body. It stays pinned
        # through validation, even if the previous write is still pending.
        with self.lock:
            if rank in self.retired:
                return False
            # Time the gap from the last response of A to the first header
            # of B, before reading the body or waiting for the writer. This
            # includes remote work and delivery, not just network latency.
            if self.refill_since[rank] is not None:
                gap = min(.5, time.monotonic() - self.refill_since[rank])
                old = self.guided.refill[rank]
                self.guided.refill[rank] = gap if old is None else .75 * old + .25 * gap
                self.refill_since[rank] = None
            if not self.last_batch[rank]:
                self.lock.notify_all()
            self.last_batch[rank] = None
            return True

    def receive(self, rank, event):
        w = self.window[rank]
        if "window" in event:
            if self.ready[rank] or type(event["window"]) is not int or w != event["window"]:
                raise ValueError("显卡任务分配无效")
            self.flush(rank)
            saved = Future()
            self.save_queue.put(_RegisterWindow(w, event, saved))
            saved.result()
            if self.guided:
                with self.lock:
                    # A new fixed-period pair may require another full panel
                    # on a node without a synchronized market replica.
                    large = (self.store.combos.static
                             and event["source"]["count"] * len(event["dates"]) * 4 > (8 << 20))
                    if large and self.guided.adaptive:
                        for i, (_, request) in enumerate(self.targets):
                            if "package" in request and not request["package"].get("marketVersion"):
                                self.guided.limit_probe(i, self.store.combos.group_size)
                    node, request = self.targets[rank]
                    package = request.get("package")
                    if node is None or (package is not None and (package.get("marketVersion") or not large)):
                        self.guided.prime(rank, w)
                    if event.get("cached") and not self.job["resuming"] and self.periods == 1:
                        self._prefer(rank, event["cached"])
            self.ready[rank] = True
            return
        rows = event["batch"]
        if self.last_batch[rank] is not None and not self.begin_batch(rank):
            return
        if not self.ready[rank] or not isinstance(rows, list) or not 1 <= len(rows) <= 32:
            raise ValueError("显卡返回的批次无效")
        for row in rows:
            i = row["id"]
            if type(i) is not int or i not in self.inflight[rank]:
                raise ValueError("返回的参数组合与分配不一致，请核对各节点的工作台版本")
            self.inflight[rank].remove(i)
        writes = self.pending[rank]
        while writes and (len(writes) >= self.write_depth[rank] or writes[0].done()):
            self._wait_write(writes)
        saved = Future()
        writes.append(saved)
        self.preparer.submit(self._prepare, rank, w, rows, saved)
        with self.lock:
            now = self.last_batch[rank] = time.monotonic()
            if self.guided and not self.guided.remaining:
                self.lock.notify_all()
            # Stop the clock on the final response. An idle worker waiting
            # to reclaim a tail must not appear to have slowed to a crawl.
            if self.guided and not self.inflight[rank]:
                self.guided.measure(rank, now)
            # Only A's last response transfers ownership to B.
            if not self.inflight[rank] and self.ahead[rank] is not None:
                self.inflight[rank], self.ahead[rank] = self.ahead[rank], None
                count = len(self.inflight[rank])
                if self.guided:
                    self.guided.inflight[rank] = (count, now)
                    self.refill_since[rank] = now
                    with self.scheduler.lock:
                        self._record_speed(rank, now, count)
                else:
                    self._measure_native(rank, now)
                    self.last_claim[rank] = (count, now)

    def _prepare(self, rank, w, rows, saved):
        try:
            prepared = self.store.prepare(w, rows, allow_summary=self.targets[rank][1].get("summaryPreview") is True)
        except Exception as exc:
            saved.set_exception(exc)
        else:
            self.save_queue.put(_WriteBatch(rank, prepared, saved))

    def _save(self):
        # A single local lane has only one pending slot. Commit immediately
        # there, and bound the wait for a partial group on other runs.
        limit = _SAVE_BATCHES if self.size > 1 or self.write_depth[0] > 1 else 1
        item = self.save_queue.get()
        while item is not None:
            if isinstance(item, _RegisterWindow):
                try:
                    self.store.register(item.window, item.event)
                except Exception as exc:
                    item.saved.set_exception(exc)
                else:
                    item.saved.set_result(None)
                item = self.save_queue.get()
                continue
            group = [item]
            deadline = monotonic() + _SAVE_DELAY
            following = ...
            for _ in range(limit - 1):
                try:
                    candidate = self.save_queue.get(timeout=max(0., deadline - monotonic()))
                except Empty:
                    break
                if not isinstance(candidate, _WriteBatch):
                    # Registration and shutdown stay ordered with earlier writes.
                    following = candidate
                    break
                group.append(candidate)
            try:
                self._write(group)
            except Exception as exc:
                for batch in group:
                    batch.saved.set_exception(exc)
            else:
                for batch in group:
                    batch.saved.set_result(None)
            item = self.save_queue.get() if following is ... else following

    def _write(self, group):
        self.store.commit([batch.prepared for batch in group])
        with self.scheduler.lock:
            self.last_commit = time.monotonic()
            job = self.job
            for batch in group:
                w, records, _ = batch.prepared
                count = len(records)
                job["done"] += count
                job["counts"][w] += count
                lane = job["devices"][batch.rank]
                lane.update(done=lane["done"] + count, message="正在分批保存回测结果")
            if job["state"] == "running" and not job.get("pausing"):
                job["message"] = "正在分批保存回测结果"

    def _record_speed(self, rank, now, count):
        queue = self.guided
        lane = self.job["devices"][rank]
        if count and not queue.samples[rank]:
            phase = "starting" if "package" in self.targets[rank][1] else "probe"
            lane.update(phase=phase, probeCount=count, readySeconds=round(now - self.started, 4))
        elif queue.samples[rank]:
            lane.update(
                phase="running" if count else "retired" if queue.skipped[rank] else "idle",
                probeSeconds=round(queue.probe_seconds[rank], 6),
                rate=round(queue.rates[rank], 6),
                samples=queue.samples[rank],
            )
            self.job["scheduling"]["measured"] = sum(n > 0 for n in queue.samples)

    def package_ready(self, rank, round_trip=None):
        # The connection is opened lazily, only after a real claim. Exclude
        # SSH and device initialization, but count panel upload and download.
        if self.guided:
            with self.lock, self.scheduler.lock:
                lane = self.job["devices"][rank]
                if lane.get("phase") != "starting" or not self.guided.inflight[rank]:
                    raise ValueError("显卡返回的进度与分配的任务不一致")
                if round_trip is not None:
                    if type(round_trip) not in (float, int) or not 0 <= round_trip <= 86400:
                        raise ValueError("显卡返回的连接耗时无效")
                    self.guided.refill[rank] = min(.5, round_trip)
                    lane["roundTripSeconds"] = round(round_trip, 6)
                now = time.monotonic()
                count, _ = self.guided.inflight[rank]
                self.guided.inflight[rank] = (count, now)
                lane.update(phase="probe", readySeconds=round(now - self.started, 4))

    def _deadline(self, other, rate, now):
        """Return the earliest safe takeover time, or None for protected work."""
        queue = self.guided
        count, start = queue.inflight[other]
        last = self.last_batch[other]
        if last is None or not self.inflight[other]:
            return None
        lane = self.job["devices"][other]
        remaining = len(self.inflight[other]) + len(self.ahead[other] or ())
        if not queue.samples[other]:
            # Never interrupt a partially delivered probe or cold startup.
            grace = max(3., 4 * remaining / rate)
            if (lane.get("phase") == "probe" and not last
                    and count == len(self.inflight[other]) and grace <= 12.):
                return start + grace
            return None
        # At the end of the last window, a stalled link can strand both
        # the tail of a packet and its entire prefetched successor. Give
        # steady workers four passes at the slower of the two measured rates.
        if lane.get("phase") != "running" or not last:
            return None
        pending = tuple(self.pending[other])
        if pending and not pending[-1].done():
            return None
        quiet = max(start, last)
        if not self.ahead[other] and now - quiet < 1.:
            return None
        # Until B returns, the only remote measurement includes compilation.
        # Use the takeover device's measured rate for that startup packet.
        speed = min(rate, queue.rates[other]) if queue.samples[other] >= 2 else rate
        grace = max(8., 4 * remaining / speed)
        return quiet + grace if grace <= 30. else None

    def _reclaim(self, rank, window):
        """Hand off only IDs that a silent native worker has not returned."""
        queue = self.guided
        if not queue or not queue.adaptive or queue.remaining or window + 1 != self.periods:
            return None
        queue.measure(rank, time.monotonic())
        rate = queue.rates[rank]
        if not rate:
            return None
        while self.job["state"] == "running" and not self.job.get("pausing"):
            now = time.monotonic()
            delay = None
            if self.recovered:
                limit = parallel.REMOTE_CLAIM if "package" in self.targets[rank][1] else 32
                ids = self.recovered[:limit]
                del self.recovered[:limit]
                queue.inflight[rank] = (len(ids), now)
                return ids
            for other, (_, request) in enumerate(self.targets):
                if (other == rank or not queue.inflight[other]
                        or self.window[other] != window or "package" not in request):
                    continue
                deadline = self._deadline(other, rate, now)
                if deadline is None:
                    continue
                left = deadline - now
                if left > 0:
                    delay = left if delay is None else min(delay, left)
                    continue
                self.flush(other)
                ids = sorted(self.inflight[other]) + sorted(self.ahead[other] or ())
                count = len(ids)
                lane = self.job["devices"][other]
                with self.scheduler.lock:
                    if self.job.get("pausing") or self.job["state"] != "running":
                        return None
                    if lane["total"] - lane["done"] != count or count != len(set(ids)):
                        raise ValueError("显卡未返回的组合与待接手的任务不一致")
                    if not self.scheduler._retire_probe(other):
                        continue
                    self.recovered = ids
                    self.inflight[other].clear()
                    self.ahead[other] = None
                    self.retired.add(other)
                    self.window[other] = queue.window[other] = self.periods
                    if not queue.samples[other]:
                        lane["probeSeconds"] = round(now - queue.inflight[other][1], 6)
                    queue.inflight[other] = None
                    lane.update(phase="retired", total=lane["done"], reclaimed=count,
                                seconds=round(now - self.started, 3), message="回传超时，剩余组合已由其他显卡接手")
                    decision = self.job["scheduling"]
                    decision["reclaimed"] = decision.get("reclaimed", 0) + count
                    self.lock.notify_all()
                    break
            if self.recovered:
                continue
            if delay is None:
                return None
            # Release the queue so a healthy worker can return immediately.
            self.lock.wait(timeout=min(.25, delay))
        return None

    def _measure_native(self, rank, now):
        previous, started = self.last_claim[rank]
        self.last_rate[rank] = previous / max(1e-6, now - started)

    def _prefer(self, rank, ids):
        # Only the scheduler owns row IDs. A hint changes priority, never
        # ownership, the number of rows to compute, or validation on return.
        queue = self.guided
        if (queue.width > 4096 or not isinstance(ids, list) or len(ids) > queue.width
                or any(type(i) is not int or not 0 <= i < queue.width for i in ids)
                or len(ids) != len(set(ids))):
            raise ValueError("显卡返回的缓存索引无效")
        if self.unclaimed is None:
            self.unclaimed = dict.fromkeys(self.queue[0][0])
        self.preferred[rank] = iter(ids)
        queue.grow_probe(rank, len(ids))

    def _take(self, rank, cursor, count):
        if self.unclaimed is None:
            return sorted(islice(cursor, count))
        pending = self.unclaimed
        ids = list(islice((i for i in self.preferred[rank] if i in pending), count))
        for i in ids:
            del pending[i]
        rest = list(islice(pending, count - len(ids)))
        for i in rest:
            del pending[i]
        return sorted(ids + rest)

    def prefetch(self, rank, window):
        """Offer one same-window successor. An empty offer never advances a window."""
        with self.lock, self.scheduler.lock:
            # A probe may have been reclaimed while this request was in the pipe.
            if rank in self.retired:
                return []
            if (type(window) is not int or window != self.window[rank] or window >= self.periods
                    or not self.ready[rank] or "package" not in self.targets[rank][1]
                    or not self.inflight[rank] or self.ahead[rank] is not None):
                raise ValueError("显卡预取请求无效")
            if self.job.get("pausing") or self.job["state"] != "running":
                return []
            if self.guided:
                outstanding = sum(map(len, self.inflight)) + sum(len(ids) for ids in self.ahead if ids)
                count = self.guided.reserve_next(rank, window, outstanding=outstanding)
                cursor = self.queue[0][window]
            else:
                if not self.last_rate[rank]:
                    return []
                count = parallel.native_target(self.last_rate[rank])
                cursor = self.queue[rank][window]
            ids = self._take(rank, cursor, count)
            if self.guided and len(ids) != count:
                raise ValueError("断点记录不完整")
            if ids:
                self.ahead[rank] = set(ids)
                if self.guided and not self.guided.samples[rank]:
                    self.job["devices"][rank]["startupPrefetch"] = len(ids)
                if self.guided or self.job["resuming"]:
                    self.job["devices"][rank]["total"] += len(ids)
            return ids

    def claim(self, rank, window):
        if (type(window) is not int or window != self.window[rank] or not self.ready[rank]
                or self.inflight[rank] or self.ahead[rank] is not None or window >= self.periods):
            raise ValueError("显卡返回的进度与分配的任务不一致")
        with self.lock:
            recovered = self._reclaim(rank, window)
            now = time.monotonic()
            if not recovered and (self.job.get("pausing") or self.job["state"] != "running"):
                if self.guided:
                    self.guided.measure(rank, now)
                    with self.scheduler.lock:
                        self._record_speed(rank, now, 0)
                self.window[rank] = self.periods
                return None
            native = "package" in self.targets[rank][1]
            if recovered:
                ids = recovered
            elif self.guided:
                count = len(self.guided.claim(rank, window, now, bulk=native, ahead=self.ahead))
                cursor = self.queue[0][window]
                ids = self._take(rank, cursor, count)
                if len(ids) != count:
                    raise ValueError("断点记录不完整")
            else:
                count = 32
                if native and self.last_claim[rank]:
                    self._measure_native(rank, now)
                    count = parallel.native_target(self.last_rate[rank])
                ids = sorted(islice(self.queue[rank][window], count))
                if native:
                    self.last_claim[rank] = (len(ids), now) if ids else None
                    if not ids:
                        self.last_rate[rank] = 0.
            if not ids:
                self.window[rank] += 1
                self.ready[rank] = False
            self.inflight[rank].update(ids)
            with self.scheduler.lock:
                if self.guided:
                    self._record_speed(rank, now, len(ids))
                if self.guided or self.job["resuming"]:
                    self.job["devices"][rank]["total"] += len(ids)
            return ids

    def verify(self, results):
        lanes = []
        for rank, (result, (node, request)) in enumerate(zip(results, self.targets, strict=True)):
            self.flush(rank)
            lane = self.job["devices"][rank]
            if rank in self.retired:
                if (result is not None or lane["done"] != lane["total"]
                        or self.inflight[rank] or self.ahead[rank] is not None):
                    raise ValueError("已收回的任务返回了冲突结果")
                lanes.append({k: lane[k] for k in (
                    "node", "ordinal", "done", "total", "phase", "probeCount", "readySeconds",
                    "probeSeconds", "seconds", "reclaimed",
                )} | {"device": "—"})
                continue
            if (
                self.window[rank] != self.periods or self.inflight[rank] or self.ahead[rank] is not None
                or result.get("completed") != lane["done"] or result.get("shard") != [rank, self.size]
                or result.get("config") != self.store.cfg or result.get("source", {}).get("id") != self.store.cfg["dataset"]
                or not isinstance(result.get("device"), str) or not result["device"]
                or result.get("ordinal") != lane["ordinal"]
                or not math.isfinite(result["seconds"]) or result["seconds"] < 0
            ):
                raise ValueError("显卡未返回分配的时段")
            stats = {k: lane[k] for k in ("node", "ordinal", "done")}
            if self.guided:
                stats.update({k: lane[k] for k in (
                    "phase", "probeCount", "readySeconds", "probeSeconds", "rate", "samples",
                    "roundTripSeconds", "startupPrefetch",
                ) if k in lane})
                if self.guided.refill[rank] is not None:
                    stats["refillSeconds"] = round(self.guided.refill[rank], 6)
            stats.update(total=lane["done"], device=result["device"], seconds=result["seconds"])
            if not node or "package" in request:
                stats.update({k: result[k] for k in ("workSeconds", "workCells", "transfer", "packageReused", "reuse") if k in result})
            lanes.append(stats)
        active = [lane for lane in lanes if lane["done"]]
        if self.guided:
            with self.scheduler.lock:
                self.job["scheduling"].update(
                    used=len(active), remote=sum(lane["node"] is not None for lane in active),
                )
        names = list(dict.fromkeys(lane["node"] or "本机" for lane in active))
        info = {
            "node": " + ".join(names) if any(lane["node"] for lane in active) else None,
            "device": (active[0]["device"] if len(active) == 1
                       else f"{len(active)} 卡并行" if active else "—"),
            "ordinal": active[0]["ordinal"] if len(active) == 1 else -1,
            "devices": lanes, "restored": self.job["restored"],
            **({"scheduling": self.job["scheduling"]} if "scheduling" in self.job else {}),
        }
        return info
