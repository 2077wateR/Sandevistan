"""Flow control for Studio's duplex GPU workers and one transactional writer."""

import math
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from threading import Lock

from . import parallel
from .records import file_lock
from .stream_store import Store


class Pipeline:
    """Keep at most one outstanding write per device. GPU work overlaps compression and I/O."""

    def __init__(self, path, scheduler, job, targets, combos):
        self.scheduler = scheduler
        self.job = job
        self.targets = targets
        self.lock = Lock()
        self.size = size = len(targets)
        with file_lock:
            self.store = store = Store(path, job["id"], targets[0][1]["config"], combos, resume=job["resuming"])
        self.periods = n = len(store.windows)
        self.window = [0] * size
        self.ready = [False] * size
        self.inflight = [set() for _ in targets]
        self.pending = [None] * size
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-save")
        self.last_commit = time.monotonic()
        self.guided = None
        width = len(combos)
        if size > 1 and "scheduling" in job:
            self.guided = parallel.Guided(width, n, size, pending=[width - c for c in store.counts])
            self.queue = [[store.missing(w, range(width)) for w in range(n)]]
        else:
            self.queue = [
                [store.missing(w, ids) for w, ids in enumerate(parallel.partition(width, n, rank, size))]
                for rank in range(size)
            ]
        with scheduler.lock:
            job.update(done=sum(store.counts), restored=sum(store.counts), counts=store.counts.copy())

    def close(self):
        self.writer.shutdown(wait=True)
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

    def flush(self, rank):
        future = self.pending[rank]
        if future is not None:
            future.result()
            self.pending[rank] = None

    def receive(self, rank, event):
        w = self.window[rank]
        if "window" in event:
            if self.ready[rank] or type(event["window"]) is not int or w != event["window"]:
                raise ValueError("显卡任务分配无效")
            self.flush(rank)
            self.writer.submit(self.store.register, w, event).result()
            self.ready[rank] = True
            return
        rows = event["batch"]
        if not self.ready[rank] or not isinstance(rows, list) or not 1 <= len(rows) <= 32:
            raise ValueError("显卡返回的批次无效")
        for row in rows:
            i = row["id"]
            if type(i) is not int or i not in self.inflight[rank]:
                raise ValueError("返回的参数组合与分配不一致，请核对各节点的工作台版本")
            self.inflight[rank].remove(i)
        self.flush(rank)
        self.pending[rank] = self.writer.submit(self._write, rank, w, rows)

    def _write(self, rank, w, rows):
        self.store.append(w, rows)
        with self.scheduler.lock:
            self.last_commit = time.monotonic()
            job = self.job
            job["done"] += len(rows)
            job["counts"][w] += len(rows)
            if job["state"] == "running" and not job.get("pausing"):
                job["message"] = "正在分批保存回测结果"
            lane = job["devices"][rank]
            lane.update(done=lane["done"] + len(rows), message="正在分批保存回测结果")

    def claim(self, rank, window):
        if (type(window) is not int or window != self.window[rank] or not self.ready[rank]
                or self.inflight[rank] or window >= self.periods):
            raise ValueError("显卡返回的进度与分配的任务不一致")
        with self.lock:
            if self.job.get("pausing") or self.job["state"] != "running":
                self.window[rank] = self.periods
                return None
            if self.guided:
                count = len(self.guided.claim(rank, window, time.monotonic()))
                cursor = self.queue[0][window]
            else:
                count = 32
                cursor = self.queue[rank][window]
            ids = list(islice(cursor, count))
            if self.guided and len(ids) != count:
                raise ValueError("断点记录不完整")
            if not ids:
                self.window[rank] += 1
                self.ready[rank] = False
            self.inflight[rank].update(ids)
            with self.scheduler.lock:
                if self.guided or self.job["resuming"]:
                    self.job["devices"][rank]["total"] += len(ids)
            return ids

    def verify(self, results):
        lanes = []
        for rank, (result, (node, request)) in enumerate(zip(results, self.targets, strict=True)):
            self.flush(rank)
            lane = self.job["devices"][rank]
            if (
                self.window[rank] != self.periods or self.inflight[rank]
                or result.get("completed") != lane["done"] or result.get("shard") != [rank, self.size]
                or result.get("config") != self.store.cfg or result.get("source", {}).get("id") != self.store.cfg["dataset"]
                or not isinstance(result.get("device"), str) or not result["device"]
                or result.get("ordinal") != lane["ordinal"]
                or not math.isfinite(result["seconds"]) or result["seconds"] < 0
            ):
                raise ValueError("显卡未返回分配的时段")
            stats = {k: lane[k] for k in ("node", "ordinal", "done")}
            stats.update(total=lane["done"], device=result["device"], seconds=result["seconds"])
            if not node or "package" in request:
                stats.update({k: result[k] for k in ("workSeconds", "workCells", "transfer", "packageReused") if k in result})
            lanes.append(stats)
        names = list(dict.fromkeys(lane["node"] or "本机" for lane in lanes))
        info = {
            "node": " + ".join(names) if any(lane["node"] for lane in lanes) else None,
            "device": lanes[0]["device"] if self.size == 1 else f"{self.size} 卡并行",
            "ordinal": lanes[0]["ordinal"] if self.size == 1 else -1,
            "devices": lanes, "restored": self.job["restored"],
            **({"scheduling": self.job["scheduling"]} if "scheduling" in self.job else {}),
        }
        return info
