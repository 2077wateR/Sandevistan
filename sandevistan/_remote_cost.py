"""Network admission for direct CUDA grids. No connection or probe on a skip."""

from functools import lru_cache
from threading import Lock
from time import monotonic

from ._cluster_schedule import updated_rate

_lock = Lock()


@lru_cache(maxsize=256)
def _samples(key):
    return {}


def _recent(key):
    row = _samples(key)
    if monotonic() - row.get("time", float("-inf")) > 1800:
        row.clear()
    return row


class GridCosts:
    """Learn effective rates within one controller, including result traffic.

    A local device uses its observed cells/s. A remote GPU pays startup and
    input transfer first, then contributes at the rate of its completed batches.
    The normal guided scheduler still rebalances during every admitted job.
    """

    def __init__(self, local_ids, shape, metrics, panel_bytes, combinations, signature):
        self.local_ids = local_ids
        self.cells = shape[0] * shape[1]
        self.bucket = (tuple(metrics), shape[1].bit_length())
        self.signature = signature
        self.default = 2e9 if tuple(metrics) == ("ic",) else 400e6
        self.payload = panel_bytes
        self.total = combinations
        self.decision = None

    def select(self, targets):
        with _lock:
            speed = sum(_recent((key, self.bucket)).get("rate", self.default) for key in self.local_ids)
            work = self.cells * self.total
            local = estimate = work / speed
            candidates = []
            for i, target in enumerate(targets):
                row = _recent((target, self.bucket))
                cached = target.cache and row.get("warm") == self.signature
                link = row.get("link", 12_500_000.0)
                # Matching shapes only predict reuse. Every actual hit is
                # authenticated with a fresh content digest by the worker.
                upload = self.payload / (650e6 if cached else link)
                ready = row.get("start", 0.4 if target.platform == "linux" else 0.9) + upload
                rate = row.get("rate", self.default)
                candidates.append((ready, i, rate))
        selected = set()
        for ready, index, rate in sorted(candidates):
            if ready >= estimate or len(selected) + len(self.local_ids) >= self.total:
                break
            combined = (estimate * speed + ready * rate) / (speed + rate)
            if estimate - combined >= max(0.05, 0.05 * estimate):
                selected.add(index)
                speed += rate
                estimate = combined
        self.decision = {
            "candidates": len(targets),
            "selected": len(selected),
            "local_sec": local,
            "predicted_sec": estimate,
        }
        return tuple(t for i, t in enumerate(targets) if i in selected)

    def observe(self, targets, stats):
        with _lock:
            for key, stat in zip((*self.local_ids, *targets), stats, strict=True):
                row = _recent((key, self.bucket))
                row["time"] = monotonic()
                # Avoid treating a tiny first launch as steady-state throughput.
                if stat["combos_done"] >= 32 and stat["compute_sec"] >= 0.01:
                    rate = updated_rate(
                        row.get("rate", self.default), self.cells * stat["combos_done"], stat["compute_sec"]
                    )
                    row["rate"] = min(20 * self.default, max(0.05 * self.default, rate))
                transfer = stat.get("transfer")
                if not transfer:
                    continue
                row["start"] = max(0.01, transfer["connectSeconds"])
                uploaded = transfer["panelUploaded"] + transfer["kernelUploaded"]
                if uploaded >= 256 * 1024 and transfer["uploadSeconds"] > 0:
                    row["link"] = min(5e9, max(10_000.0, uploaded / transfer["uploadSeconds"]))
                if transfer["cacheEnabled"] and not transfer["unsaved"]:
                    row["warm"] = self.signature
