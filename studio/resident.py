"""Bounded, process-private state for consecutive Studio stream requests."""

import json
import os
import sys
from contextlib import ExitStack, contextmanager

from . import market_sync, remote_package

# Only execution-independent controls may change on a hit. Keep exact axis
# values AND their order: a Cartesian index is a cache key within this window.
_PORTFOLIO = {"name", "feeBps", "rebalance", "topK", "longPct", "shortPct"}


def window_key(cfg, formula, origin, device):
    if (formula.signals or cfg.get("runtimePeriods") or cfg.get("extraRanges") or len(formula.combos) > 4096
            or not formula.static or formula.static != set(formula.params)
            or os.environ.get("SDV_STUDIO_FACTOR_CACHE") == "0"):
        return None
    spec = {k: v for k, v in cfg.items() if k not in _PORTFOLIO}
    return (json.dumps(spec, separators=(",", ":"), sort_keys=True), origin, device,
            market_sync._stamp(cfg["dataset"]))


class Window:
    def __init__(self, key, market, panels, fingerprint):
        self.key = key
        self.market = market
        self.panels = panels
        self.fingerprint = fingerprint
        self.programs = None
        self.orders = None

    def available(self):
        if self.programs is not None:
            return sorted(self.programs.order_ids)
        return sorted(self.orders.present) if self.orders else []

    def remote(self, worker, stats):
        from sandevistan._remote_program import ResidentPrograms

        if self.programs is None:
            self.programs = ResidentPrograms(worker, stats)
        else:
            self.programs.stats = stats
            if getattr(self.programs, "factors", None) is not None:
                self.programs.factors.stats = stats
        return self.programs


class Session(ExitStack):
    """Own one GPU and at most one confirmed native process and input window."""

    def __init__(self):
        super().__init__()
        self.worker = self.package = self.window = None
        self.jobs = 0
        self.transfer = {}
        self.pipeline = {}

    def invalidate(self):
        if self.window is not None:
            if self.window.programs is not None:
                self.window.programs.close()
            self.window = None

    @contextmanager
    def request(self):
        # Pass failures back through connect() and the same SSH error filter
        # as a one-shot job, before worker.main sends an error to the UI.
        try:
            yield
        except Exception:
            self.__exit__(*sys.exc_info())
            raise

    def alive(self):
        if self.worker is None:
            return False
        try:
            return self.worker.device_uuid() == self.package["uuid"].lower()
        except (OSError, EOFError, RuntimeError):
            # No request, assignment or new data has been sent yet. The
            # scheduler can replace this process with a fresh launcher.
            return False

    def native(self, package, dataset):
        if self.worker is None:
            if not package.get("marketVersion"):
                raise ValueError("常驻远端进程需要已确认的行情副本")
            self.worker = self.enter_context(remote_package.session(package))
            market_sync.attach(self.worker, package, dataset)
            self.package = package
        elif self.package != package:
            raise ValueError("远端设备或行情版本已变化，请重新选择显卡")
        else:
            market_sync.confirmed(package["marketSlot"], dataset, package["marketVersion"])
        return self.worker

    def begin(self, key):
        if self.window is not None and self.window.key != key:
            self.invalidate()
        self.stats = {
            "workerReused": bool(self.jobs), "sessionReused": self.worker is not None,
            "windowReused": self.window is not None, "factorHits": 0, "factorStores": 0,
        }
        self.jobs += 1
        return self.window

    def counters(self):
        """Native telemetry is cumulative. Reports and routing need per-job deltas."""
        pipeline = self.worker.pipeline_stats()
        current = self.worker.transfer_stats()
        out = {k: value - self.pipeline.get(k, 0) for k, value in pipeline.items()}
        out.update({k: v - self.transfer.get(k, 0) if type(v) in (float, int) else v
                    for k, v in current.items()})
        self.transfer, self.pipeline = current, pipeline
        return out
