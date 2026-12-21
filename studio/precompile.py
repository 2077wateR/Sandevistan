"""Warm the controller's disk cache after an explicit native GPU probe."""

import logging
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from . import market
from .jobs import _terminate

logger = logging.getLogger(__name__)


class Precompiler:
    """Keep Torch and CUDA compilation out of the HTTP process."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="studio-precompile")
        self.lock = Lock()
        self.pending = set()
        self.ready = {}
        self.processes = set()
        self.closed = False

    def request(self, cards):
        for card in cards:
            if not (card.get("available") and card.get("usePackage")):
                continue
            capability = card.get("capability")
            if not isinstance(capability, str) or not re.fullmatch(r"[1-9][0-9]?\.[0-9]", capability):
                continue
            sm = int(capability.replace(".", ""))
            with self.lock:
                if self.closed or sm < 75 or sm in self.pending:
                    continue
                self.pending.add(sm)
                try:
                    self.pool.submit(self._prepare, sm)
                except RuntimeError:
                    self.pending.discard(sm)
                    logger.exception("Could not queue CUDA precompilation for sm_%d", sm)

    def _prepare(self, sm):
        try:
            widths = {
                d["count"] for d in market.datasets()
                if type(d.get("count")) is int and 4096 < d["count"] <= 8192
            }
            with self.lock:
                widths.difference_update(self.ready.get(sm, ()))
                if self.closed or not widths:
                    return
            self._compile(sm, sorted(widths))
            with self.lock:
                if not self.closed:
                    self.ready.setdefault(sm, set()).update(widths)
        except Exception:
            # An optional warmup must never invalidate a device or a job.
            if not self.closed:
                logger.exception("CUDA precompilation failed for sm_%d; falling back to on-demand compilation", sm)
        finally:
            with self.lock:
                self.pending.discard(sm)

    def _compile(self, sm, widths):
        command = [sys.executable, "-m", "studio.precompile", str(sm), *map(str, widths)]
        with self.lock:
            if self.closed:
                return
            proc = subprocess.Popen(
                command, cwd=market.ROOT, stdin=subprocess.DEVNULL,
                start_new_session=os.name == "posix", env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
            )
            self.processes.add(proc)
        try:
            with proc:
                try:
                    status = proc.wait(timeout=300)
                except subprocess.TimeoutExpired:
                    _terminate(proc)
                    raise
                if status:
                    raise subprocess.CalledProcessError(status, command)
        finally:
            with self.lock:
                self.processes.discard(proc)

    def close(self):
        with self.lock:
            self.closed = True
            processes = list(self.processes)
        for proc in processes:
            _terminate(proc)
        self.pool.shutdown(wait=True, cancel_futures=True)
        with self.lock:
            self.pending.clear()


if __name__ == "__main__":
    arch, *sizes = map(int, sys.argv[1:])
    started = time.monotonic()
    from sandevistan._remote_tiles import precompile_tiles

    modules = precompile_tiles(arch, sizes)
    print(f"Studio CUDA precompile sm_{arch}: {modules} modules ready in {time.monotonic() - started:.2f}s", flush=True)
