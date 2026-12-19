"""On-demand nvidia-smi sampling, shared by all visible Studio tabs."""

import logging
import os
import signal
import subprocess
import time
from contextlib import suppress
from threading import Lock, Thread
from uuid import uuid4

from . import devices

_IDLE = 4
_STALE = 3
_CONNECT = 15
_RETRY = 5
logger = logging.getLogger(__name__)


def _windows_command(args):
    # Windows OpenSSH can leave both pipes open after disconnect. Bound the
    # lifetime of our own nvidia-smi child even if the controller disappears.
    script = (
        "$ErrorActionPreference='Stop'; "
        r"$smi=Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'; "
        "if (!(Test-Path -LiteralPath $smi)) { $smi='nvidia-smi.exe' }; "
        "$src=[Console]::OpenStandardInput(); $buf=New-Object byte[] 256; "
        f"$p=Start-Process -FilePath $smi -ArgumentList '{args}' -PassThru -NoNewWindow; "
        "try { while (!$p.WaitForExit(2000)) { $r=$src.ReadAsync($buf,0,$buf.Length); "
        "if (!$r.Wait(1700) -or $r.Result -le 0) { break } } } "
        "finally { if (!$p.HasExited) { $p.Kill() }; $p.Dispose() }"
    )
    return f'powershell.exe -NoLogo -NoProfile -NonInteractive -Command "{script}"'


def _kill(proc):
    # Each reader owns a new process group, including any Colab SSH bridge.
    if proc.poll() is None:
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()


class _Sampler:
    """One local process or one confirmed SSH connection for all GPUs on a host."""

    def __init__(self, node, uuids=None):
        self.node = node
        self.uuids = uuids
        self.key = uuid4().hex
        self.lock = Lock()
        self.thread = self.proc = None
        self.samples = {}
        self.requested = self.deadline = self.retry = 0
        self.stopped = True
        self.recheck = False
        self.heartbeat = 0

    def snapshot(self, uuids):
        with self.lock:
            now = self.requested = time.monotonic()
            if self.recheck:
                return {"state": "recheck"}
            if self.thread is None and now >= self.retry:
                self.stopped = False
                self.deadline = now + _CONNECT
                self.thread = Thread(target=self._read, daemon=True, name="gpu-metrics")
                try:
                    self.thread.start()
                except RuntimeError:
                    self.thread = None
                    self.stopped = True
                    raise
            if self.stopped or now >= self.deadline:
                return {"state": "retry"}
            if self.proc and self.proc.stdin and now - self.heartbeat >= 0.5:
                try:
                    self.proc.stdin.write("1")
                    self.proc.stdin.flush()
                    self.heartbeat = now
                except (OSError, ValueError):
                    return {"state": "retry"}
            readings = {
                key: data for key, (received, data) in self.samples.items()
                if key in uuids and now - received < _STALE
            }
            return {"state": "live" if self.samples else "starting", "readings": readings}

    def stop(self, *, expired_only=False):
        with self.lock:
            now = time.monotonic()
            if self.stopped or (expired_only and now - self.requested < _IDLE and now < self.deadline):
                return
            self.stopped = True
            self.samples.clear()
            if now >= self.deadline and now - self.requested < _IDLE:
                self.retry = now + _RETRY
            proc = self.proc
        if proc:
            _kill(proc)

    def _collect(self, proc):
        with proc:
            try:
                while line := proc.stdout.readline(4096):
                    if len(line) == 4096:
                        raise ValueError("Unexpected nvidia-smi output")
                    for card in devices.parse_smi(line):
                        key = card["uuid"].lower()
                        if not key or (self.uuids is not None and key not in self.uuids):
                            continue
                        reading = {k: card[k] for k in ("used", "total", "utilization", "temperature")}
                        reading["sampledAt"] = int(time.time() * 1000)
                        with self.lock:
                            if self.stopped:
                                return
                            now = time.monotonic()
                            self.samples[key] = (now, reading)
                            self.deadline = now + _STALE
            finally:
                _kill(proc)

    def _read(self):
        try:
            command = [*devices.SMI, "--loop=1"]
            windows = self.node and devices.node_platform(self.node) == "windows"
            if self.node:
                query = _windows_command(" ".join(command[1:])) if windows else " ".join(command)
                command = devices.ssh_command(self.node, query)
            with devices.ssh_options(self.node) as options:
                with self.lock:
                    if self.stopped:
                        return
                    self.heartbeat = 0
                    self.proc = proc = subprocess.Popen(
                        command, stdin=subprocess.PIPE if windows else subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL, start_new_session=os.name == "posix",
                        encoding="utf-8", errors="replace", **options,
                    )
                self._collect(proc)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            # Never forward SSH output or credentials to the client.
            logger.info("GPU monitoring interrupted (%s)", type(exc).__name__)
        finally:
            with self.lock:
                if not self.stopped and time.monotonic() - self.requested < _STALE:
                    # A dropped stream may reconnect. A failed login must not
                    # keep retrying the same credentials without user action.
                    self.recheck = self.node is not None and not self.samples
                    self.retry = time.monotonic() + _RETRY
                self.stopped = True
                self.thread = self.proc = None
                self.samples.clear()


class GpuMetrics:
    def __init__(self):
        self.lock = Lock()
        self.local = _Sampler(None)
        self.remote = {}

    def register(self, node, cards):
        """Only a successful, explicit probe grants access. Saving a profile never does."""
        uuids = {card["uuid"].lower() for card in cards if card.get("uuid")}
        if not uuids or cards[0].get("probeWarning"):
            self.forget(node["id"])
            return cards
        profile = {k: v for k, v in node.items() if k != "hasPassword"}
        with self.lock:
            sampler = self.remote.get(node["id"])
            if not sampler or sampler.node != profile or sampler.uuids != uuids or sampler.recheck:
                if sampler:
                    sampler.stop()
                sampler = self.remote[node["id"]] = _Sampler(profile, uuids)
            return [dict(card, monitorId=sampler.key) for card in cards]

    def read(self, obj):
        uuids = obj.get("uuids")
        if not isinstance(uuids, list) or not uuids or not all(isinstance(u, str) and u for u in uuids):
            raise ValueError("请选择要监控的显卡")
        targets = {u.lower() for u in uuids}
        if "id" not in obj:
            return self.local.snapshot(targets)
        try:
            node = devices.profile(obj["id"], connected=True)
        except ValueError:
            return {"state": "recheck"}
        with self.lock:
            sampler = self.remote.get(node["id"])
            if (not sampler or obj.get("monitorId") != sampler.key or node != sampler.node
                    or not targets.issubset(sampler.uuids)
                    or obj.get("confirmHost") != node["host"] or obj.get("confirmPort") != node["port"]
                    or obj.get("confirmPlatform") != devices.node_platform(node)):
                return {"state": "recheck"}
            return sampler.snapshot(targets)

    def forget(self, identifier):
        with self.lock:
            sampler = self.remote.pop(identifier, None)
        if sampler:
            sampler.stop()

    def read_job(self, targets, started_at):
        groups = {}
        for node, _, uuid in targets:
            identifier = node.get("id") if node else None
            if uuid and (node is None or identifier):
                groups.setdefault(identifier, (node, set()))[1].add(uuid)
        snapshots = {}
        for identifier, (node, uuids) in groups.items():
            if node is None:
                snapshots[identifier] = self.local.snapshot(uuids)
                continue
            with self.lock:
                sampler = self.remote.get(identifier)
                # Only the matching, explicitly probed profile may be sampled.
                approved = uuids & sampler.uuids if sampler and sampler.node == node else set()
                snapshots[identifier] = sampler.snapshot(approved) if approved else {"state": "recheck"}
                snapshots[identifier]["approved"] = approved

        cards = []
        for node, ordinal, uuid in targets:
            identifier = node.get("id") if node else None
            sample = snapshots.get(identifier, {}) if node is None or identifier else {}
            state = sample.get("state", "missing")
            reading = sample.get("readings", {}).get(uuid)
            if not uuid or (node and not identifier):
                state = "missing"
            elif node and uuid not in sample.get("approved", ()):
                state = "recheck"
            if reading and reading["sampledAt"] < started_at:
                reading, state = None, "starting"
            cards.append(dict(node=node["name"] if node else None, ordinal=ordinal,
                              state=state, reading=reading))
        return {"at": time.time_ns() // 1_000_000, "cards": cards}

    def reap(self, *, close=False):
        with self.lock:
            samplers = [self.local, *self.remote.values()]
        for sampler in samplers:
            sampler.stop(expired_only=not close)
        if close:
            for sampler in samplers:
                thread = sampler.thread
                if thread:
                    thread.join(timeout=2)
