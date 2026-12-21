"""An explicit, one-shot CUDA worker over a verified OpenSSH connection."""

from __future__ import annotations

import math
import os
import platform
import re
import select
import shlex
import struct
import subprocess
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter
from typing import Literal
from uuid import UUID

import numpy as np


@dataclass(frozen=True, slots=True)
class RemoteGPU:
    """A trusted SSH host with one visible NVIDIA GPU, selected by driver ordinal.

    Use an SSH alias for custom credentials, proxies or IPv6. The default port
    comes from OpenSSH configuration. The timeout bounds idle I/O in seconds.
    For Windows x64 OpenSSH with cmd.exe, choose platform="wsl" to use the
    account's default WSL 2 distribution or "windows" for a native worker.
    Set cache=True only on trusted hosts to retain immutable panels and
    compiled kernels. Constructing this object never connects.
    """

    host: str
    port: int | None = None
    device: int = 0
    timeout: int = 120
    platform: Literal["linux", "wsl", "windows"] = "linux"
    cache: bool = False

    def __post_init__(self):
        if not isinstance(self.host, str) or not re.fullmatch(
            r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9_][A-Za-z0-9_.-]*", self.host
        ):
            raise ValueError("host must be an SSH hostname or [user@]alias")
        if self.platform not in ("linux", "wsl", "windows"):
            raise ValueError("platform must be 'linux', 'wsl' or 'windows'")
        if type(self.cache) is not bool:
            raise ValueError("cache must be a bool")
        for name, value, lower, upper in (("device", self.device, 0, 65535),
                                          ("port", 22 if self.port is None else self.port, 1, 65535),
                                          ("timeout", self.timeout, 1, 86400)):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer between {lower} and {upper}")


@lru_cache(maxsize=2)
def _worker_image(system="linux") -> bytes:
    import triton

    controller = platform.system()
    if controller not in ("Linux", "Windows") or platform.machine().lower() not in ("amd64", "x86_64"):
        raise RuntimeError("RemoteGPU requires a Linux or Windows x86-64 controller")
    include = Path(triton.__file__).parent / "backends/nvidia/include"
    source = Path(__file__).with_name("_cuda_worker.c")
    with TemporaryDirectory(prefix="sdv-cc-") as directory:
        if controller == "Windows":
            from ._remote_windows import linux_worker, native_worker

            build = native_worker if system == "windows" else linux_worker
            return build(source, include, Path(directory))
        if system == "windows":
            from ._remote_windows import build_worker

            return build_worker(source, include, Path(directory))
        image = Path(directory) / "worker"
        try:
            subprocess.run([
                "cc", "-std=c11", "-O2", "-Wall", "-Wextra", f"-I{include}",
                str(source), "-Wl,-l:libcuda.so.1", "-ldl", "-pthread",
                "-o", str(image),
            ], check=True, capture_output=True, text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                "Cannot build the CUDA worker locally. Check cc, Triton's cuda.h and libcuda.so.1. "
                + (getattr(exc, "stderr", "") or str(exc))
            ) from exc
        return image.read_bytes()


def _bootstrap(size, system="linux"):
    if system == "windows":
        from ._remote_windows import bootstrap

        return bootstrap(size)
    # Only the length of our own executable is interpolated into shell text.
    script = (
        'set -eu; umask 077; d=$(mktemp -d); '
        'trap \'rm -f "$d/worker"; rmdir "$d"\' EXIT; '
        f'head -c {size} >"$d/worker"; chmod 700 "$d/worker"; '
        'printf SDVBOOT1; "$d/worker"'
    )
    if system == "wsl":
        return subprocess.list2cmdline(["wsl.exe", "--exec", "sh", "-c", script])
    return "exec sh -c " + shlex.quote(script)


def _ssh_command(target, size):
    return [
        "ssh", "-T", "-a", "-x", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "ClearAllForwardings=yes", "-o", f"ConnectTimeout={target.timeout}",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
        *([] if target.port is None else ["-p", str(target.port)]),
        "--", target.host, _bootstrap(size, target.platform),
    ]


_FRAME = struct.Struct("<IIQ")
_HELLO = struct.Struct("<8sIIIIQQ128s")


@dataclass(frozen=True, slots=True)
class Buffer:
    id: int
    size: int
    dtype: np.dtype
    offset: int = 0


def _read_frame(buffer, shape):
    size = math.prod(shape) * buffer.dtype.itemsize
    if not 0 < size <= buffer.size:
        raise ValueError("Invalid worker download size")
    return _FRAME.pack(ord("R"), buffer.id, size)


class _Commands:
    """Identical wire encoding for immediate calls and queued native batches."""

    cache = None

    def upload(self, buffer, array):
        array = np.ascontiguousarray(array, dtype=buffer.dtype)
        if not 0 < array.nbytes <= buffer.size:
            raise ValueError("Invalid worker upload size")
        self._write(_FRAME.pack(ord("W"), buffer.id, array.nbytes))
        self._write(array)

    def clear(self, buffer):
        self._write(_FRAME.pack(ord("Z"), buffer.id, 0))

    def launch(self, kernel, grid, args):
        if self.cache:
            self.cache.flush()
        frame = bytearray(_FRAME.pack(ord("K"), kernel, len(args)))
        frame.extend(struct.pack("<III", *grid))
        for arg in args:
            if isinstance(arg, Buffer):
                frame.extend(struct.pack("<QQ", 1 + arg.offset, arg.id))
            else:
                frame.extend(struct.pack("<QQ", 0, arg))
        self._write(frame)


class _Channel(_Commands):
    def __init__(self, process, target, image, pipes=None, *, cached=False):
        self._process = process
        self._pipes = pipes
        self._input = process.stdout.fileno()
        self._output = process.stdin.fileno()
        self._timeout = target.timeout
        self.sent = self.received = self.allocated = 0
        self._target = target
        self._cache_requested = target.cache
        self.cache = None
        self.daily = None
        self._plain_panel = self._plain_kernel = 0
        self._plain_seconds = 0.
        self.connect_seconds = 0.
        self._buffers = self._kernels = 0
        if pipes is None:
            for fd in (self._input, self._output):
                os.set_blocking(fd, False)
        self.reused = False
        if cached:
            status = self._read(8)
            if status not in (b"SDVREUSE", b"SDVWRITE"):
                raise RuntimeError("Unexpected CUDA worker cache response")
            self.reused = status == b"SDVREUSE"
        if not self.reused:
            self._write(image)
        if self._read(8) != b"SDVBOOT1":
            raise RuntimeError("Unexpected worker startup output. Check non-interactive SSH shell output.")
        self._write(struct.pack("<I", target.device))
        header = _HELLO.unpack(self._read(_HELLO.size))
        magic, self.sm, self.driver, ordinal, self.sms, self.free, self.total, name = header
        self.supports_pipeline = magic == b"SDVCUDA3"
        self.supports_bulk = magic == b"SDVCUDA2" or self.supports_pipeline
        self.packet_sequence = 0
        if (magic != b"SDVCUDA1" and not self.supports_bulk) or ordinal != target.device or not 0 < self.free <= self.total:
            raise RuntimeError("Invalid CUDA worker handshake")
        self.name = name.split(b"\0", 1)[0].decode("utf-8", "replace")
        if self.sm < 75 or self.sm >= 200:
            raise RuntimeError(f"Unsupported remote GPU SM {self.sm}. Expected NVIDIA sm_75 or newer.")

    def _transfer(self, data, *, write):
        view = memoryview(data).cast("B")
        if self._pipes is not None:
            self._pipes.transfer(view, write)
            if write:
                self.sent += len(view)
            else:
                self.received += len(view)
            return
        fd = self._output if write else self._input
        poll = select.poll()
        poll.register(fd, select.POLLOUT if write else select.POLLIN)
        while view:
            if not poll.poll(self._timeout * 1000):
                raise TimeoutError(f"CUDA worker idle for {self._timeout}s")
            try:
                if write:
                    count = os.write(fd, view)
                    self.sent += count
                else:
                    count = os.readv(fd, [view])
                    self.received += count
            except BlockingIOError:
                continue
            if not count:
                raise EOFError("CUDA worker disconnected during a transfer")
            view = view[count:]

    def _write(self, data):
        self._transfer(data, write=True)

    def abort(self):
        """Unblock an outstanding reply when its owning job fails."""
        if self._process.poll() is None:
            self._process.kill()

    def pipeline_stats(self):
        if not self.packet_sequence:
            return {}
        # Called once after all outstanding replies have been consumed.
        self._write(_FRAME.pack(ord("T"), 0, 0))
        keys = ("asyncPackets", "prefetchHits", "asyncBatches", "gpuQueuedAhead",
                "syncFallbackBatches", "inlinePackets")
        return dict(zip(keys, struct.unpack("<6Q", self._read(48)), strict=True))

    def _read(self, length):
        data = bytearray(length)
        self._transfer(data, write=False)
        return data

    def device_uuid(self):
        # This mandatory, fixed-size exchange runs on an idle channel at
        # connection/reuse. It also gives Studio a round trip without a ping.
        started = perf_counter()
        self._write(_FRAME.pack(ord("U"), 0, 0))
        identity = self._read(16)
        self.round_trip_seconds = perf_counter() - started
        return str(UUID(bytes=bytes(identity)))

    def _start_cache(self):
        # Lazy negotiation lets Studio confirm the hardware UUID before any
        # cache access. An old client never sends either extension opcode.
        if self._cache_requested:
            from ._remote_cache import TransferCache
            self._cache_requested = False
            self._write(_FRAME.pack(ord("C"), 1, 0))
            answer = self._read(8)
            if answer == b"SDVCACH1":
                self.cache = TransferCache(self, self._target)
            elif answer != b"SDVSKIP1":
                raise RuntimeError("Unexpected CUDA worker cache handshake")
        return self.cache

    def transfer_stats(self):
        stats = self.cache.stats.copy() if self.cache else {
            "panelBytes": self._plain_panel, "panelUploaded": self._plain_panel,
            "kernelBytes": self._plain_kernel, "kernelUploaded": self._plain_kernel,
            "syncSeconds": self._plain_seconds, "uploadSeconds": self._plain_seconds,
            "hits": 0, "patches": 0, "misses": 0, "unsaved": 0, "lookupSeconds": 0., "manifests": 0,
        }
        if self.daily is not None:
            stats.update(self.daily.stats)
        return dict(stats, cacheRequested=self._target.cache, cacheEnabled=self.cache is not None,
                    sent=self.sent, received=self.received, connectSeconds=self.connect_seconds)

    def reset(self):
        """Release a completed program before reusing this SSH connection."""
        if self.cache:
            self.cache.flush()
        self._write(_FRAME.pack(ord("D"), 0, 0))
        self.free, = struct.unpack("<Q", self._read(8))
        if not 0 < self.free <= self.total:
            raise RuntimeError("Invalid CUDA worker memory response")
        self._buffers = self._kernels = self.allocated = 0

    def allocate(self, elements, dtype=np.float32):
        dtype = np.dtype(dtype)
        buffer = Buffer(self._buffers, elements * dtype.itemsize, dtype)
        if buffer.size <= 0 or self.allocated + buffer.size > self.free:
            raise MemoryError("The remote CUDA grid exceeds available device memory")
        self._write(_FRAME.pack(ord("A"), buffer.id, buffer.size))
        self._buffers += 1
        self.allocated += buffer.size
        return buffer

    def upload_tile(self, buffer, tensor):
        """Send a temporary score block without persisting it in the panel cache."""
        started = perf_counter()
        self.upload(buffer, tensor.detach().cpu().numpy())
        elapsed = perf_counter() - started
        if self.cache:
            for name in ("panelBytes", "panelUploaded"):
                self.cache.stats[name] += tensor.nbytes
            for name in ("syncSeconds", "uploadSeconds"):
                self.cache.stats[name] += elapsed
        else:
            self._plain_panel += tensor.nbytes
            self._plain_seconds += elapsed

    def upload_panel(self, buffer, tensor):
        if self.daily is not None and self.daily.load(buffer, tensor):
            return
        if cache := self._start_cache():
            cache.panel(buffer, tensor)
            return
        # Bound the host working set even for multi-year market panels.
        started = perf_counter()
        flat = tensor.detach().contiguous().view(-1)
        if flat.numel() * flat.element_size() != buffer.size:
            raise ValueError("Panel size differs from the CUDA worker allocation")
        self._write(_FRAME.pack(ord("W"), buffer.id, buffer.size))
        for block in flat.split((8 << 20) // flat.element_size()):
            self._write(block.cpu().numpy())
        self._plain_panel += buffer.size
        self._plain_seconds += perf_counter() - started

    def download(self, buffer, shape):
        return self.download_many([(buffer, shape)])[0]

    def download_many(self, requests):
        """Send a single short read request for all the results of a batch."""
        if self.cache:
            self.cache.flush()
        # Bound the outbound request well below a pipe buffer. The worker
        # writes each result before consuming the next frame.
        if not 1 <= len(requests) <= 32:
            raise ValueError("Invalid number of worker downloads")
        frames = [_read_frame(*request) for request in requests]
        self._write(b"".join(frames))
        return self.read_results(requests, frames)

    def read_results(self, requests, frames):
        results = []
        for (buffer, shape), frame in zip(requests, frames, strict=True):
            if self._read(len(frame)) != frame:
                raise RuntimeError("Invalid CUDA worker response")
            result = np.empty(shape, dtype=buffer.dtype)
            self._transfer(result, write=False)
            results.append(result)
        return results

    def module(self, cubin, name, warps, shared):
        index = self._kernels
        self._kernels += 1
        if len(name.encode()) >= 256 or not cubin:
            raise ValueError("Invalid compiled kernel")
        metadata = struct.pack("<256sII", name.encode(), 32 * warps, shared)
        if cache := self._start_cache():
            cache.module(index, cubin, metadata)
        else:
            started = perf_counter()
            self._write(_FRAME.pack(ord("M"), index, len(cubin)))
            self._write(metadata)
            self._write(cubin)
            self._plain_kernel += len(cubin)
            self._plain_seconds += perf_counter() - started
        return index

    def finish(self):
        self._write(_FRAME.pack(ord("Q"), 0, 0))


@contextmanager
def connect(target, *, cached_command=None):
    """Use the ephemeral transport unless a caller supplies a cache-aware launcher."""
    started = perf_counter()
    image = _worker_image("windows") if target.platform == "windows" else _worker_image()
    command = _ssh_command(target, len(image)) if cached_command is None else cached_command(image)
    with TemporaryFile() as errors, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=errors, bufsize=0,
    ) as process:
        try:
            pipes = nullcontext()
            if os.name == "nt":
                from ._remote_windows import WindowsPipes

                pipes = WindowsPipes(process, target.timeout)
            with pipes as transport:
                worker = _Channel(process, target, image, transport, cached=cached_command is not None)
                worker.connect_seconds = perf_counter() - started
                try:
                    yield worker
                    worker.finish()
                finally:
                    if worker.cache:
                        worker.cache.close()
            process.stdin.close()
            if process.wait(timeout=target.timeout):
                raise EOFError("CUDA worker exited without completing the grid")
        except (BrokenPipeError, EOFError, subprocess.TimeoutExpired) as exc:
            process.stdin.close()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
            errors.seek(max(0, errors.seek(0, os.SEEK_END) - 2048))
            message = errors.read(2048).decode("utf-8", "replace").strip()
            port = f":{target.port}" if target.port is not None else ""
            raise RuntimeError(f"CUDA worker failed on {target.host}{port}: {message or exc}") from exc
        finally:
            process.stdin.close()
            if process.poll() is None:
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
