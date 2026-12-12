"""An explicit, one-shot CUDA worker over a verified OpenSSH connection."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import platform
import re
import select
import shlex
import struct
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np


@dataclass(frozen=True, slots=True)
class RemoteGPU:
    """A trusted SSH host with one visible NVIDIA GPU, selected by driver ordinal.

    Use an SSH alias for custom credentials, proxies or IPv6. The default port
    comes from OpenSSH configuration. The timeout bounds idle I/O in seconds.
    Constructing this object never starts a connection.
    """

    host: str
    port: int | None = None
    device: int = 0
    timeout: int = 120

    def __post_init__(self):
        if not isinstance(self.host, str) or not re.fullmatch(
            r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9_][A-Za-z0-9_.-]*", self.host
        ):
            raise ValueError("host must be an SSH hostname or [user@]alias")
        for name, value, lower, upper in (("device", self.device, 0, 65535),
                                          ("port", 22 if self.port is None else self.port, 1, 65535),
                                          ("timeout", self.timeout, 1, 86400)):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer between {lower} and {upper}")


@lru_cache(maxsize=1)
def _worker_image() -> bytes:
    import triton

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("RemoteGPU currently requires Linux x86-64 on both machines")
    include = Path(triton.__file__).parent / "backends/nvidia/include"
    with TemporaryDirectory(prefix="sdv-cc-") as directory:
        image = Path(directory) / "worker"
        try:
            subprocess.run([
                "cc", "-std=c11", "-O2", "-Wall", "-Wextra", f"-I{include}",
                str(Path(__file__).with_name("_cuda_worker.c")), "-Wl,-l:libcuda.so.1",
                "-o", str(image),
            ], check=True, capture_output=True, text=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError(
                "Cannot build the CUDA worker locally. Check cc, Triton's cuda.h and libcuda.so.1. "
                + (getattr(exc, "stderr", "") or str(exc))
            ) from exc
        return image.read_bytes()


def _bootstrap(size):
    # Only the length of our own executable is interpolated into shell text.
    script = (
        'set -eu; umask 077; d=$(mktemp -d); '
        'trap \'rm -f "$d/worker"; rmdir "$d"\' EXIT; '
        f'head -c {size} >"$d/worker"; chmod 700 "$d/worker"; '
        'printf SDVBOOT1; "$d/worker"'
    )
    return "exec sh -c " + shlex.quote(script)


def _ssh_command(target, size):
    return [
        "ssh", "-T", "-a", "-x", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "ClearAllForwardings=yes", "-o", f"ConnectTimeout={target.timeout}",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
        *([] if target.port is None else ["-p", str(target.port)]),
        "--", target.host, _bootstrap(size),
    ]


_FRAME = struct.Struct("<IIQ")
_HELLO = struct.Struct("<8sIIIIQQ128s")


@dataclass(frozen=True, slots=True)
class Buffer:
    id: int
    size: int
    dtype: np.dtype
    offset: int = 0


class _Channel:
    def __init__(self, process, target, image):
        self._input = process.stdout.fileno()
        self._output = process.stdin.fileno()
        self._timeout = target.timeout
        self.sent = self.received = self.allocated = 0
        self._buffers = self._kernels = 0
        for fd in (self._input, self._output):
            os.set_blocking(fd, False)
        self._write(image)
        if self._read(8) != b"SDVBOOT1":
            raise RuntimeError("Unexpected worker startup output. Check non-interactive SSH shell output.")
        self._write(struct.pack("<I", target.device))
        header = _HELLO.unpack(self._read(_HELLO.size))
        magic, self.sm, self.driver, ordinal, self.sms, self.free, self.total, name = header
        if magic != b"SDVCUDA1" or ordinal != target.device or not 0 < self.free <= self.total:
            raise RuntimeError("Invalid CUDA worker handshake")
        self.name = name.split(b"\0", 1)[0].decode("utf-8", "replace")
        if self.sm < 80 or self.sm >= 200:
            raise RuntimeError(f"Unsupported remote GPU SM {self.sm}. Expected NVIDIA sm_80 or newer.")

    def _transfer(self, data, *, write):
        view = memoryview(data).cast("B")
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

    def _read(self, length):
        data = bytearray(length)
        self._transfer(data, write=False)
        return data

    def allocate(self, elements, dtype=np.float32):
        dtype = np.dtype(dtype)
        buffer = Buffer(self._buffers, elements * dtype.itemsize, dtype)
        if buffer.size <= 0 or self.allocated + buffer.size > self.free:
            raise MemoryError("The remote CUDA grid exceeds available device memory")
        self._write(_FRAME.pack(ord("A"), buffer.id, buffer.size))
        self._buffers += 1
        self.allocated += buffer.size
        return buffer

    def upload(self, buffer, array):
        array = np.ascontiguousarray(array, dtype=buffer.dtype)
        if not 0 < array.nbytes <= buffer.size:
            raise ValueError("Invalid worker upload size")
        self._write(_FRAME.pack(ord("W"), buffer.id, array.nbytes))
        self._write(array)

    def upload_panel(self, buffer, tensor):
        # Bound the host working set even for multi-year market panels.
        flat = tensor.detach().contiguous().view(-1)
        if flat.numel() * flat.element_size() != buffer.size:
            raise ValueError("Panel size differs from the CUDA worker allocation")
        self._write(_FRAME.pack(ord("W"), buffer.id, buffer.size))
        for block in flat.split((8 << 20) // flat.element_size()):
            self._write(block.cpu().numpy())

    def clear(self, buffer):
        self._write(_FRAME.pack(ord("Z"), buffer.id, 0))

    def download(self, buffer, shape):
        result = np.empty(shape, dtype=buffer.dtype)
        if not 0 < result.nbytes <= buffer.size:
            raise ValueError("Invalid worker download size")
        frame = _FRAME.pack(ord("R"), buffer.id, result.nbytes)
        self._write(frame)
        if self._read(len(frame)) != frame:
            raise RuntimeError("Invalid CUDA worker response")
        self._transfer(result, write=False)
        return result

    def module(self, cubin, name, warps, shared):
        index = self._kernels
        self._kernels += 1
        if len(name.encode()) >= 256 or not cubin:
            raise ValueError("Invalid compiled kernel")
        self._write(_FRAME.pack(ord("M"), index, len(cubin)))
        self._write(struct.pack("<256sII", name.encode(), 32 * warps, shared))
        self._write(cubin)
        return index

    def launch(self, kernel, grid, args):
        frame = bytearray(_FRAME.pack(ord("K"), kernel, len(args)))
        frame.extend(struct.pack("<III", *grid))
        for arg in args:
            if isinstance(arg, Buffer):
                frame.extend(struct.pack("<QQ", 1 + arg.offset, arg.id))
            else:
                frame.extend(struct.pack("<QQ", 0, arg))
        self._write(frame)

    def finish(self):
        self._write(_FRAME.pack(ord("Q"), 0, 0))


@contextmanager
def connect(target):
    """Upload one ephemeral worker. Fail closed on short reads and nonzero exits."""
    image = _worker_image()
    with TemporaryFile() as errors, subprocess.Popen(
        _ssh_command(target, len(image)), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=errors, bufsize=0,
    ) as process:
        try:
            worker = _Channel(process, target, image)
            yield worker
            worker.finish()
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
            raise RuntimeError(f"CUDA worker failed on {target.host}: {message or exc}") from exc
        finally:
            process.stdin.close()
            if process.poll() is None:
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
