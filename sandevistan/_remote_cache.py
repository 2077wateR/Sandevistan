"""Opt-in immutable GPU inputs over a native Linux, WSL or Windows worker channel.

The controller keeps only row fingerprints. They are hints for choosing a
parent, never evidence that the worker still has an object. Each manifest
negotiates exact hits and verified parents in one round trip.
"""

from __future__ import annotations

import os
import sqlite3
import struct
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter, time_ns

_FRAME = struct.Struct("<IIQ")
_ITEM = struct.Struct("<IIIIQ32s32s")
_SPAN = struct.Struct("<III")
_U32 = struct.Struct("<I")
_LIMIT = 64 << 20
_BLOCK = 16 << 20
_ROWS = 4096


def state_dir():
    override = os.environ.get("SDV_CACHE_DIR")
    if override:
        return Path(override)
    base = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "sandevistan"


def endpoint_key(target):
    return sha256(f"{target.host}\0{target.port or 22}\0{target.platform}".encode()).hexdigest()


def _copies(previous, current, step):
    """Find contiguous runs even after a rolling window moved or lost rows."""
    positions = {row: i for i, row in enumerate(previous)}
    spans = []
    for i, row in enumerate(current):
        if spans:
            dst, src, length = spans[-1]
            following = src + length
            if dst + length == i and following < len(previous) and previous[following] == row:
                spans[-1] = (dst, src, length + 1)
                continue
        j = i if i < len(previous) and row == previous[i] else positions.get(row)
        if j is not None:
            spans.append((i, j, 1))
    return [(dst * step, src * step, size * step) for dst, src, size in spans]


@dataclass
class _Object:
    op: int
    index: int
    data: memoryview
    digest: bytes
    offset: int = 0
    metadata: bytes = b""
    step: int = 0
    rows: bytes = b""
    base: bytes = b""
    base_size: int = 0
    copies: tuple = ()

    @property
    def footprint(self):
        return max(len(self.data), self.base_size)

    def header(self):
        return _ITEM.pack(
            self.op, self.index, len(self.data), self.base_size, self.offset, self.digest, self.base
        )


class _Parents:
    """A bounded per-host index of strong fingerprints, shared across jobs."""

    def __init__(self, target):
        self.db = None
        self.known = set()
        try:
            directory = state_dir() / "row-index-v1"
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.db = sqlite3.connect(directory / (endpoint_key(target) + ".db"), timeout=0.25)
            self.db.execute("""CREATE TABLE IF NOT EXISTS parents (
                digest BLOB, step INTEGER, rows BLOB, checksum BLOB, updated INTEGER,
                PRIMARY KEY (digest, step))""")
        except (OSError, sqlite3.Error):
            self.close()

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None

    def find(self, obj):
        if not obj.step or self.db is None or (obj.digest, obj.step) in self.known:
            return
        try:
            if self.db.execute(
                "SELECT 1 FROM parents WHERE digest=? AND step=?", (obj.digest, obj.step)
            ).fetchone():
                self.known.add((obj.digest, obj.step))
                return
            rows = [
                sha256(obj.data[i : i + obj.step]).digest()[:16] for i in range(0, len(obj.data), obj.step)
            ]
            obj.rows = b"".join(rows)
            candidates = self.db.execute(
                "SELECT digest, rows, checksum FROM parents WHERE step=? AND length(rows)<=? "
                "ORDER BY updated DESC LIMIT 48",
                (obj.step, _ROWS * 16),
            )
            best = _U32.size
            for digest, encoded, checksum in candidates:
                if (
                    not isinstance(digest, bytes)
                    or len(digest) != 32
                    or not isinstance(encoded, bytes)
                    or not encoded
                    or len(encoded) % 16
                    or len(encoded) // 16 * obj.step > _BLOCK
                    or sha256(digest + encoded).digest() != checksum
                ):
                    continue
                old = [encoded[i : i + 16] for i in range(0, len(encoded), 16)]
                spans = _copies(old, rows, obj.step)
                saved = sum(length - _SPAN.size for _, _, length in spans)
                if saved > best:
                    obj.base, obj.base_size, obj.copies = digest, len(old) * obj.step, tuple(spans)
                    best = saved
                    if saved >= len(obj.data) - _SPAN.size:
                        break
        except sqlite3.Error:
            self.close()

    def remember(self, objects):
        updates = [
            (o.digest, o.step, o.rows, sha256(o.digest + o.rows).digest(), time_ns())
            for o in objects
            if o.rows
        ]
        if self.db is None or not updates:
            return
        try:
            with self.db:
                self.db.executemany("INSERT OR REPLACE INTO parents VALUES (?,?,?,?,?)", updates)
                self.db.execute(
                    "DELETE FROM parents WHERE rowid NOT IN "
                    "(SELECT rowid FROM parents ORDER BY updated DESC LIMIT 192)"
                )
            self.known.update((digest, step) for digest, step, *_ in updates)
        except sqlite3.Error:
            self.close()


class TransferCache:
    def __init__(self, channel, target):
        self.channel = channel
        # Studio snapshots supply their own committed parent per field and
        # block position. Keep those separate from the expiring tensor cache.
        self.parents = _Parents(target) if target is not None else None
        self.pending = []
        self.size = 0
        self.stats = {
            "panelBytes": 0,
            "kernelBytes": 0,
            "panelUploaded": 0,
            "kernelUploaded": 0,
            "hits": 0,
            "patches": 0,
            "misses": 0,
            "unsaved": 0,
            "syncSeconds": 0.0,
            "uploadSeconds": 0.0,
            "lookupSeconds": 0.0,
            "manifests": 0,
        }

    def close(self):
        if self.parents is not None:
            self.parents.close()
        self.pending.clear()

    def _queue(self, obj):
        if self.parents is not None:
            self.parents.find(obj)
        if self.size + obj.footprint > _LIMIT or len(self.pending) >= 256:
            self.flush()
        self.size += obj.footprint
        self.pending.append(obj)

    def module(self, index, cubin, metadata):
        data = memoryview(cubin).cast("B")
        if not 0 < len(data) <= _LIMIT:
            raise ValueError("Invalid compiled kernel size")
        self._queue(_Object(ord("M"), index, data, sha256(data).digest(), metadata=metadata))

    def panel(self, buffer, tensor):
        flat = tensor.detach().contiguous().view(-1)
        itemsize = flat.element_size()
        if flat.numel() * itemsize != buffer.size:
            raise ValueError("Panel size differs from the CUDA worker allocation")
        stride = itemsize * (flat.numel() // max(1, tensor.shape[0])) if tensor.ndim else itemsize
        step = stride if 0 < stride <= _BLOCK else 0
        chunk = min(_ROWS, _BLOCK // step) * step if step else _BLOCK
        offset = 0
        for part in flat.split(chunk // itemsize):
            data = memoryview(part.cpu().numpy()).cast("B")
            self._queue(_Object(ord("P"), buffer.id, data, sha256(data).digest(), offset=offset, step=step))
            offset += len(data)

    def _patch(self, obj):
        send = self.channel._write
        send(_U32.pack(len(obj.copies)))
        pos = 0
        for dst, src, size in obj.copies:
            send(_SPAN.pack(dst, src, size))
            if pos < dst:
                send(obj.data[pos:dst])
            pos = dst + size
        if pos < len(obj.data):
            send(obj.data[pos:])
        return len(obj.data) - sum(span[2] for span in obj.copies)

    def flush(self):
        if not self.pending:
            return
        stats = self.stats
        start = perf_counter()
        channel = self.channel
        channel._write(
            _FRAME.pack(ord("B" if self.parents is not None else "Y"), len(self.pending), self.size)
            + b"".join(obj.header() for obj in self.pending)
        )
        status = channel._read(len(self.pending))
        ready = perf_counter()
        stats["lookupSeconds"] += ready - start
        stats["manifests"] += 1
        uploaded = 0
        for obj, flag in zip(self.pending, status, strict=True):
            kind = "kernel" if obj.op == ord("M") else "panel"
            stats[kind + "Bytes"] += len(obj.data)
            if flag == 0:
                channel._write(obj.data)
                count = len(obj.data)
                stats["misses"] += 1
            elif flag == 1:
                count = 0
                stats["hits"] += 1
            elif flag == 2 and obj.copies:
                count = self._patch(obj)
                stats["patches"] += 1
            else:
                raise RuntimeError("Invalid cache response")
            uploaded += count
            stats[kind + "Uploaded"] += count
            if obj.metadata:
                channel._write(obj.metadata)
        op, unsaved, size = _FRAME.unpack(channel._read(_FRAME.size))
        if op != ord("B") or size != self.size or unsaved > len(self.pending):
            raise RuntimeError("Invalid cache acknowledgment")
        end = perf_counter()
        stats["unsaved"] += unsaved
        stats["syncSeconds"] += end - start
        if uploaded:
            stats["uploadSeconds"] += end - ready
        if not unsaved and self.parents is not None:
            self.parents.remember(self.pending)
        self.pending.clear()
        self.size = 0
