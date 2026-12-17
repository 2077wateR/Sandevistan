"""Native worker protocol for an explicitly synchronized daily snapshot."""

import struct
from hashlib import sha256

from ._remote_cache import _BLOCK, _FRAME, _ROWS, _SPAN, TransferCache, _copies, _Object

_BLOCK_INFO = struct.Struct("<32sI")
_SLICE = struct.Struct("<32sIII32s")
MAX_BLOCKS = 4096


def _open(channel, slot, mode):
    channel._write(_FRAME.pack(ord("I"), mode, 16) + bytes.fromhex(slot))
    if channel._read(8) != b"SDVDAY01":
        raise ValueError("远端行情目录不可用或正在使用，请稍后重试")


def _prune(channel, mode):
    channel._write(_FRAME.pack(ord("G"), mode, 0))
    if channel._read(8) != b"CLEANED!":
        raise ValueError("未能清理所有远端行情块，请检查目录权限后重试")


def clear(channel, slot, forget):
    _open(channel, slot, 3)
    forget()
    _prune(channel, 3)


def block_rows(stride):
    if not 0 < stride <= _BLOCK:
        raise ValueError("行情单行超过同步上限")
    return min(_ROWS, _BLOCK // stride)


def _parent(obj, previous, hashes):
    if previous is None or previous["digest"] == obj.digest.hex() or previous["step"] != obj.step:
        return
    encoded = bytes.fromhex(previous["rows"])
    old = [encoded[j:j+16] for j in range(0, len(encoded), 16)]
    spans = _copies(old, hashes, obj.step)
    if sum(length - _SPAN.size for _, _, length in spans) > 4:
        obj.base = bytes.fromhex(previous["digest"])
        obj.base_size = len(old) * obj.step
        obj.copies = tuple(spans)


class Snapshot:
    """Transfer immutable, row-aligned blocks and confirm them from disk."""

    def __init__(self, channel, slot, *, verify=False):
        _open(channel, slot, 1 if verify else 2)
        self.channel = channel
        self.sink = None if verify else TransferCache(channel, None)
        self.manifest = bytearray()

    def add(self, data, step, previous):
        content = memoryview(data).cast("B")
        if len(content) % step or not 0 < len(content) <= block_rows(step) * step:
            raise ValueError("行情数据块长度无效")
        if len(self.manifest) >= MAX_BLOCKS * _BLOCK_INFO.size:
            raise ValueError("行情数据块过多，请缩短历史区间")
        digest = sha256(content).digest()
        hashes = [sha256(content[i:i+step]).digest()[:16] for i in range(0, len(content), step)]
        self.manifest.extend(_BLOCK_INFO.pack(digest, len(content)))
        if self.sink is not None:
            obj = _Object(ord("S"), 0, content, digest, step=step)
            _parent(obj, previous, hashes)
            self.sink._queue(obj)
        return {"digest": digest.hex(), "step": step, "rows": b"".join(hashes).hex(), "size": len(content)}

    def flush(self):
        if self.sink is None:
            return 0
        self.sink.flush()
        if self.sink.stats["unsaved"]:
            raise ValueError("无法保存远端行情，请检查磁盘空间和目录权限")
        return self.sink.stats["panelUploaded"]

    def verify(self):
        count = len(self.manifest) // _BLOCK_INFO.size
        self.channel._write(_FRAME.pack(ord("V"), count, len(self.manifest)) + self.manifest)
        if self.channel._read(8) != b"VERIFIED":
            raise ValueError("远端行情完整性校验失败，请重新同步")

    def commit(self):
        _prune(self.channel, 2)


class DailyReader:
    """Bind exact controller inputs to verified remote disk slices, once per window."""

    def __init__(self, channel, slot, blocks, version, *, derived_returns):
        _open(channel, slot, 1)
        self.channel = channel
        self.blocks = blocks
        self.derived_returns = derived_returns
        self.inputs = {}
        self.stats = {"dailyBytes": 0, "dailyReads": 0, "dailyVersion": version,
                      "remoteFactors": 0, "localFactors": 0}

    def bind(self, panels, left):
        self.inputs = {id(t): (name, t, left) for name, t in panels.items()}
        self.left = left

    def bind_terminal(self, terminal, row):
        self.inputs[id(terminal)] = ("close", terminal, row)

    def load(self, buffer, tensor):
        pair = self.inputs.get(id(tensor))
        if pair is None or pair[1] is not tensor:
            return False
        name, _, left = pair
        step = tensor.shape[1] * tensor.element_size()
        height = block_rows(step)
        chunks = self.blocks[name]
        ranges = [(left, len(tensor))]
        # Derived trailing returns always start with NaN in a fresh window.
        if name == "returns" and self.derived_returns and self.left:
            ranges = [(0, 1), (self.left + 1, len(tensor) - 1)]
        request = bytearray()
        pos = 0
        for start, rows in ranges:
            while rows:
                index, offset = divmod(start, height)
                block = chunks[index]
                take = min(rows, height - offset)
                if block["step"] != step or (take + offset) * step > block["size"]:
                    raise ValueError("远端行情维度不匹配，请重新同步")
                raw = tensor[pos:pos+take].detach().cpu().contiguous().numpy()
                request.extend(_SLICE.pack(bytes.fromhex(block["digest"]), block["size"],
                                           offset * step, take * step, sha256(raw).digest()))
                pos += take
                start += take
                rows -= take
        if pos * step != buffer.size:
            raise ValueError("远端行情切片长度不匹配")
        self.channel._write(_FRAME.pack(ord("L"), buffer.id, len(request) // _SLICE.size) + request)
        self.stats["dailyBytes"] += buffer.size
        self.stats["dailyReads"] += 1
        return True
