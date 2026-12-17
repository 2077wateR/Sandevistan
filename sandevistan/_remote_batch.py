"""Submit a bounded sequence of CUDA batches and read their results in order."""

import struct

from ._remote_cuda import _FRAME, _Commands, _read_frame

# The native worker bounds both the wire packet and the expanded commands.
_MAX_BYTES = 4 << 20
_MAX_BATCHES = 256
_LENGTHS = struct.Struct("<II")


class _Recording(_Commands):
    def __init__(self):
        self.frames = []

    def _write(self, data):
        # A subsequent group can reuse the parameter array.
        self.frames.append(bytes(data))


class BatchQueue:
    """Only record a program after its immutable inputs are bound on the GPU."""

    def __init__(self, resident):
        self.resident = resident
        self.worker = resident.worker
        self.stats = resident.stats
        self.payload = bytearray()
        self.pending = []
        self.queued = None
        self.previous = ()
        self.expanded = 0

    def prepare(self, program, limit):
        if self.pending and not self.resident.can_chain(program, limit):
            yield from self.flush()
        self.resident.prepare(program, limit, queued=self.queued)

    def submit(self, program, ids, parameters, outputs):
        if not self.worker.supports_bulk or not 1 <= len(outputs) <= 32:
            yield from self.flush()
            self._count(1, len(ids), 0)
            yield ids, program.run(len(ids), parameters, outputs)
            return

        record = _Recording()
        requests = program.issue(record, len(ids), parameters, outputs)
        reads = [_read_frame(*request) for request in requests]
        frames = record.frames + reads
        size = sum(map(len, frames))
        if (self.expanded + size + _LENGTHS.size * (len(self.pending) + 1) > _MAX_BYTES
                or len(self.pending) == _MAX_BATCHES):
            yield from self.flush()
        if size + _LENGTHS.size > _MAX_BYTES:
            self._count(1, len(ids), 0)
            yield ids, program.run(len(ids), parameters, outputs)
            return

        # Only reuse byte-identical trailing commands from this very packet.
        # Parameters, scalar bits, grid dimensions and offsets may all vary.
        suffix = 0
        for current, prior in zip(reversed(frames), reversed(self.previous)):
            if current != prior:
                break
            suffix += len(current)
        self.payload.extend(_LENGTHS.pack(size - suffix, suffix))
        self.payload.extend(b"".join(frames)[:size - suffix])
        self.previous = frames
        self.expanded += size
        self.pending.append((ids, tuple(outputs), requests, reads))
        self.queued = self.resident.state
        # A byte-limit flush above may have just completed an earlier
        # slice of this same program. This slice has no reply yet.
        self.queued.complete = False

    def _count(self, batches, combinations, saved):
        stats = self.stats
        stats["dispatches"] = stats.get("dispatches", 0) + 1
        if batches > 1:
            stats["bulkRequests"] = stats.get("bulkRequests", 0) + 1
            stats["bulkBatches"] = stats.get("bulkBatches", 0) + batches
            stats["bulkCombinations"] = stats.get("bulkCombinations", 0) + combinations
            stats["bulkMaxCombinations"] = max(stats.get("bulkMaxCombinations", 0), combinations)
            stats["bulkSavedBytes"] = stats.get("bulkSavedBytes", 0) + saved

    def flush(self):
        if not self.pending:
            return
        worker = self.worker
        if worker.cache:
            worker.cache.flush()
        count = len(self.pending)
        # Avoid any extra framing for a single batch. All its R frames fit
        # in a pipe, as in download_many. Larger packets are pre-read in C.
        if count == 1:
            packet = self.payload[_LENGTHS.size:]
        else:
            packet = _FRAME.pack(ord("P"), count, len(self.payload)) + self.payload
        worker._write(packet)
        self._count(count, sum(len(item[0]) for item in self.pending), self.expanded - len(packet))
        for i, (ids, names, requests, reads) in enumerate(self.pending):
            results = worker.read_results(requests, reads)
            if count > 1 and worker._read(_FRAME.size) != _FRAME.pack(ord("P"), i, len(reads)):
                raise RuntimeError("Invalid CUDA worker batch response")
            if i + 1 == count:
                self.queued.complete = True
                self.queued = None
            yield ids, dict(zip(names, results, strict=True))
        self.payload.clear()
        self.pending.clear()
        self.previous = ()
        self.expanded = 0
