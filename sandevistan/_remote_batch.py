"""Submit a bounded sequence of CUDA batches and read their results in order."""

import struct
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue

from ._remote_cuda import _FRAME, _Commands, _read_frame

# The native worker bounds both the wire packet and the expanded commands.
_MAX_BYTES = 4 << 20
_MAX_BATCHES = 256
# Bounds for one pinned device I/O slot and one controller-side reply queue.
_SLOT_BYTES = 2 << 20
_MAX_REPLIES = 8 << 20
_STREAM_PACKET_ROWS = 256
_LENGTHS = struct.Struct("<II")
# Match Studio's local scoring bound even if the preceding parameter
# vector already reserved space for more combinations.
_SCORE_LIMIT = 16


class ScoreRows(list):
    """A combined reply with the original floating-point reduction width."""

    def __init__(self, ids, reduction_rows):
        super().__init__(ids)
        self.reduction_rows = reduction_rows


class ScoreGroups:
    """Coalesce small factor vectors within one native assignment."""

    def __init__(self, queue):
        self.queue = queue
        self.parts = []

    def add(self, program, ids, values, outputs):
        queue = self.queue
        width = len(ids)
        merge = program.score_factor is not None and 2 * width <= _SCORE_LIMIT
        limit = _SCORE_LIMIT if merge else width
        if self.parts:
            prev, group, inputs, results = self.parts[-1]
            if (not merge or width != len(group) or (len(self.parts) + 1) * width > min(prev.capacity, limit)
                    or values.keys() != inputs.keys() or outputs != results
                    or not program.same_scores(prev) or not queue.resident.can_chain(program, limit)):
                yield from self.finish()
        if self.parts:
            # The preceding group has not been issued yet. It is guaranteed
            # to run first in the combined program, in the same CUDA stream.
            queue.resident.prepare(program, limit, queued=queue.resident.state)
        else:
            yield from queue.prepare(program, limit)
        if merge and program.capacity >= 2 * width:
            self.parts.append((program, ids, values, outputs))
            return
        for first in range(0, width, program.capacity):
            part = ids[first:first + program.capacity]
            params = {buf: v[first:first + len(part)] for buf, v in values.items()}
            yield from queue.submit(program, part, params, outputs)

    def finish(self):
        if not self.parts:
            return
        parts, self.parts = self.parts, []
        program, ids, values, outputs = parts[-1]
        if len(parts) > 1:
            width = len(ids)
            ids = ScoreRows((i for _, group, _, _ in parts for i in group), width)
            values = {b: [v for _, _, params, _ in parts for v in params[b]] for b in values}
            program.combine_scores((p for p, _, _, _ in parts), width, values)
            stats = self.queue.stats
            stats["scoreBatches"] = stats.get("scoreBatches", 0) + 1
            stats["scoreGroups"] = stats.get("scoreGroups", 0) + len(parts)
            stats["scoreMaxCombinations"] = max(stats.get("scoreMaxCombinations", 0), len(ids))
        yield from self.queue.submit(program, ids, values, outputs)


class _Recording(_Commands):
    def __init__(self):
        self.frames = []

    def _write(self, data):
        # A subsequent group can reuse the parameter array.
        self.frames.append(bytes(data))


def _read_batches(worker, pending, sequence):
    for i, (ids, names, requests, reads) in enumerate(pending):
        results = worker.read_results(requests, reads)
        if sequence is not None and worker._read(_FRAME.size) != _FRAME.pack(ord("P"), sequence | i, len(reads)):
            raise RuntimeError("Invalid CUDA worker batch response")
        yield ids, dict(zip(names, results, strict=True))


class _Flight:
    """The single reader runs independently of the packet builder and writer."""

    def __init__(self, pool, worker, pending, sequence, state):
        self.state = state
        # At most two queues, each bounded by _MAX_REPLIES and _MAX_BATCHES.
        # Never block the reader on a full queue while the writer needs SSH
        # window credit. Only the consuming thread touches the CUDA planner.
        self.rows = SimpleQueue()
        self.future = pool.submit(self._receive, worker, pending, sequence)

    def _receive(self, worker, pending, sequence):
        try:
            for item in _read_batches(worker, pending, sequence):
                self.rows.put(item)
        finally:
            self.rows.put(None)

    def __iter__(self):
        while (item := self.rows.get()) is not None:
            yield item
        self.future.result()


class BatchQueue:
    """Only record a program after its immutable inputs are bound on the GPU."""

    def __init__(self, resident, *, pipeline=False, chunked=False):
        self.resident = resident
        self.worker = resident.worker
        self.stats = resident.stats
        self.pipeline = pipeline and self.worker.supports_pipeline
        self.chunked = self.pipeline and chunked
        self.reader = None
        self.flight = None
        self._clear()

    def close(self):
        if self.reader is not None:
            if self.flight is not None:
                self.worker.abort()
            self.reader.shutdown(wait=True, cancel_futures=True)

    def _clear(self):
        self.reply_bytes = 0
        self.fits_slot = True
        self.payload = bytearray()
        self.pending = []
        self.queued = None
        self.previous = ()
        self.expanded = 0
        self.combinations = 0

    def prepare(self, program, limit):
        if (self.pending or self.flight is not None) and not self.resident.can_chain(program, limit):
            # Drain both packets before a module reset or a panel replacement.
            yield from self.flush()
        previous = self.queued
        if previous is None and self.flight is not None:
            previous = self.flight.state
        self.resident.prepare(program, limit, queued=previous)

    def submit(self, program, ids, parameters, outputs):
        # Streaming tiles must be sent and consumed in order, never captured
        # as an entire dataset in an in-memory packet.
        if not self.worker.supports_bulk or not 1 <= len(outputs) <= 32 or program.before_launch is not None:
            yield from self.flush()
            self._count(1, len(ids), 0)
            yield ids, program.run(len(ids), parameters, outputs)
            return

        record = _Recording()
        requests = program.issue(record, len(ids), parameters, outputs)
        reads = [_read_frame(*request) for request in requests]
        frames = record.frames + reads
        size = sum(map(len, frames))
        # Start scoring a ready part of the assignment while the controller
        # prepares programs for the rest of the rows.
        if self.chunked and self.pending and self.combinations + len(ids) > _STREAM_PACKET_ROWS:
            yield from self.dispatch(prefetch=True)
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
        self.combinations += len(ids)
        reply_bytes = sum(_FRAME.unpack(frame)[2] for frame in reads)
        self.reply_bytes += reply_bytes
        self.fits_slot &= size + reply_bytes <= _SLOT_BYTES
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

    def _drain(self):
        if self.flight is not None:
            yield from self.flight
            if self.flight.state is not self.queued:
                self.flight.state.complete = True
            self.flight = None

    def dispatch(self, *, prefetch=False):
        """Post B before consuming A. Never keep more than one packet ahead."""
        if not self.pending:
            return
        worker = self.worker
        staged = self.pipeline and self.fits_slot
        ahead = staged and prefetch and self.reply_bytes <= _MAX_REPLIES
        if not ahead:
            yield from self._drain()
        if worker.cache:
            worker.cache.flush()
        count = len(self.pending)
        if staged:
            sequence = (worker.packet_sequence & 0xffff) << 16
            worker.packet_sequence += 1
            packet = _FRAME.pack(ord("S"), sequence | count, len(self.payload)) + self.payload
        elif count == 1:
            sequence = None
            packet = self.payload[_LENGTHS.size:]
        else:
            sequence = 0
            packet = _FRAME.pack(ord("P"), count, len(self.payload)) + self.payload
        worker._write(packet)
        self._count(count, self.combinations, self.expanded - len(packet))
        if ahead:
            if self.reader is None:
                self.reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sdv-replies")
            previous = self.flight
            self.flight = _Flight(self.reader, worker, self.pending, sequence, self.queued)
            if previous is not None:
                yield from previous
                if previous.state is not self.queued:
                    previous.state.complete = True
        else:
            yield from _read_batches(worker, self.pending, sequence)
            self.queued.complete = True
        self._clear()

    def flush(self):
        yield from self.dispatch()
        yield from self._drain()
