"""Large native Studio assignments, packet boundaries and ordered GPU replies."""

import itertools
import struct

import numpy as np
import pytest

from studio import engine, parallel
from studio.templates import default_config
from studio.tests.test_market_sync import NATIVE, package_for, run_action, source
from studio.tests.test_market_sync import fixture as fixture


def legacy_handshake(wire, monkeypatch):
    read = wire._Channel._read

    def legacy(self, n):
        payload = read(self, n)
        if n == wire._HELLO.size and payload[:8] in (b"SDVCUDA2", b"SDVCUDA3"):
            payload[:8] = b"SDVCUDA1"
        return payload

    monkeypatch.setattr(wire._Channel, "_read", legacy)


@pytest.fixture(params=[False, True], ids=["no-order-space", "merged"])
def merged_scores(request, monkeypatch):
    """Exercise the original SDVCUDA3 packet path as well as the wider one."""
    from sandevistan import _remote_program as remote

    if not request.param:
        fits = remote.ResidentPrograms.fits

        def limited(self, program, count=1):
            if program.return_order is None:
                return fits(self, program, count)
            with monkeypatch.context() as patch:
                fixed, per_combo = program.buffer_sizes()
                room = fixed + count * per_combo - 1
                patch.setattr(self.worker, "free", remote.memory_reserve(self.worker.total) + room)
                if count > 1:
                    assert fits(self, program) and self.pending
                assert not fits(self, program, count) and not self.pending
            return False

        monkeypatch.setattr(remote.ResidentPrograms, "fits", limited)
    return request.param


def test_native_claims_grow_after_probe_and_preserve_the_tail():
    for adaptive in (False, True):
        q = parallel.Guided(10003, 1, 2, pending=[10003], adaptive=adaptive, group=2)
        got = [q.claim(0, 0, 0), q.claim(1, 0, 0, bulk=True)]
        assert list(map(len, got)) == [8, 8]
        assert len(chunk := q.claim(1, 0, .04, bulk=True)) <= 32
        got.append(chunk)
        got.append(q.claim(1, 0, .08, bulk=True))
        assert 32 < len(got[-1]) <= parallel.REMOTE_CLAIM
        running = {0, 1}
        for now in itertools.count(1):
            if not running:
                break
            for rank in sorted(running):
                ids = q.claim(rank, 0, now, bulk=rank == 1)
                assert len(ids) <= (parallel.REMOTE_CLAIM if rank else 32)
                if not ids:
                    running.remove(rank)
                got.append(ids)
        assert list(itertools.chain.from_iterable(got)) == list(range(10003))


@NATIVE
@pytest.mark.parametrize(("axis", "count"), [("period", 96), ("weights", 96), ("weights", 256)])
def test_many_native_batches_one_submission_and_bitwise_legacy_parity(fixture, monkeypatch, axis, count, merged_scores):
    from sandevistan import _remote_cuda as wire

    node, _ = fixture
    source()
    package = package_for(node)
    package["marketVersion"] = run_action(package, "sync")["version"]
    cfg = default_config() | {"start": "2023-02-15", "end": "2023-05-10"}
    if axis == "period":
        cfg["axes"] = [{"name": "window", "values": [2, 3, 4]},
                       {"name": "period", "values": list(range(2, 18))},
                       {"name": "weight", "values": [.1, .9]}]
    else:
        cfg.update(code="score = close * weight + volume",
                   axes=[{"name": "weight", "values": list(range(1, count + 1))}])

    def run():
        queue = iter(range(count))
        rows = []
        stats = engine.evaluate(cfg, 0, package=package, shard=[0, 1],
                                pull=lambda _: list(itertools.islice(queue, count)),
                                emit=lambda **event: rows.extend(event.get("batch", ())))
        assert sorted(r["id"] for r in rows) == list(range(count))
        return rows, stats["transfer"]

    actual, stats = run()
    assert stats["bulkRequests"] == 1
    if axis == "period" and merged_scores:
        assert stats["bulkBatches"] == stats["scoreBatches"] == 6
        assert stats["scoreGroups"] == 48 and stats["scoreMaxCombinations"] == 16
    else:
        assert stats["bulkBatches"] == (48 if axis == "period" else count // 16)
        assert not stats.get("scoreBatches")
    assert stats["bulkCombinations"] == count and stats["bulkMaxCombinations"] == count
    assert stats["bulkSavedBytes"] > 0
    assert stats["panelUploaded"] == 0
    legacy_handshake(wire, monkeypatch)
    expected, old = run()
    assert not old.get("bulkRequests") and actual == expected
    assert stats["sent"] < old["sent"]


@pytest.fixture
def local_transport(monkeypatch):
    import torch

    from sandevistan import _remote_cuda as wire

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setattr(wire, "_ssh_command", lambda _, n: ["sh", "-c", wire._bootstrap(n)])
    return wire.RemoteGPU("worker.invalid", timeout=10)


@NATIVE
def test_packet_exceeds_pipe_and_splits_by_bytes_without_retaining_arrays(local_transport, monkeypatch):
    from sandevistan import _remote_batch as bulk
    from sandevistan import _remote_cuda as wire
    from sandevistan._remote_kernels import _shift
    from sandevistan._remote_program import Program, ResidentPrograms

    # Each upload AND reply is larger than a typical SSH pipe. Two fit a
    # packet, but a third one must wait until the first replies are drained.
    monkeypatch.setattr(bulk, "_MAX_BYTES", 300_000)
    n = 32768
    with wire.connect(local_transport) as worker:
        stats = {}
        resident = ResidentPrograms(worker, stats)
        queue = bulk.BatchQueue(resident)
        program = Program(resident)
        src, dst = program.array(n), program.array(n, clear=True)
        program.add(_shift, (n // 256, 1), src, dst, n, 1, 0, BLOCK=256)
        assert not list(queue.prepare(program, 1))
        data = np.zeros(n, dtype=np.float32)
        packets = []
        write = worker._write

        def record(packet):
            packets.append(len(packet))
            write(packet)

        monkeypatch.setattr(worker, "_write", record)
        received = []
        for i in range(5):
            data[:] = i + 1
            received.extend(queue.submit(program, [i], {src: data}, {"dst": dst}))
            assert not resident.state.complete
        data[:] = 0
        received.extend(queue.flush())
        assert resident.state.complete
        assert len(packets) == stats["dispatches"] == 3 and max(packets) > 260_000
        assert stats["bulkBatches"] == 4 and stats["bulkRequests"] == 2
        assert not queue.pending and not queue.payload
        assert len(received) == 5
        for i, (ids, results) in enumerate(received):
            assert ids == [i]
            np.testing.assert_array_equal(results["dst"], np.full((1, n), i + 1))
        resident.close()


@NATIVE
def test_capacity_limited_slices_different_layouts_and_two_windows(fixture, monkeypatch):
    from sandevistan import _remote_program as remote

    node, _ = fixture
    source()
    package = package_for(node)
    package["marketVersion"] = run_action(package, "sync")["version"]
    cfg = default_config() | {
        "runtimePeriods": False,
        "start": "2023-02-15", "end": "2023-03-10",
        "extraRanges": [{"start": "2023-06-01", "end": "2023-07-24"}],
        "axes": [{"name": "window", "values": [3, 4]},
                 {"name": "period", "values": [2, 1, 4, 5]},
                 {"name": "weight", "values": [.1, .2, .3, .4, .5, .6, .7]}],
    }
    original = remote.Program.prepare

    def limited(self, limit, margin):
        return original(self, min(3, limit), margin)

    monkeypatch.setattr(remote.Program, "prepare", limited)
    windows = [iter(range(56)), iter(range(56))]
    rows = []
    sizes = []

    def receive(**event):
        if "batch" in event:
            sizes.append(len(event["batch"]))
            rows.extend(event["batch"])

    stats = engine.evaluate(cfg, 0, package=package, shard=[0, 1],
                            pull=lambda w: list(windows[w]), emit=receive)
    assert stats["completed"] == 112 and max(sizes) == 3 and min(sizes) == 1
    assert stats["transfer"]["dispatches"] >= 6
    assert stats["transfer"]["bulkBatches"] > 20
    assert [r["id"] for r in rows] == list(range(56)) * 2
    # Use the same slice sizes as the queued path when testing exact equality.
    expected = []
    from sandevistan import _remote_cuda as wire
    legacy_handshake(wire, monkeypatch)
    windows = [iter(range(56)), iter(range(56))]
    engine.evaluate(cfg, 0, package=package, shard=[0, 1], pull=lambda w: list(windows[w]),
                    emit=lambda **event: expected.extend(event.get("batch", ())))
    assert rows == expected


@NATIVE
@pytest.mark.parametrize("body", [
    struct.pack("<II", 0, 16),                       # no predecessor
    struct.pack("<II", 16, 0) + b"short",            # length past packet
    struct.pack("<II", 16, 0) + struct.pack("<IIQ", ord("D"), 0, 0),  # forbidden reset
    struct.pack("<II", 16, 0) + struct.pack("<IIQ", ord("K"), 512, 1),
])
@pytest.mark.parametrize("opcode", ["P", "S"])
def test_malformed_native_packets_are_rejected(local_transport, body, opcode):
    from sandevistan import _remote_cuda as wire

    with pytest.raises(RuntimeError, match="invalid (bulk|launch)"), wire.connect(local_transport) as worker:
        worker._write(wire._FRAME.pack(ord(opcode), 1, len(body)) + body)
        worker._read(1)


@NATIVE
def test_wrong_batch_index_is_never_emitted(fixture, monkeypatch, merged_scores):
    from sandevistan import _remote_cuda as wire

    node, _ = fixture
    package = package_for(node)
    cfg = default_config("demo") | {"start": "2024-01-02", "end": "2024-02-01"}
    original = wire._Channel._read
    replies = []

    def read(self, n):
        data = original(self, n)
        if n == 16 and data[:4] == b"P\0\0\0":
            replies.append(wire._FRAME.unpack(data)[1])
            if len(replies) == 2:
                data[4:8] = bytes(4)
        return data

    if merged_scores:
        cfg["axes"] = [{"name": "window", "values": [2, 3, 4]},
                       {"name": "period", "values": list(range(2, 10))},
                       {"name": "weight", "values": [.1, .9]}]
    ids = iter(range(48 if merged_scores else 12))
    rows = []
    monkeypatch.setattr(wire._Channel, "_read", read)
    with pytest.raises(ValueError, match="运行包启动或执行失败"):
        engine.evaluate(cfg, 0, package=package, shard=[0, 1], pull=lambda _: list(ids),
                        emit=lambda **event: rows.extend(event.get("batch", ())))
    assert replies == [0, 1]
    assert [row["id"] for row in rows] == list(range(16 if merged_scores else 2))


@NATIVE
@pytest.mark.parametrize("mode", ["pause", "disconnect"])
def test_only_committed_batches_survive_interruption_and_resume(fixture, monkeypatch, tmp_path, mode, merged_scores):
    from contextlib import closing

    from sandevistan import _remote_cuda as wire
    from studio import jobs, stream_store, streaming

    node, _ = fixture
    package = package_for(node)
    cfg = default_config("demo") | {
        "start": "2024-01-02", "end": "2024-02-09",
        "axes": [{"name": "window", "values": [2, 3, 4]},
                 {"name": "period", "values": list(range(2, 18))},
                 {"name": "weight", "values": [.1, .9]}],
    }
    path = tmp_path / "checkpoint.sqlite"
    targets = [(node, {"config": cfg, "package": package})]
    combos = engine.validate(cfg, stream=True).combos
    original = wire._Channel._read
    seen, accepted = [], []

    def read(self, n):
        data = original(self, n)
        if n == 16 and data[:4] == b"P\0\0\0":
            seen.append(wire._FRAME.unpack(data)[1])
            if len(seen) == (2 if merged_scores else 3):
                raise EOFError("test mid-packet disconnect")
        return data

    def run(resume):
        job = {"id": "a" * 32, "resuming": resume, "state": "running",
               "devices": [{"done": 0, "total": 0 if resume else 96, "ordinal": 0, "node": "test"}]}
        with closing(jobs.Scheduler()) as scheduler, closing(streaming.Pipeline(
            path, scheduler, job, targets, combos,
        )) as queue:
            def receive(**event):
                if "packageReady" in event:
                    queue.package_ready(0)
                    return
                queue.receive(0, event)
                if "batch" in event:
                    accepted.extend(row["id"] for row in event["batch"])
                    if not resume and mode == "pause":
                        job["pausing"] = True

            stats = engine.evaluate(cfg, 0, package=package, shard=[0, 1],
                                    pull=lambda w: queue.claim(0, w), emit=receive)
            queue.store.finish(queue.verify([stats]), .1, resume)
            assert stats["transfer"]["bulkRequests"] > 0

    if mode == "disconnect":
        with monkeypatch.context() as patch:
            patch.setattr(wire._Channel, "_read", read)
            with pytest.raises(ValueError, match="运行包启动或执行失败"):
                run(False)
        assert seen == ([0, 1] if merged_scores else [0, 1, 2])
    else:
        run(False)
    saved = 32 if mode == "pause" else (16 if merged_scores else 4)
    with stream_store.reader(path) as db:
        info = stream_store.summary(db)
        assert info["state"] == "paused"
        assert info["done"] == len(accepted) == saved
    run(True)
    assert accepted == list(range(96))
    with stream_store.reader(path) as db:
        info = stream_store.summary(db)
        assert info["state"] == "done" and info["done"] == 96
        assert info["restored"] == saved
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert db.execute("SELECT count(*) FROM details").fetchone() == (96,)


@NATIVE
def test_tight_memory_discards_unloaded_modules_and_uses_controller(fixture, monkeypatch):
    from sandevistan import _remote_cuda as wire
    from sandevistan import _remote_program as remote

    node, _ = fixture
    package = package_for(node)
    cfg = default_config("demo") | {
        "start": "2024-01-02", "end": "2024-02-09",
        "axes": [{"name": "window", "values": [3, 4]},
                 {"name": "period", "values": [2, 5, 7]},
                 {"name": "weight", "values": [.1, .9]}],
    }
    fits = remote.ResidentPrograms.fits
    rejected = []

    def limited(self, program, count=1):
        free = self.worker.free
        self.worker.free = remote.memory_reserve(self.worker.total) + 1
        try:
            assert self.pending and not fits(self, program, count) and not self.pending
            rejected.append(program.return_order is not None)
            return False
        finally:
            self.worker.free = free

    with monkeypatch.context() as m:
        m.setattr(remote.ResidentPrograms, "fits", limited)
        fallback = engine.evaluate(cfg, 0, package=package)
    assert rejected == [True, False] * 6
    assert fallback["transfer"]["panelUploaded"] > 0
    legacy_handshake(wire, monkeypatch)
    legacy = engine.evaluate(cfg, 0, package=package)
    assert fallback["rows"] == legacy["rows"]


@NATIVE
def test_many_native_signal_rules_one_packet(fixture):
    from studio.tests.test_signals import config

    node, _ = fixture
    source()
    package = package_for(node)
    package["marketVersion"] = run_action(package, "sync")["version"]
    cfg = config("buy = cross_up(rolling_mean(close, 3), close)\nsell = close > delay(close, 1)\n"
                 "stop_loss = loss", [("loss", [i / 1000 for i in range(1, 97)])],
                 dataset="daily", start="2023-02-01", end="2023-05-10")
    local = engine.evaluate(cfg, 0)
    native = engine.evaluate(cfg, 0, package=package)
    assert local["rows"] == native["rows"]
    stats = native["transfer"]
    assert stats["bulkRequests"] == 1 and stats["bulkBatches"] == 6
    assert stats["bulkCombinations"] == 96 and stats["panelUploaded"] == 0
    rows = []
    cursor = iter(range(96))

    def request(_):
        return list(itertools.islice(cursor, 32))

    streamed = engine.evaluate(cfg, 0, package=package, shard=[0, 1], pull=request, prefetch=request,
                               emit=lambda **e: rows.extend(e.get("batch", ())))
    assert rows == local["rows"]
    assert streamed["transfer"]["asyncPackets"] == 3


@NATIVE
def test_native_double_buffer_receives_b_before_reading_a(local_transport, monkeypatch):
    from threading import Event

    from sandevistan import _remote_cuda as wire
    from sandevistan._remote_batch import BatchQueue
    from sandevistan._remote_kernels import _shift
    from sandevistan._remote_program import Program, ResidentPrograms

    n = 131072
    with wire.connect(local_transport) as worker:
        assert worker.supports_pipeline
        resident = ResidentPrograms(worker, {})
        program = Program(resident)
        src, dst = program.array(n), program.array(n, clear=True)
        program.add(_shift, (n // 256, 1), src, dst, n, 1, 0, BLOCK=256)
        queue = BatchQueue(resident, pipeline=True)
        assert not list(queue.prepare(program, 1))
        sent = Event()
        read = worker.read_results
        write = worker._write
        packets = []

        def hold(*args):
            # The reply is much larger than stdout's pipe. The worker can
            # only receive B in full if it continues consuming stdin.
            assert sent.wait(5), "blocked waiting for a response to packet A"
            return read(*args)

        def send(data):
            write(data)
            if data[:4] == b"S\0\0\0":
                packets.append(len(data))
                if len(packets) == 2:
                    sent.set()

        monkeypatch.setattr(worker, "read_results", hold)
        monkeypatch.setattr(worker, "_write", send)
        got = []
        try:
            for k in range(4):
                for j in range(2):
                    i = 2 * k + j
                    values = np.full(n, i + 1, dtype=np.float32)
                    assert not list(queue.submit(program, [i], {src: values}, {"dst": dst}))
                    values[:] = -1
                got.extend(queue.dispatch(prefetch=True))
                assert len(got) == 2 * k and not resident.state.complete
            got.extend(queue.flush())
            assert len(got) == 8 and resident.state.complete
        finally:
            queue.close()
        for i, (ids, rows) in enumerate(got):
            assert ids == [i]
            np.testing.assert_array_equal(rows["dst"], np.full((1, n), i + 1))
        assert len(packets) == 4 and min(packets) > 1 << 20
        info = worker.pipeline_stats()
        assert info["asyncPackets"] == 4 and 1 <= info["prefetchHits"] <= 3
        assert info["asyncBatches"] == 8 and not info["syncFallbackBatches"]
        resident.close()


@NATIVE
@pytest.mark.parametrize("protocol", [2, 3])
def test_ordered_prefetch_across_layout_switches_and_windows(fixture, monkeypatch, protocol, merged_scores):
    from sandevistan import _remote_cuda as wire

    node, _ = fixture
    source()
    package = package_for(node)
    package["marketVersion"] = run_action(package, "sync")["version"]
    cfg = default_config() | {
        "runtimePeriods": False,
        "start": "2023-02-15", "end": "2023-04-10",
        "extraRanges": [{"start": "2023-06-01", "end": "2023-07-24"}],
        "axes": [{"name": "window", "values": [3, 4, 5, 6]},
                 {"name": "period", "values": [2, 3, 4, 5, 1, 6, 7, 8]},
                 {"name": "weight", "values": [.1, .2, .3, .4]}],
    }

    def run(ahead):
        rows, offers = [], []
        cursor = [iter(range(128)), iter(range(128))]

        def pull(w):
            return list(itertools.islice(cursor[w], 16))

        def prefetch(w):
            offered = pull(w)
            if offered:
                offers.append((w, offered[0], len(rows)))
            return offered

        result = engine.evaluate(cfg, 0, package=package, shard=[0, 1], pull=pull,
                                 prefetch=prefetch if ahead else None,
                                 emit=lambda **e: rows.extend(e.get("batch", ())))
        assert [row["id"] for row in rows] == list(range(128)) * 2
        return rows, offers, result["transfer"]

    read = wire._Channel._read

    def old(self, n):
        data = read(self, n)
        if n == wire._HELLO.size and data[:8] == b"SDVCUDA3":
            data[:8] = b"SDVCUDA2"
        return data

    with monkeypatch.context() as m:
        m.setattr(wire._Channel, "_read", old)
        expected, offers, old_stats = run(True)
        assert not offers and not old_stats.get("asyncPackets")
    if protocol == 2:
        monkeypatch.setattr(wire._Channel, "_read", old)
    actual, offers, stats = run(True)
    assert actual == expected
    if protocol == 3:
        assert any(w * 128 + first > done for w, first, done in offers)
        assert stats["asyncPackets"] > 1 and stats["asyncBatches"] == (24 if merged_scores else 64)
        if merged_scores:
            assert stats["scoreBatches"] == 16 and stats["scoreGroups"] == 56
    else:
        assert not offers and stats["bulkRequests"] == old_stats["bulkRequests"]


@NATIVE
def test_volume_reversal_automatically_loads_one_layout_per_window(fixture):
    node, _ = fixture
    source()
    package = package_for(node)
    package["marketVersion"] = run_action(package, "sync")["version"]
    cfg = default_config() | {
        "start": "2023-02-15", "end": "2023-04-10",
        "extraRanges": [{"start": "2023-06-01", "end": "2023-07-24"}],
        "axes": [{"name": "window", "values": [1, 4]},
                 {"name": "period", "values": [1, 7]},
                 {"name": "weight", "values": [.2, .4]}],
    }

    def run(config):
        rows, cursor = [], [iter(range(8)), iter(range(8))]

        def claim(window):
            return list(itertools.islice(cursor[window], 4))

        outcome = engine.evaluate(config, 0, package=package, shard=[0, 1], pull=claim, prefetch=claim,
                                  emit=lambda **event: rows.extend(event.get("batch", ())))
        assert [r["id"] for r in rows] == list(range(8)) * 2
        return outcome, rows

    reference, expected = run(cfg | {"runtimePeriods": False})
    result, actual = run(cfg)
    assert "periodExecution" not in reference
    assert actual == expected
    execution = result["periodExecution"]
    assert execution["periodFormulaBuilds"] == execution["periodPlanBuilds"] == 2
    assert execution["periodProgramAttempts"] == execution["periodProgramBuilds"] == 2
    assert execution["nativeLayoutBuilds"] == execution["returnOrderBuilds"] == 2
    assert execution["periodFallbackWindows"] == 0


@NATIVE
@pytest.mark.parametrize("interruption", ["pause", "disconnect", "bad_sequence"])
def test_prefetch_restores_only_durable_rows(fixture, monkeypatch, tmp_path, interruption):
    from contextlib import closing
    from threading import Event
    from threading import enumerate as active_threads

    from sandevistan import _remote_cuda as wire
    from studio import jobs, stream_store, streaming

    node, _ = fixture
    package = package_for(node)
    cfg = default_config("demo") | {
        "start": "2024-01-02", "end": "2024-02-09",
        "code": "score = close * weight + volume",
        "axes": [{"name": "weight", "values": list(range(1, 129))}],
    }
    path = tmp_path / "checkpoint.sqlite"
    targets = [(node, {"config": cfg, "package": package})]
    combos = engine.validate(cfg, stream=True).combos
    monkeypatch.setattr(parallel, "native_target", lambda rate, minimum=32: 32)
    accepted, ahead = [], []
    third = Event()
    read, write = wire._Channel._read, wire._Channel._write

    def send(self, payload):
        write(self, payload)
        if isinstance(payload, bytes) and payload.startswith(b"S\0\0\0") and wire._FRAME.unpack_from(payload)[1] >> 16 == 2:
            third.set()

    def corrupt(self, size):
        payload = read(self, size)
        if size == wire._FRAME.size and payload[:4] == b"P\0\0\0":
            op, idx, count = wire._FRAME.unpack(payload)
            if idx == 1 << 16:
                assert third.wait(5)
                if interruption == "disconnect":
                    raise EOFError("disconnect with next packet outstanding")
                if interruption == "bad_sequence":
                    return wire._FRAME.pack(op, 0, count)
        return payload

    def run(resume):
        job = {"id": "c" * 32, "resuming": resume, "state": "running",
               "devices": [{"done": 0, "total": 0 if resume else 128, "ordinal": 0, "node": "test"}]}
        with closing(jobs.Scheduler()) as scheduler, closing(streaming.Pipeline(
            path, scheduler, job, targets, combos,
        )) as queue:
            def receive(**event):
                if "packageReady" in event:
                    return queue.package_ready(0)
                queue.receive(0, event)
                accepted.extend(row["id"] for row in event.get("batch", ()))

            def prefetch(w):
                ids = queue.prefetch(0, w)
                if ids and not resume:
                    assert not set(ids) & queue.inflight[0]
                    assert set(ids) == queue.ahead[0]
                    with pytest.raises(ValueError, match="预取"):
                        queue.prefetch(0, w)
                    with pytest.raises(ValueError, match="组合与分配"):
                        queue.receive(0, {"batch": [{"id": ids[0]}]})
                    ahead.extend(ids)
                    with scheduler.lock:
                        job["pausing"] = True
                return ids

            result = engine.evaluate(cfg, 0, package=package, shard=[0, 1],
                                     pull=lambda w: queue.claim(0, w), prefetch=prefetch, emit=receive)
            queue.store.finish(queue.verify([result]), .1, resume)

    with monkeypatch.context() as patch:
        patch.setattr(wire._Channel, "_write", send)
        patch.setattr(wire._Channel, "_read", corrupt)
        if interruption == "pause":
            run(False)
        else:
            with pytest.raises(ValueError, match="运行包启动或执行失败"):
                run(False)
    assert third.is_set() and ahead == list(range(64, 96))
    assert not any(t.name.startswith("sdv-replies") for t in active_threads())
    saved = 96 if interruption == "pause" else 32
    assert accepted == list(range(saved))
    with stream_store.reader(path) as db:
        info = stream_store.summary(db)
        assert info["state"] == "paused" and info["done"] == saved
    run(True)
    assert accepted == list(range(128))
    with stream_store.reader(path) as db:
        info = stream_store.summary(db)
        assert info["state"] == "done" and info["restored"] == saved
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert db.execute("SELECT count(*) FROM details").fetchone() == (128,)


@NATIVE
def test_native_summary_overlaps_preparation_and_finishes_before_next_claim():
    from threading import Event

    import torch

    from studio.remote_package import _publish_async

    started, prepared = Event(), Event()
    published = []

    def summarize(part, result):
        if part == [0]:
            started.set()
            assert prepared.wait(5), "preparation waited for the previous summary"
        return result["gross"]

    def publish(part, value):
        published.append((part, value.item()))

    def prefetch():
        # The scheduler sees these rows before the next control message.
        assert published == [([0], 1.0), ([1], 2.0)]

    def responses(reserve):
        yield [0], {"gross": np.array([1.0])}
        assert started.wait(5), "the summary did not start on its own thread"
        prepared.set()
        yield [1], {"gross": np.array([2.0])}
        reserve()
        yield [2], {"gross": np.array([3.0])}

    _publish_async(responses, prefetch, summarize, publish, torch.device("cuda", 0), {})
    assert published == [([0], 1.0), ([1], 2.0), ([2], 3.0)]


@NATIVE
@pytest.mark.parametrize("fallback", ["partial_oom", "slot", "reply_limit", "thread"])
def test_pipeline_resource_limits_preserve_order_and_values(fixture, tmp_path, monkeypatch, fallback):
    from pathlib import Path
    from shutil import copyfile

    from sandevistan import _remote_batch as bulk
    from sandevistan import _remote_cuda as wire

    node, _ = fixture
    package = package_for(node)
    cfg = default_config("demo") | {
        "start": "2024-01-02", "end": "2024-02-09",
        "code": "score = close * weight + volume",
        "axes": [{"name": "weight", "values": list(range(1, 129))}],
    }

    def run():
        rows, requests = [], []
        cursor = iter(range(128))

        def claim(_):
            return list(itertools.islice(cursor, 64))

        def prefetch(w):
            requests.append(w)
            return claim(w)

        result = engine.evaluate(cfg, 0, package=package, shard=[0, 1], pull=claim,
                                 prefetch=prefetch, emit=lambda **e: rows.extend(e.get("batch", ())))
        return rows, requests, result["transfer"]

    expected, offers, stats = run()
    assert offers and stats["asyncBatches"] == 8
    if fallback in {"partial_oom", "thread"}:
        # Inject failure in the temporary native binary only. For an OOM
        # the first slot and part of the second have already been allocated.
        root = Path(wire.__file__).parent
        for path in [root / "_cuda_worker.c", *root.glob("_cuda_*.h")]:
            copyfile(path, tmp_path / path.name)
        header = tmp_path / "_cuda_pipeline.h"
        original = header.read_text()
        if fallback == "partial_oom":
            changed = original.replace("if ((rc = cuMemAllocHost", "if (i) return CUDA_ERROR_OUT_OF_MEMORY;\n"
                                       "        if ((rc = cuMemAllocHost")
        else:
            changed = original.replace("executing = pthread_create", "executing = 0 && pthread_create")
        assert changed != original
        header.write_text(changed)
        with monkeypatch.context() as patch:
            patch.setattr(wire, "__file__", str(tmp_path / "_remote_cuda.py"))
            image = wire._worker_image.__wrapped__()
        monkeypatch.setattr(wire, "_worker_image", lambda: image)
    elif fallback == "slot":
        monkeypatch.setattr(bulk, "_SLOT_BYTES", 64)
    else:
        monkeypatch.setattr(bulk, "_MAX_REPLIES", 64)
    actual, offers, stats = run()
    assert actual == expected
    if fallback == "slot":
        assert offers == [0, 0] and not stats.get("asyncPackets") and stats["bulkRequests"] == 2
    elif fallback == "reply_limit":
        assert offers == [0, 0] and stats["asyncBatches"] == 8 and stats["prefetchHits"] == 0
    elif fallback == "thread":
        assert offers and stats["inlinePackets"] == 2 and stats["asyncBatches"] == 8
    else:
        assert offers and stats["syncFallbackBatches"] == 8 and stats["asyncBatches"] == 0


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
def test_guided_lookahead_preserves_reservations_and_sparse_windows(adaptive, sparse):
    from heapq import heapify, heappop, heappush

    width, ranks = 10004, 3
    remaining = [[], list(range(1, width, 3)), list(range(0, width, 2))] if sparse else [list(range(width))] * 3
    q = parallel.Guided(width, len(remaining), ranks, pending=list(map(len, remaining)),
                        adaptive=adaptive, group=2)
    cursors = list(map(iter, remaining))
    seen = [set() for _ in remaining]
    clock = [(0, 0), (.3, 1), (4., 2)]
    heapify(clock)
    pending = [0] * ranks
    reserved = [0] * ranks
    speeds = [135, 75, 28]
    offers = 0

    def assign(w, n):
        ids = set(itertools.islice(cursors[w], n))
        assert n == len(ids) and not seen[w] & ids
        seen[w].update(ids)

    while clock:
        now, rank = heappop(clock)
        w = q.window[rank]
        if w == len(remaining):
            continue
        if pending[rank]:
            q.measure(rank, now)
            n = pending[rank]
            pending[rank] = 0
            q.inflight[rank] = (n, now)
        else:
            n = len(q.claim(rank, w, now, bulk=rank > 0))
            if not n:
                heappush(clock, (now, rank))
                continue
            assign(w, n)
        assert 0 < n <= (parallel.REMOTE_CLAIM if rank else 32)
        reserved[rank] += n
        if rank:
            before = (list(q.samples), list(q.inflight), q.reserved)
            extra = q.reserve_next(rank, w)
            assert before == (q.samples, q.inflight, q.reserved)
            if extra:
                assert q.samples[rank] >= 2 and 0 < extra <= parallel.REMOTE_CLAIM and extra % q.group == 0
                assert q.remaining >= q.reserved and q.left[w] >= q.reserved
                assign(w, extra)
                pending[rank] = extra
                offers += 1
        assert q.remaining == sum(q.left)
        heappush(clock, (now + n / speeds[rank], rank))

    assert offers and all(reserved) and sum(reserved) == sum(map(len, remaining))
    assert q.remaining == 0 and seen == list(map(set, remaining))
