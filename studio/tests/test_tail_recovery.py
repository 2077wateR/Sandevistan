"""Ownership of a stalled native packet and its prefetched successor."""

import json
import sys
from contextlib import closing
from types import SimpleNamespace

import pytest

from studio import engine, jobs, parallel, streaming
from studio import stream_store as store
from studio.tests.market_fixture import ready_target
from studio.tests.test_streaming import UID, calendar, config, row


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "STATE", tmp_path)


def targets(cfg):
    return [(None, {"config": cfg, "ordinal": 0}),
            ({"name": "test", "auth": "key"}, {"config": cfg, "ordinal": 0, "package": {"ordinal": 0}})]


def send(pipeline, rank, ids):
    for start in range(0, len(ids), 32):
        assert pipeline.begin_batch(rank)
        pipeline.receive(rank, {"batch": [row(i) for i in ids[start:start + 32]]})
    pipeline.flush(rank)


@pytest.mark.parametrize("case", ["prefetch", "single", "reading", "pending", "pausing", "guided",
                                  "exited", "healthy", "slow", "corrupt", "write_error"])
def test_tail_keeps_committed_rows_and_reassigns_only_missing_ids(case, monkeypatch):
    from concurrent.futures import Future

    now = [100.]
    monkeypatch.setattr(streaming, "time", SimpleNamespace(monotonic=lambda: now[0]))
    cfg = config(2048)
    mode = "guided" if case == "guided" else "auto"
    job = {"id": UID, "resuming": False, "state": "running", "scheduling": {"mode": mode},
           "devices": [{"done": 0, "total": 0, "ordinal": 0, "node": node} for node in (None, "test")]}
    path = jobs.run_path(UID).with_suffix(".sqlite")
    with closing(jobs.Scheduler()) as scheduler, closing(streaming.Pipeline(
        path, scheduler, job, targets(cfg), engine.validate(cfg, stream=True).combos,
    )) as queue:
        stops = []
        monkeypatch.setattr(scheduler, "_retire_probe", lambda r: stops.append(r) or case != "exited")
        for rank in (0, 1):
            queue.receive(rank, calendar())
        first = queue.claim(0, 0)
        startup = queue.claim(1, 0)
        queue.package_ready(1)
        now[0] += .0625
        send(queue, 0, first)
        send(queue, 1, startup)
        local = queue.claim(0, 0)
        second = queue.claim(1, 0)
        now[0] += len(second) / 128
        send(queue, 1, second)
        packet = queue.claim(1, 0)
        ahead = [] if case in ("single", "healthy") else queue.prefetch(1, 0)
        assert len(packet) > 32 and (ahead or case in ("single", "healthy"))
        send(queue, 1, packet[:16])
        completed = len(startup) + len(second) + 16
        assert job["devices"][1]["done"] == completed
        while local:
            now[0] += .03
            send(queue, 0, local)
            if not queue.guided.remaining:
                break
            local = queue.claim(0, 0)
        assert not queue.guided.remaining
        now[0] += 45
        if case == "reading":
            assert queue.begin_batch(1)
        elif case == "pending":
            queue.pending[1].append(Future())
        elif case == "pausing":
            job["pausing"] = True
        elif case == "healthy":
            send(queue, 1, packet[16:32])
        elif case == "slow":
            queue.guided.rates[1] = .1
        elif case == "corrupt":
            job["devices"][1]["total"] += 1
            with pytest.raises(ValueError, match="待接手"):
                queue.claim(0, 0)
            assert not stops
            return
        elif case == "write_error":
            failed = Future()
            failed.set_exception(OSError("disk full"))
            queue.pending[1].append(failed)
            with pytest.raises(OSError, match="disk full"):
                queue.claim(0, 0)
            assert not stops
            return
        adopted = []
        while ids := queue.claim(0, 0):
            assert len(ids) <= 32
            adopted.extend(ids)
            send(queue, 0, ids)
        if case not in ("single", "prefetch"):
            assert not adopted and not queue.retired and stops == ([1] if case == "exited" else [])
            return
        assert adopted == packet[16:] + ahead
        assert stops == [1] and not queue.begin_batch(1)
        queue.receive(1, {"batch": [row(i) for i in packet[16:32]]})
        result = {"config": cfg, "completed": 2048 - completed, "device": "GPU", "ordinal": 0,
                  "shard": [0, 2], "seconds": 70., "source": calendar()["source"]}
        summary = queue.verify([result, None])
        retired = summary["devices"][1]
        assert retired["total"] == retired["done"] == completed
        assert retired["reclaimed"] == summary["scheduling"]["reclaimed"] == len(adopted)
        assert summary["scheduling"]["used"] == 2
        assert job["done"] == sum(d["total"] for d in job["devices"]) == 2048
        queue.store.finish(summary, 70., True)
        assert all(store.detail(queue.store.db, 0, i) == row(i) for i in range(2048))


@pytest.mark.parametrize("pause", [False, True])
def test_three_lanes_can_share_or_resume_two_outstanding_native_packets(monkeypatch, tmp_path, pause):
    now = [10.]
    monkeypatch.setattr(streaming, "time", SimpleNamespace(monotonic=lambda: now[0]))
    cfg = config(4096)
    grid = engine.validate(cfg, stream=True).combos
    path = tmp_path / "handoff.sqlite"
    nodes = targets(cfg) + [({"name": "third"}, {"config": cfg, "ordinal": 0, "package": {}})]
    job = {"id": UID, "resuming": False, "state": "running", "scheduling": {"mode": "auto"},
           "devices": [{"done": 0, "total": 0, "ordinal": 0, "node": n} for n in (None, "test", "third")]}
    with closing(jobs.Scheduler()) as scheduler, closing(streaming.Pipeline(
        path, scheduler, job, nodes, grid,
    )) as queue:
        stopped = []
        monkeypatch.setattr(scheduler, "_retire_probe", lambda r: stopped.append(r) or True)
        for rank in range(3):
            queue.receive(rank, calendar())
        probes = [queue.claim(rank, 0) for rank in range(3)]
        for rank in (1, 2):
            queue.package_ready(rank)
        now[0] += .03125
        for rank, ids in enumerate(probes):
            send(queue, rank, ids)
        local, peer, remote = [queue.claim(rank, 0) for rank in range(3)]
        now[0] += len(remote) / 1024
        send(queue, 2, remote)
        packet = queue.claim(2, 0)
        ahead = queue.prefetch(2, 0)
        assert len(packet) == len(ahead) == parallel.REMOTE_CLAIM
        send(queue, 2, packet[:32])
        send(queue, 1, peer)
        while local:
            now[0] += .005
            send(queue, 0, local)
            if not queue.guided.remaining:
                break
            local = queue.claim(0, 0)
        assert not queue.guided.remaining
        now[0] += 40
        missing = packet[32:] + ahead
        a = queue.claim(0, 0)
        b = queue.claim(1, 0)
        assert stopped == [2] and len(a) == 32 and len(b) == parallel.REMOTE_CLAIM
        split = len(a) + len(b)
        assert split < len(missing) and a + b == missing[:split]
        send(queue, 1, b)
        send(queue, 0, a)
        if pause:
            job["pausing"] = True
        else:
            rest = queue.claim(1, 0)
            assert rest == missing[split:]
            send(queue, 1, rest)
        assert not queue.claim(0, 0) and not queue.claim(1, 0)
        results = [{"config": cfg, "completed": job["devices"][rank]["done"], "device": "GPU", "ordinal": 0,
                    "shard": [rank, 3], "seconds": 50., "source": calendar()["source"]} for rank in (0, 1)]
        stats = queue.verify(results + [None])
        assert stats["scheduling"]["reclaimed"] == len(missing)
        queue.store.finish(stats, 50., not pause)
    if pause:
        with closing(store.Store(path, UID, cfg, grid, resume=True)) as writer:
            assert list(writer.missing(0, range(len(grid)))) == sorted(missing[split:])
            writer.register(0, calendar())
            for i in range(split, len(missing), 32):
                writer.append(0, [row(j) for j in missing[i:i + 32]])
            writer.finish({}, 1., True)
    with store.reader(path) as db:
        assert store.summary(db)["done"] == len(grid)
        assert all(store.detail(db, 0, i) == row(i) for i in range(len(grid)))


def test_live_tail_recovery_with_prefetched_work(monkeypatch, tmp_path):
    cfg = config(2048)
    marker = tmp_path / "waiting"
    script = f"""
import json, time
from pathlib import Path
req = json.loads(input())
rows = {list(map(row, range(2048)))!r}
marker = Path({str(marker)!r})
print(json.dumps({calendar()!r}), flush=True)
done = turns = 0
while True:
    print(json.dumps(dict(claim=0)), flush=True)
    ids = json.loads(input())
    if not ids:
        break
    turns += 1
    if "package" in req:
        if turns == 1:
            print(json.dumps(dict(packageReady=True)), flush=True)
        if turns == 3:
            print(json.dumps(dict(prefetch=0)), flush=True)
            ahead = json.loads(input())
            assert ahead and len(ids) > 16
            print(json.dumps(dict(batch=[rows[i] for i in ids[:16]])), flush=True)
            marker.write_text(json.dumps([done + 16, len(ids) - 16 + len(ahead)]))
            time.sleep(60)
            raise AssertionError("stalled process was not retired")
        time.sleep(len(ids) / 160)
    elif not done:
        while not marker.exists():
            time.sleep(.01)
    for j in range(0, len(ids), 32):
        print(json.dumps(dict(batch=[rows[i] for i in ids[j:j+32]])), flush=True)
    done += len(ids)
print(json.dumps(dict(result=dict(config=req['config'], source=dict(id='demo'), completed=done,
                 ordinal=0, shard=req['shard'], device='GPU', seconds=1.))), flush=True)
"""
    path = tmp_path / "tail_worker.py"
    path.write_text(script, encoding="utf-8")
    node, replica = ready_target(monkeypatch, tmp_path)
    lanes = targets(cfg)
    lanes[1][0].update(node)
    lanes[1][1]["package"].update(replica)
    monkeypatch.setattr(jobs, "_targets", lambda *a: lanes)
    monkeypatch.setattr(jobs, "worker_command", lambda *a, **k: [sys.executable, "-u", str(path)])
    with closing(jobs.Scheduler()) as scheduler:
        uid = scheduler.submit({"config": cfg, "stream": True, "scheduling": "auto"})["id"]
        with scheduler._finished:
            assert scheduler._finished.wait_for(lambda: scheduler.active is None, timeout=35)
        status = scheduler.status(uid)
        assert status["state"] == "done", status["message"]
        kept, taken = json.loads(marker.read_text())
        assert status["done"] == 2048 and not scheduler._processes
        assert status["devices"][1]["done"] == kept and status["scheduling"]["reclaimed"] == taken
        with store.reader(jobs.run_path(uid).with_suffix(".sqlite")) as db:
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert all(store.detail(db, 0, i) == row(i) for i in range(2048))


def test_checkpoints_preserve_full_sync_and_reader_visibility(tmp_path):
    cfg = config(128)
    combos = engine.validate(cfg, stream=True).combos
    path = tmp_path / "large.sqlite"
    for resume in (False, True):
        with closing(store.Store(path, UID, cfg, combos, resume=resume)) as writer:
            db = writer.db
            assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
            assert db.execute("PRAGMA synchronous").fetchone() == (2,)
            page = db.execute("PRAGMA page_size").fetchone()[0]
            assert db.execute("PRAGMA wal_autocheckpoint").fetchone()[0] * page == 16 << 20
            writer.register(0, calendar())
            first = 32 if resume else 0
            writer.append(0, [row(i) for i in range(first, first + 32)])
            with store.reader(path) as db:
                assert store.summary(db)["done"] == first + 32
                assert all(store.detail(db, 0, i) == row(i) for i in range(first + 32))
