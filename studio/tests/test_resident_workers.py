"""Persistent multi-device launcher protocol, using isolated CPU stand-ins."""

import json
import sys
from contextlib import closing, contextmanager, nullcontext
from types import SimpleNamespace

import pytest

from studio import devices, jobs, market_check, market_sync, remote_package, server
from studio.resident import Session
from studio.tests.market_fixture import ready_target, replica
from studio.tests.test_reusable_worker import wait
from studio.tests.test_streaming import calendar, config, row, wait_idle


@pytest.fixture
def group(tmp_path, monkeypatch):
    controller = tmp_path / "fake_worker.py"
    marker = tmp_path / "disconnected"
    running = tmp_path / "running"
    controller.write_text(f"""
import json, os, sys, time
from pathlib import Path
marker, running = Path({str(marker)!r}), Path({str(running)!r})
rows = {list(map(row, range(96)))!r}
def send(**data):
    print(json.dumps(data, separators=(',', ':')), flush=True)
for line in sys.stdin:
    req = json.loads(line)
    if not req:
        send(alive=not marker.exists())
        continue
    cfg = req["config"]
    if cfg["name"] == "fail":
        send(error="failed")
        break
    if cfg["name"] == "slow":
        running.touch()
        time.sleep(50)
    done = 0
    send(**{calendar()!r})
    while True:
        send(claim=0)
        ids = json.loads(input())
        if not ids:
            break
        if "package" in req and not done:
            send(packageReady=True)
        for i in range(0, len(ids), 32):
            send(batch=[rows[j] for j in ids[i:i+32]])
        done += len(ids)
    send(result=dict(config=cfg, source=dict(id="demo"), device=str(os.getpid()),
                     ordinal=0, seconds=.1, completed=done, shard=req["shard"]))
    if "--persistent" not in sys.argv:
        break
""", encoding="utf-8")
    auth = []
    node = {"name": "test", "id": "fake", "auth": "password", "port": 22, "host": "fake.invalid"}
    monkeypatch.setattr(devices, "STATE", tmp_path)
    devices._write_profiles([node])
    _, snapshot = ready_target(monkeypatch, tmp_path, node["id"])
    package = {"node": node, "ordinal": 0, "uuid": "remote", **snapshot}

    def targets(payload, cfg, *args):
        base = {"ordinal": 0, "uuid": "local", "config": cfg}
        return [(None, base.copy()), (node, base | {"package": package.copy()})]

    def options(n):
        if n:
            auth.append(n["id"])
        return nullcontext({})

    monkeypatch.setattr(jobs, "_targets", targets)
    monkeypatch.setattr(jobs, "STATE", tmp_path)
    monkeypatch.setattr(jobs, "worker_command", lambda *a, **k: [sys.executable, "-u", str(controller)])
    monkeypatch.setattr(jobs, "ssh_options", options)
    monkeypatch.delenv("SDV_STUDIO_REUSE_WORKER", raising=False)
    with closing(jobs.Scheduler()) as s:
        def submit(name="run", state="done"):
            ident = s.submit({"config": config(96) | {"name": name}, "stream": True})["id"]
            if name == "slow":
                wait(running.is_file)
                return ident
            wait_idle(s)
            status = s.status(ident)
            assert status["state"] == state, status
            if state == "done":
                assert status["done"] == 96 and min(lane["done"] for lane in status["devices"]) > 0
                with jobs.stream_store.reader(jobs.run_path(ident).with_suffix(".sqlite")) as db:
                    assert all(jobs.stream_store.detail(db, 0, i) == row(i) for i in range(96))
            return s._idle and s._idle[1]
        yield SimpleNamespace(s=s, submit=submit, auth=auth, package=package, marker=marker)


def test_reuse_reconnect_and_change_identity(group, tmp_path):
    a, b = group.submit()
    assert group.submit("repeat") == (a, b)
    assert group.auth == ["fake"]
    group.marker.touch()
    c, d = group.submit("stale")
    assert c is a and b.poll() is not None and d is not b
    assert group.auth == ["fake", "fake"]
    group.marker.unlink()
    updated, _ = replica(group.package["node"], tmp_path, source=b"updated snapshot")
    assert updated["marketVersion"] != group.package["marketVersion"]
    group.package.update(updated)
    other = group.submit("version")
    assert all(p.poll() is not None for p in (c, d))
    group.package["cache"] = True
    last = group.submit("permission")
    assert all(p.poll() is not None for p in other)
    group.s.close()
    assert all(p.poll() is not None for p in last)


@pytest.mark.parametrize("scenario", ["death", "error", "cancel", "expire", "invalidate", "disabled"])
def test_whole_group_is_retired(group, monkeypatch, scenario):
    s = group.s
    if scenario == "expire":
        monkeypatch.setattr(jobs, "_WORKER_IDLE_SECONDS", .3)
    if scenario == "disabled":
        monkeypatch.setenv("SDV_STUDIO_REUSE_WORKER", "0")
        assert not group.submit()
        return
    pool = group.submit()
    if scenario == "death":
        pool[1].kill()
        pool[1].wait(timeout=3)
        assert not set(pool) & set(group.submit())
    elif scenario == "error":
        assert not group.submit("fail", state="error")
    elif scenario == "cancel":
        ident = group.submit("slow")
        s.cancel(ident)
        wait_idle(s)
        assert s.status(ident)["state"] == "cancelled" and s._idle is None
    elif scenario == "invalidate":
        monkeypatch.setattr(server, "SCHEDULER", s)
        monkeypatch.setattr(server.MARKET_TASKS, "start", lambda _: None)
        server.post("/api/market-sync", {})
        assert s._idle is None
    wait(lambda: all(p.poll() is not None for p in pool))


def test_warm_worker_cannot_bypass_a_missing_sync_receipt(group, tmp_path, monkeypatch):
    workers = group.submit()
    _, block = replica(group.package["node"], tmp_path)
    block.unlink()
    # An explicit full check still detects an out-of-band deletion.
    targets = [(None, {}), (group.package["node"], {"package": group.package})]
    with pytest.raises(market_check.MarketNotReady) as failure:
        market_check.require_ready("demo", targets)
    assert failure.value.issues == {"fake": "sync"}
    # Even a warm pool must reject a removed receipt without an SSH scan.
    market_sync._path(group.package["marketSlot"]).unlink()
    monkeypatch.setattr(market_check, "_read", lambda *args: pytest.fail("unexpected SSH scan"))
    previous = set(group.s.jobs)
    with pytest.raises(market_check.MarketNotReady) as failure:
        group.submit("missing")
    assert failure.value.issues == {"fake": "sync"}
    assert set(group.s.jobs) == previous and group.s.active is None
    assert all(p.poll() is None for p in workers)


def test_legacy_and_unconfirmed_targets_cannot_park():
    node = {"id": "a", "name": "b"}
    req = {"config": config(), "ordinal": 0, "uuid": "c"}
    assert jobs._resident_key([(node, req)], True) is None
    assert jobs._resident_key([(node, req | {"package": {"cache": True}})], True) is None
    assert jobs._resident_key([(node, req | {"package": {"marketVersion": "v"}})], False) is None
    assert jobs._resident_key([(None, req), (None, req | {"uuid": "b"})], False) is None


def test_ssh_errors_are_redacted_before_leaving_request(monkeypatch):
    from sandevistan import _remote_cuda

    @contextmanager
    def fake(*args, **kwargs):
        yield SimpleNamespace(device_uuid=lambda: "id", sm=80)

    monkeypatch.setattr(_remote_cuda, "connect", fake)
    monkeypatch.setattr(remote_package.devices, "check_profile", lambda node: node)
    package = {"node": {"host": "worker.invalid", "port": 22, "root": ""}, "ordinal": 0, "uuid": "id"}
    with Session() as session, pytest.raises(ValueError, match="远端运行包") as failure:
        session.enter_context(remote_package.session(package))
        with session.request():
            raise RuntimeError("private SSH diagnostic")
    assert "private" not in str(failure.value)


def test_lookup_never_decrypts_other_profiles_or_caches_password(monkeypatch):
    rows = [{"id": str(i), "auth": "password"} for i in range(4)]
    calls = []
    monkeypatch.setattr(devices, "_read_profiles", lambda: rows)
    monkeypatch.setattr(devices, "_password", lambda node: calls.append(node["id"]) or b"sample")
    assert devices.profile("1")["hasPassword"] and calls == ["1"]
    assert devices.profile("2", connected=True) == rows[2] and calls == ["1"]
    with pytest.raises(ValueError, match="未找到"):
        devices.profile("not-saved", connected=True)
    assert "sample" not in json.dumps(rows)


def test_hit_latency_is_not_stored_as_cold_throughput(tmp_path):
    from studio import routing

    target = (None, {"ordinal": 0, "uuid": "local"})
    result = {"config": config(), "workCells": 1200000, "workSeconds": .1}
    routing.observe(tmp_path, [target], result)
    path = tmp_path / routing._HISTORY
    old = path.read_bytes()
    routing.observe(tmp_path, [target], result | {"workSeconds": .0001, "reuse": {"workerReused": True}})
    assert path.read_bytes() == old


@pytest.mark.parametrize("late", [False, True])
def test_cache_hints_preserve_ownership_and_never_repeat_rows(tmp_path, late):
    from studio import engine, streaming
    from studio.tests.test_streaming import UID
    from studio.tests.test_tail_recovery import send, targets

    cfg = config(500)
    job = {
        "id": UID, "resuming": False, "state": "running", "scheduling": {"mode": "auto"},
        "devices": [{"done": 0, "total": 0, "ordinal": 0, "node": node} for node in (None, "test")],
    }
    with closing(jobs.Scheduler()) as scheduler, closing(streaming.Pipeline(
        tmp_path / "db", scheduler, job, targets(cfg), engine.validate(cfg, stream=True).combos,
    )) as queue:
        seen = set()
        queue.receive(0, calendar() if late else calendar() | {"cached": list(range(1, 500, 2))})
        first = queue.claim(0, 0)
        if not late:
            assert first == list(range(1, 65, 2))
        seen.update(first)
        send(queue, 0, first)
        queue.receive(1, calendar() | {"cached": list(range(0, 500, 2))})
        active = {0, 1}
        while active:
            for rank in [1, 0]:
                if rank not in active:
                    continue
                ids = queue.claim(rank, 0)
                if not ids:
                    active.remove(rank)
                    continue
                assert ids == sorted(set(ids)) and seen.isdisjoint(ids)
                seen.update(ids)
                send(queue, rank, ids)
        assert seen == set(range(500)) and job["done"] == 500
        assert queue.store.db.execute("pragma integrity_check").fetchone() == ("ok",)
