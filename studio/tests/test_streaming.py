"""Bounded backtest results, durable checkpoints and the duplex scheduler protocol."""

import io
import json
import sqlite3
import struct
import sys
from contextlib import closing
from itertools import islice, pairwise
from threading import Event

import pytest

from studio import curve_replay, engine, jobs, market, market_sync, server, stream_wire
from studio import stream_store as store
from studio.templates import default_config
from studio.tests.market_fixture import ready_target

UID = "4" * 32
CARDS = [{"index": i, "uuid": str(i + 1) * 32, "available": True} for i in range(2)]


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "STATE", tmp_path)
    monkeypatch.setattr(jobs, "local_devices", lambda: {"cards": CARDS})


def config(n=4):
    return default_config("demo") | {
        "end": "2024-01-09", "code": "score = close * weight",
        "axes": [{"name": "weight", "values": list(range(n))}],
    }


def calendar(w=0):
    return {
        "window": w, "source": {"id": "demo", "name": "Demo", "count": 160}, "fingerprint": "a" * 64,
        "baseDate": "2024-01-02", "dates": ["2024-01-03", "2024-01-04"],
        "benchmark": {k: [0, 0.25] for k in ("gain", "draw", "daily")},
    }


def row(i):
    metrics = dict.fromkeys(store.FIELDS, 0.)
    metrics.update(sharpe=(None, 1, 2, 2)[i % 4], total=i - 1., ic_mean=3. - i, annual_vol=4. - i)
    curves = {k: [0.125, i - 1.] for k in store.CURVES}
    curves["ic"][0] = None
    return {"id": i, "params": {"weight": i}, "metrics": metrics, "curves": curves,
            "periods": {"2024": 0., "2024-01": 0.}}


def create(cfg, *, resume=False):
    return store.Store(jobs.run_path(UID).with_suffix(".sqlite"), UID, cfg,
                       engine.validate(cfg, stream=True).combos, resume=resume)


def test_disabled_benchmark_is_optional_in_stream_reports_and_checkpoints():
    cfg = config(2) | {"useBenchmark": False}
    event = calendar() | {"benchmark": None}
    with closing(create(cfg)) as s:
        assert store.report(s.db)["benchmark"] is None
        with pytest.raises(ValueError, match="日期或逐日结果"):
            s.register(0, calendar())
        s.register(0, event)
        s.append(0, [row(0)])
    with closing(create(cfg, resume=True)) as s:
        s.register(0, event)
        s.append(0, [row(1)])
        s.finish({}, 0., True)
        report = store.report(s.db, compact=False)
        assert report["benchmark"] is None
        assert report["rows"] == [row(0), row(1)]


def test_curve_pipe_roundtrips_missing_data_and_preserves_next_message():
    pipe = io.BytesIO()
    batch = [row(0), row(1)]
    batch[0]["curves"]["gain"][0] = None
    batch[0]["curves"]["turnover"][1] = 1.0000000000000002
    stream_wire.write_batch(pipe, batch)
    pipe.write(b'{"claim":0}\n')
    pipe.seek(0)
    header = json.loads(pipe.readline())
    assert header["curveBytes"] == 2 * len(store.CURVES) * 2 * 8
    assert "curves" not in header["batch"][0]
    decoded = stream_wire.read_batch(pipe, header, 2)
    assert json.loads(pipe.readline()) == {"claim": 0}
    with closing(create(config())) as s:
        s.register(0, calendar())
        s.append(0, decoded["batch"])
        assert store.detail(s.db, 0, 0) == batch[0]
        assert store.detail(s.db, 0, 1) == batch[1]
        result = store.page(s.db, {"field": "id", "direction": "ascending"})
        assert result["rows"][0]["preview"] == [None, -1.]
        assert jobs.encode(result)


def test_curve_pipe_rejects_invalid_sizes_versions_truncation_and_infinity():
    pipe = io.BytesIO()
    stream_wire.write_batch(pipe, [row(0)])
    pipe.seek(0)
    header = json.loads(pipe.readline())
    body = pipe.read()
    for bad in ({"curveBytes": True}, {"curveBytes": 1 << 40}, {"curveFormat": "v0"},
                {"batch": []}, {"batch": [row(0)]}, {"batch": [{}] * 33}, {"result": {}}):
        src = io.BytesIO(body)
        with pytest.raises(ValueError):
            stream_wire.read_batch(src, header | bad, 2)
        assert src.tell() == 0
    for size, data in [(3, body), (2, body[:-1]), (2, struct.pack("<d", float("inf")) + body[8:])]:
        with pytest.raises(ValueError):
            stream_wire.read_batch(io.BytesIO(data), header, size)


@pytest.mark.parametrize("key", ["total", "max_drawdown", "rank_ic_mean"])
def test_live_ranking_indexes_preserve_ties_filters_and_upgrade_on_resume(key):
    cfg = config()
    with closing(create(cfg)) as s:
        s.register(0, calendar())
        data = [row(i) for i in range(4)]
        for entry, value in zip(data, [None, 2., 2., -1.]):
            entry["metrics"][key] = value
        s.append(0, data)
        original = store.page(s.db, {"field": key})
        assert [r["id"] for r in original["rows"]] == [1, 2, 3, 0]
        assert [r["id"] for r in store.page(s.db, {
            "field": key, "direction": "ascending", "sharpe": 1.,
        })["rows"]] == [3, 1, 2]
        stmt = f"SELECT i FROM ranking WHERE w=? ORDER BY {store._SORT_COLUMNS[key]} DESC NULLS LAST,i LIMIT 10"
        plan = s.db.execute("EXPLAIN QUERY PLAN " + stmt, (0,)).fetchall()
        assert any("by_" + key in line[3] for line in plan)
        s.db.execute(f"DROP INDEX by_{key}")
        with store.reader(s.path) as db:
            assert store.page(db, {"field": key}) == original
    with closing(create(cfg, resume=True)) as s:
        assert store.page(s.db, {"field": key}) == original
        assert ("by_" + key,) in s.db.execute("SELECT name FROM sqlite_master").fetchall()


def test_large_cartesian_grid_is_lazy_random_access_and_stream_only():
    cfg = default_config("demo")
    cfg["axes"] = [
        {"name": "window", "values": list(range(1, 101))},
        {"name": "period", "values": list(range(1, 101))},
        {"name": "weight", "values": [i / 100 for i in range(10, 91)]},
    ]
    with pytest.raises(ValueError, match="256"):
        engine.validate(cfg)
    formula = engine.validate(cfg, stream=True)
    assert len(formula.combos) == 810_000
    assert formula.combos[809999] == {"window": 100, "period": 100, "weight": 0.9}
    assert formula.combos[8101] == {"window": 2, "period": 1, "weight": 0.11}
    with pytest.raises(IndexError):
        formula.combos[810000]
    assert market.plan_ranges(cfg, formula, market.DEMO_DATES)
    # The worker must produce its first output without consuming the complete assignment.
    source = iter(range(810000))
    batches = engine.batches(formula, source)
    assert next(batches)[1] == list(range(16))
    assert next(batches)[1] == list(range(16, 32))
    assert next(source) == 32
    cfg["axes"][2]["values"] = list(range(101))
    with pytest.raises(ValueError, match="1000000"):
        engine.validate(cfg, stream=True)
    with pytest.raises(ValueError, match="4096"):
        engine.validate(config(4097), stream=True)


def test_batch_transaction_rolls_back_even_after_inserting_ranking():
    with closing(create(config())) as s:
        s.register(0, calendar())
        s.db.execute("CREATE TRIGGER fail BEFORE INSERT ON details WHEN new.i=1 "
                     "BEGIN SELECT RAISE(ABORT,'disk failure'); END")
        with pytest.raises(sqlite3.IntegrityError, match="disk failure"):
            s.append(0, [row(0), row(1)])
        assert s.counts == [0]
        assert store.summary(s.db)["done"] == 0
        assert s.db.execute("SELECT COUNT(*) FROM ranking").fetchone() == (0,)
        assert s.db.execute("SELECT COUNT(*) FROM details").fetchone() == (0,)
        s.db.execute("DROP TRIGGER fail")
        s.append(0, [row(0)])
        with pytest.raises(sqlite3.IntegrityError):
            s.append(0, [row(2), row(0)])
        assert s.counts == [1]
        assert list(s.missing(0, range(4))) == [1, 2, 3]
        with pytest.raises(ValueError, match="部分显卡"):
            s.finish({}, 1., True)


def test_unfinished_results_have_stable_snapshots_and_full_precision():
    with closing(create(config())) as s:
        s.register(0, calendar())
        with pytest.raises(ValueError, match="暂无已保存结果"):
            next(store.export_rows(s.db, 0, "grid", "zh-CN"))
        s.append(0, [row(3)])
        with store.reader(s.path) as db:
            assert store.summary(db)["bestId"] == 3
            s.append(0, [row(2), row(0), row(1)])
            assert store.page(db, {})["count"] == 1
            assert store.detail(db, 0, 3) == row(3)
            with pytest.raises(ValueError, match="尚未完成"):
                store.detail(db, 0, 2)
            rows = list(store.export_rows(db, 0, "grid", "zh-CN"))
            assert rows[0][:3] == ["组合", "param__weight", "total"]
            assert [r[:3] for r in rows[1:]] == [[4, 3, 2.0]]
            with pytest.raises(ValueError, match="完成后"):
                next(store.export_rows(db, 0, "ic", "zh-CN"))
        with store.reader(s.path) as db:
            def ids(**kwargs):
                page = store.page(db, kwargs)
                assert all("curves" not in r and "periods" not in r for r in page["rows"])
                return [r["id"] for r in page["rows"]]

            assert store.report(db, compact=False)["rows"] == []
            assert store.summary(db)["bestId"] == 2
            assert ids() == [2, 3, 1, 0]
            assert ids(direction="ascending") == [1, 2, 3, 0]
            assert ids(limit=2, offset=4) == [1, 0]
            assert ids(profit=True, ic=True, sharpe=2) == [2]
            assert ids(field="p:weight") == [3, 2, 1, 0]
            assert ids(field="annual_vol") == [0, 1, 2, 3]
            for query in ({"field": "sharpe; DELETE FROM ranking"}, {"limit": 65}, {"limit": 0},
                          {"window": True}, {"profit": 1}, {"sharpe": float("inf")}, {"direction": "asc"}):
                with pytest.raises(ValueError):
                    store.page(db, query)
            with pytest.raises(ValueError, match="索引"):
                store.selection(db, {"ids": [3] * 513})
            assert store.selection(db, {"ids": [2]})[0][0]["preview"] == row(2)["curves"]["gain"]
        s.finish({"scheduling": {"mode": "guided"}}, 1., False)
    with closing(create(config(), resume=True)) as s:
        s.register(0, calendar())
        s.finish({}, 0.5, True)
        brief = store.report(s.db)
        assert brief["seconds"] == 1.5 and "scheduling" not in brief
        assert all("curves" not in x for x in brief["rows"])
        assert store.report(s.db, compact=False)["rows"] == [row(i) for i in range(4)]
        csv = list(store.export_rows(s.db, 0, "grid", "en-US"))
        assert csv[0][:3] == ["Set", "param__weight", "total"]
        assert [r[:3] for r in csv[1:]] == [[i + 1, i, i - 1.] for i in range(4)]
    with pytest.raises(ValueError, match="断点"):
        create(config(), resume=True)


def test_missing_ids_stream_across_pages_and_skipped_blocks():
    cfg = config(2100)
    with closing(create(cfg)) as s:
        s.register(0, calendar())
        missing = {1, 2, 1024, 1500, 2099}
        saved = iter(i for i in range(2100) if i not in missing)
        while batch := list(islice(saved, 32)):
            s.append(0, [row(i) for i in batch])
    with closing(create(cfg, resume=True)) as s:
        assert list(s.missing(0, range(500, 1800))) == [1024, 1500]
        s.register(0, calendar())
        for i in s.missing(0, range(2100)):
            missing.remove(i)
            s.append(0, [row(i)])
        assert not missing and s.counts == [2100]
        s.finish({}, 1., True)
        assert store.report(s.db, compact=False)["rows"] == []


def test_invalid_market_or_incomplete_results_cannot_replace_a_checkpoint():
    with closing(create(config())) as s:
        s.register(0, calendar())
        s.append(0, [row(2)])
        for change in ({"fingerprint": "c" * 64}, {"dates": ["2024-01-04", "2024-01-05"]},
                       {"source": {"id": "demo", "count": 10}},
                       {"benchmark": calendar()["benchmark"] | {"draw": [0.2, 0.5]}}):
            with pytest.raises(ValueError, match="行情"):
                s.register(0, calendar() | change)
        for change in ({"metrics": {"sharpe": 3}}, {"params": {}}, {"periods": {}},
                       {"metrics": row(1)["metrics"] | {"total": float("nan")}},
                       {"curves": row(1)["curves"] | {"rankIc": []}}):
            with pytest.raises(ValueError):
                s.append(0, [row(1) | change])
        assert s.counts == [1]
    with pytest.raises(ValueError, match="策略"):
        create(config() | {"lag": 0}, resume=True)
    with closing(create(config(), resume=True)) as s, s.db:
        s.db.execute("DELETE FROM details")
    with pytest.raises(ValueError, match="断点记录"):
        create(config(), resume=True)


def test_mixed_history_and_post_routes_are_bounded():
    with closing(create(config())) as s:
        s.register(0, calendar())
        s.append(0, [row(1)])
    old = "2" * 32
    jobs.run_path(old).with_suffix(".json").write_bytes(jobs.encode({"id": old, "time": "2020"}))
    jobs.run_path(old).with_suffix(".gz").write_bytes(b"old payload")
    assert [r["id"] for r in jobs.history()] == [UID, old]
    assert server.post("/api/runs/row", {"id": UID, "index": 1, "window": 0}) == row(1)
    assert server.post("/api/runs/page", {"id": UID})["count"] == 1
    assert server.post("/api/runs/selection", {"id": UID, "ids": [0, 1]})[0][0]["id"] == 1
    with pytest.raises(FileNotFoundError):
        jobs.remove_runs([old, UID, "a" * 32])
    assert len(jobs.history()) == 2
    jobs.remove_runs([old, UID])
    assert jobs.history() == []
    assert not list(jobs.run_path(UID).parent.iterdir())


def wait_idle(scheduler):
    with scheduler._finished:
        assert scheduler._finished.wait_for(lambda: scheduler.active is None, timeout=10)


def worker(job, rank, node, request, queue):
    count = 0
    for w in range(queue.periods):
        queue.receive(rank, calendar(w))
        while ids := queue.claim(rank, w):
            queue.receive(rank, {"batch": [row(i) for i in ids]})
            count += len(ids)
        if ids is None:
            break
    queue.flush(rank)
    return {
        "config": request["config"], "completed": count, "device": f"mock CUDA {rank}",
        "ordinal": request["ordinal"], "shard": request["shard"], "seconds": 0.1,
        "source": calendar()["source"],
    }, None


@pytest.mark.parametrize("policy", ["manual", "guided", "auto"])
def test_resume_in_a_new_scheduler_does_not_recompute_any_saved_id(policy, monkeypatch):
    cfg = config(321) | {"extraRanges": [{"start": "2024-01-02", "end": "2024-01-10"}]}
    saved = [(0, 1), (0, 2), (0, 7), (1, 12), (1, 99), (1, 320)]
    with closing(create(cfg)) as s:
        for w, i in saved:
            s.register(w, calendar(w))
            s.append(w, [row(i)])
    with closing(jobs.Scheduler()) as scheduler:
        monkeypatch.setattr(scheduler, "_worker", worker)
        job = scheduler.submit({"config": cfg, "stream": True, "resume": UID,
                                "devices": [{"ordinal": 0}, {"ordinal": 1}], "scheduling": policy})
        assert job["restored"] == len(saved)
        wait_idle(scheduler)
        status = scheduler.status(UID)
        assert status["state"] == "done", status["message"]
        assert sum(d["done"] for d in status["devices"]) == status["total"] - len(saved)
        assert status["counts"] == [321, 321]
        with store.reader(jobs.run_path(UID).with_suffix(".sqlite")) as db:
            assert len(list(store.export_rows(db, 0, "ranges", "zh-CN"))) == 643
            for w in range(2):
                assert all(store.detail(db, w, i) == row(i) for i in range(321))


def test_pause_waits_for_outstanding_write_before_releasing_checkpoint(monkeypatch):
    gate, started = Event(), Event()
    commit = store.Store.commit

    def slow(self, batches):
        started.set()
        assert gate.wait(6)
        commit(self, batches)

    monkeypatch.setattr(store.Store, "commit", slow)
    payload = {"config": config(200), "stream": True, "ordinal": 0}
    with closing(jobs.Scheduler()) as scheduler:
        monkeypatch.setattr(scheduler, "_worker", worker)
        monkeypatch.setattr(server, "SCHEDULER", scheduler)
        uid = scheduler.submit(payload)["id"]
        try:
            assert started.wait(5)
            assert scheduler.status(uid)["done"] == 0
            assert server.post("/api/jobs/pause", {"id": uid})["pausing"]
            assert server.catalog()[0]["state"] == "running"
            with pytest.raises(ValueError, match="进行中"):
                server.post("/api/runs/remove", {"id": uid})
        finally:
            gate.set()
        wait_idle(scheduler)
        paused = scheduler.status(uid)
        assert paused["state"] == "paused"
        assert 0 < paused["done"] <= 64
        assert server.catalog()[0]["done"] == paused["done"]
    with closing(jobs.Scheduler()) as scheduler:
        monkeypatch.setattr(scheduler, "_worker", worker)
        with pytest.raises(ValueError, match="策略"):
            scheduler.submit(payload | {"resume": uid, "config": config(199)})
        scheduler.submit(payload | {"resume": uid})
        wait_idle(scheduler)
        assert scheduler.status(uid)["restored"] == paused["done"]
        assert scheduler.status(uid)["state"] == "done"


def test_group_commit_rolls_back_curves_rankings_and_all_window_counts():
    cfg = config() | {"extraRanges": [{"start": "2024-01-02", "end": "2024-01-10"}]}
    with closing(create(cfg)) as s:
        s.register(0, calendar())
        s.register(1, calendar(1))
        s.append(0, [row(0)])
        first = s.prepare(0, [row(1)])
        second = s.prepare(1, [row(2)])
        assert s.counts == [1, 0]
        s.db.executescript(
            "CREATE TEMP TRIGGER fail_details BEFORE INSERT ON details WHEN NEW.w=1 "
            "BEGIN SELECT RAISE(ABORT, 'write failed'); END;"
        )
        with pytest.raises(sqlite3.IntegrityError, match="write failed"):
            s.commit([first, second])
        for table in ("ranking", "details"):
            assert s.db.execute(f"SELECT w,i FROM {table}").fetchall() == [(0, 0)]
        assert s.db.execute("SELECT done FROM windows ORDER BY w").fetchall() == [(1,), (0,)]
        assert s.counts == [1, 0]
        s.db.execute("DROP TRIGGER fail_details")
        s.commit([first, second])
        assert s.counts == [2, 1]
    with closing(create(cfg, resume=True)) as s:
        assert s.counts == [2, 1]
        assert store.detail(s.db, 0, 1) == row(1)
        assert store.detail(s.db, 1, 2) == row(2)


@pytest.mark.parametrize("mode", ["pause", "cancel", "bad_id", "duplicate", "incomplete", "crash"])
def test_interruptions_preserve_only_valid_checkpoints(mode, monkeypatch):
    ready, release = Event(), Event()

    def interrupted(job, rank, node, request, queue):
        ready.set()
        assert release.wait(5)
        if mode in ("pause", "cancel"):
            return worker(job, rank, node, request, queue)
        queue.receive(rank, calendar())
        ids = queue.claim(rank, 0)
        if mode == "incomplete":
            queue.receive(rank, {"batch": [row(ids[0])]})
            queue.claim(rank, 0)
        if mode == "crash":
            queue.receive(rank, {"batch": [row(i) for i in ids]})
            raise ValueError("worker interrupted")
        queue.receive(rank, {"batch": [row(0), row(0 if mode == "duplicate" else 90)]})
        pytest.fail("bad assignment accepted")

    payload = {"config": config(100), "stream": True, "ordinal": 0}
    with closing(jobs.Scheduler()) as scheduler:
        monkeypatch.setattr(scheduler, "_worker", interrupted)
        uid = scheduler.submit(payload)["id"]
        try:
            assert ready.wait(5)
            if mode == "pause":
                scheduler.pause(uid)
            elif mode == "cancel":
                scheduler.cancel(uid)
        finally:
            release.set()
        wait_idle(scheduler)
        status = scheduler.status(uid)
        assert status["state"] == {"pause": "paused", "cancel": "cancelled"}.get(mode, "error")
        if mode in ("bad_id", "duplicate", "cancel"):
            assert not jobs.history()
            return
        count = {"pause": 0, "incomplete": 1, "crash": 32}[mode]
        assert status["done"] == jobs.history()[0]["done"] == count
        monkeypatch.setattr(scheduler, "_worker", worker)
        scheduler.submit(payload | {"resume": uid})
        wait_idle(scheduler)
        assert scheduler.status(uid)["state"] == "done"
        assert scheduler.status(uid)["devices"][0]["done"] == 100 - count


def test_ungraceful_process_exit_recovers_the_committed_wal(tmp_path):
    import subprocess

    script = """
import os, sys
from pathlib import Path
from studio import jobs
from studio.tests.test_streaming import config, create, calendar, row
jobs.STATE = Path(sys.argv[1])
s = create(config())
s.register(0, calendar())
s.append(0, [row(0)])
s.db.execute("BEGIN")
s.db.execute("DELETE FROM ranking")
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, cwd=jobs.ROOT, timeout=15)
    recovered = server.job_status(UID, wait=True)
    assert recovered["stream"] and recovered["state"] == "paused"
    assert recovered["counts"] == [1] and recovered["total"] == 4
    with closing(create(config(), resume=True)) as s:
        assert s.counts == [1]
        assert store.detail(s.db, 0, 0) == row(0)
        assert s.db.execute("PRAGMA integrity_check").fetchone() == ("ok",)


@pytest.mark.parametrize("weights", [1, 2, 3, 32, 33])
def test_tiled_grid_preserves_ids_and_last_partial_block(weights):
    cfg = default_config("demo")
    cfg["axes"] = [dict(a, values=list(range(1, n + 1)))
                   for a, n in zip(cfg["axes"], (3, 37, weights), strict=True)]
    f = engine.validate(cfg, stream=True)
    order = list(f.combos.blocks())
    assert sorted(order) == list(range(3 * 37 * weights))
    assert order[16 * weights] == (37 if weights <= 32 else 16) * weights
    for fixed, ids, vectors in engine.batches(f, order):
        for j, i in enumerate(ids):
            assert (fixed | {k: v[j] for k, v in vectors.items()}) == f.combos[i]


@pytest.mark.parametrize("a,b", [(0, 0), (10, 14), (24, 36), (None, 19), (20, None), (None, None)])
def test_native_order_clusters_special_periods_without_changing_ids(a, b):
    cfg = default_config("demo")
    axes = [list(range(2, 27)), list(range(2, 39)), [0.2, 0.4]]
    for axis, pos in zip(axes, (a, b)):
        if pos is not None:
            axis[pos] = 1
    cfg["axes"] = [dict(axis, values=v) for axis, v in zip(cfg["axes"], axes, strict=True)]
    grid = engine.validate(cfg, stream=True).combos
    ids = list(grid.blocks(separate_layouts=True))
    assert sorted(ids) == list(range(len(grid)))
    assert all(i % 2 == 0 and i + 1 == j for i, j in zip(ids[::2], ids[1::2], strict=True))
    layouts = [tuple(grid[i][name] == 1 for name in grid.static) for i in ids]
    assert sum(x != y for x, y in pairwise(layouts)) == len(set(layouts)) - 1


@pytest.mark.parametrize("mode", ["auto", "guided"])
def test_live_routing_persists_real_probes_and_excludes_package_startup(mode, monkeypatch):
    from studio import streaming

    now = [1000.]
    clock = type("Clock", (), {"monotonic": lambda: now[0]})
    monkeypatch.setattr(streaming, "time", clock)
    cfg = config(160)
    job = {"id": UID, "resuming": False, "state": "running", "scheduling": {"mode": mode},
               "devices": [{"done": 0, "total": 0, "ordinal": i, "node": None} for i in range(2)]}
    targets = [(None, {"config": cfg, "ordinal": i, "shard": [i, 2]}) for i in range(2)]
    targets[1][1]["package"] = {"ordinal": 1}
    with closing(jobs.Scheduler()) as scheduler, closing(streaming.Pipeline(
        jobs.run_path(UID).with_suffix(".sqlite"), scheduler, job, targets, engine.validate(cfg, stream=True).combos,
    )) as queue:
        chunks = []
        for rank in range(2):
            queue.receive(rank, calendar())
            chunks.append(queue.claim(rank, 0))
        assert all(len(chunk) == 8 for chunk in chunks)
        assert [lane["phase"] for lane in job["devices"]] == ["probe", "starting"]
        now[0] += 10
        queue.package_ready(1)
        assert job["devices"][1]["phase"] == "probe"
        with pytest.raises(ValueError, match="进度"):
            queue.package_ready(1)
        now[0] += .5
        while any(chunks):
            for rank, chunk in enumerate(chunks):
                if chunk:
                    queue.receive(rank, {"batch": [row(i) for i in chunk]})
                    chunks[rank] = queue.claim(rank, 0)
            now[0] += .5
        for rank in range(2):
            queue.flush(rank)
        info = queue.verify([
            {"config": cfg, "completed": lane["done"], "device": "test", "ordinal": i, "shard": [i, 2],
                 "seconds": 14., "source": calendar()["source"]} for i, lane in enumerate(job["devices"])
        ])
        assert info["scheduling"]["measured"] == info["scheduling"]["used"] == 2
        assert sum(l["done"] for l in info["devices"]) == 160
        assert info["devices"][1]["readySeconds"] == 10
        assert info["devices"][1]["probeSeconds"] == .5
        assert all(l["probeCount"] == 8 and l["rate"] > 0 for l in info["devices"])


@pytest.mark.parametrize("mode, replica, remote_size", [("auto", False, 2), ("guided", False, 8), ("auto", True, 8)])
def test_large_panel_probe_reserves_only_one_remote_fixed_group(mode, replica, remote_size):
    from studio.streaming import Pipeline

    cfg = default_config("demo") | {
        "start": "2024-01-02", "end": "2025-12-31",
        "axes": [{"name": "window", "values": list(range(1, 9))},
                 {"name": "period", "values": list(range(1, 9))},
                 {"name": "weight", "values": [.2, .4]}],
    }
    f = engine.validate(cfg, stream=True)
    job = {"id": UID, "resuming": False, "state": "running", "scheduling": {"mode": mode},
           "devices": [{"done": 0, "total": 0} for _ in range(2)]}
    targets = [(None, {"config": cfg}), ({"name": "remote"}, {"config": cfg, "package": {}})]
    if replica:
        targets[1][1]["package"]["marketVersion"] = "a" * 64
    dates = [str(d) for d in market.DEMO_DATES if "2024-01-02" < str(d) < "2025-12-30"]
    assert len(dates) > 400
    event = calendar()
    event["dates"] = dates
    event["source"]["count"] = 5718
    event["benchmark"] = dict.fromkeys(event["benchmark"], [0.] * len(dates))
    with closing(jobs.Scheduler()) as scheduler, closing(Pipeline(
        jobs.run_path(UID).with_suffix(".sqlite"), scheduler, job, targets, f.combos,
    )) as queue:
        queue.receive(0, event)
        assert len(queue.claim(0, 0)) == 8
        assert queue.guided.reserved == remote_size
        queue.receive(1, event)
        assert len(queue.claim(1, 0)) == remote_size
        assert queue.guided.reserved == 0


def test_one_remaining_id_is_reported_as_one_active_card(monkeypatch):
    cfg = config(5)
    with closing(create(cfg)) as s:
        s.register(0, calendar())
        s.append(0, [row(i) for i in range(4)])
    with closing(jobs.Scheduler()) as scheduler:
        monkeypatch.setattr(scheduler, "_worker", worker)
        scheduler.submit({"config": cfg, "stream": True, "resume": UID,
                          "devices": [{"ordinal": 0}, {"ordinal": 1}], "scheduling": "auto"})
        wait_idle(scheduler)
        assert scheduler.status(UID)["state"] == "done"
        with store.reader(jobs.run_path(UID).with_suffix(".sqlite")) as db:
            stats = store.summary(db)
        active, = [d for d in stats["devices"] if d["done"]]
        assert stats["scheduling"]["selected"] == 2
        assert stats["scheduling"]["used"] == stats["scheduling"]["measured"] == 1
        assert stats["device"] == active["device"] and stats["ordinal"] == active["ordinal"]


@pytest.mark.parametrize("case", ["silent", "partial", "guided", "starting", "exited", "pausing"])
def test_auto_transfers_only_a_whole_stalled_package_probe(case, monkeypatch):
    from studio import streaming

    now = [100.]
    monkeypatch.setattr(streaming, "time", type("Clock", (), {"monotonic": lambda: now[0]}))
    cfg = config(96)
    job = {"id": UID, "resuming": False, "state": "running",
           "scheduling": {"mode": "guided" if case == "guided" else "auto"},
           "devices": [{"done": 0, "total": 0, "ordinal": i, "node": None} for i in range(2)]}
    targets = [(None, {"config": cfg}), ({"name": "worker"}, {"config": cfg, "package": {}})]
    with closing(jobs.Scheduler()) as scheduler, closing(streaming.Pipeline(
        jobs.run_path(UID).with_suffix(".sqlite"), scheduler, job, targets, engine.validate(cfg, stream=True).combos,
    )) as queue:
        stops = []
        monkeypatch.setattr(scheduler, "_retire_probe", lambda r: stops.append(r) or case != "exited")
        for rank in (0, 1):
            queue.receive(rank, calendar())
        ids = queue.claim(0, 0)
        probe = queue.claim(1, 0)
        if case != "starting":
            queue.package_ready(1)
        if case == "partial":
            queue.receive(1, {"batch": [row(probe[0])]})
        while ids:
            now[0] += 2
            queue.receive(0, {"batch": [row(i) for i in ids]})
            if not queue.guided.remaining and case == "pausing":
                job["pausing"] = True
            ids = queue.claim(0, 0)
            if ids == probe:
                assert case == "silent"
                assert not queue.begin_batch(1)
                queue.receive(1, {"batch": [row(i) for i in probe]})
        assert stops == ([1] if case in ("silent", "exited") else [])
        if case != "silent":
            assert not queue.retired and job["devices"][1]["total"] == len(probe)
            return
        assert queue.retired == {1}
        result = {"config": cfg, "completed": 96, "device": "GPU", "ordinal": 0, "shard": [0, 2],
                  "seconds": 15., "source": calendar()["source"]}
        info = queue.verify([result, None])
        assert info["scheduling"]["reclaimed"] == len(probe)
        assert info["scheduling"]["used"] == 1 and info["devices"][1]["done"] == 0
        assert job["done"] == 96 == sum(d["total"] for d in job["devices"])
        assert all(store.detail(queue.store.db, 0, i) == row(i) for i in range(96))


def test_stalled_package_process_is_stopped_and_checkpoint_is_complete(monkeypatch, tmp_path):
    cfg = config(80)
    node, package = ready_target(monkeypatch, tmp_path)
    targets = [(None, {"config": cfg, "ordinal": 0}),
               (node, {"config": cfg, "ordinal": 0, "package": package | {"ordinal": 1}})]
    marker = tmp_path / "ready"
    script = f"""
import json, time
from pathlib import Path
req = json.loads(input())
rows = {list(map(row, range(80)))!r}
marker = Path({str(marker)!r})
print(json.dumps({calendar()!r}), flush=True)
done = 0
while True:
    print(json.dumps(dict(claim=0)), flush=True)
    ids = json.loads(input())
    if not ids:
        break
    if "package" in req:
        print(json.dumps(dict(packageReady=True)), flush=True)
        marker.touch()
        time.sleep(20)
    elif not done:
        while not marker.exists():
            time.sleep(.01)
        time.sleep(.05)
    print(json.dumps(dict(batch=[rows[i] for i in ids])), flush=True)
    done += len(ids)
print(json.dumps(dict(result=dict(config=req['config'], source=dict(id='demo'), completed=done,
                 ordinal=0, shard=req['shard'], seconds=3., device='CUDA'))), flush=True)
"""
    path = tmp_path / "worker.py"
    path.write_text(script, encoding="utf-8")
    monkeypatch.setattr(jobs, "_targets", lambda *a: targets)
    monkeypatch.setattr(jobs, "worker_command", lambda *a, **k: [sys.executable, "-u", str(path)])
    with closing(jobs.Scheduler()) as scheduler:
        uid = scheduler.submit({"config": cfg, "stream": True, "scheduling": "auto"})["id"]
        wait_idle(scheduler)
        status = scheduler.status(uid)
        assert status["state"] == "done", status["message"]
        assert not scheduler._processes and status["scheduling"]["reclaimed"] == 8
        with store.reader(jobs.run_path(uid).with_suffix(".sqlite")) as db:
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert store.summary(db)["devices"][1]["reclaimed"] == 8
            assert all(store.detail(db, 0, i) == row(i) for i in range(80))


def test_compact_native_rows_keep_ranking_and_resume_without_eager_curves():
    cfg = config(300)
    full = row(0)
    brief = {k: full[k] for k in ("id", "params", "metrics")} | {"preview": store._preview(full)}
    with closing(create(cfg)) as s:
        s.register(0, calendar())
        with pytest.raises(ValueError, match="日期或逐日结果"):
            s.append(0, [brief])
        s.commit([s.prepare(0, [brief], allow_summary=True)])
        with pytest.raises(store.DeferredCurve):
            store.detail(s.db, 0, 0)
        assert store.page(s.db, {})["rows"] == [brief]
        assert list(store.export_rows(s.db, 0, "grid", "en-US"))[1][0] == 1
    with closing(create(cfg, resume=True)) as s:
        assert s.counts == [1]
        assert list(s.missing(0, range(3))) == [1, 2]


def test_market_snapshot_does_not_invalidate_verified_replica(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "STATE", tmp_path)
    dataset = "csv-" + "1" * 20
    base = market.csv_path(dataset)
    base.parent.mkdir()
    path = tmp_path / "test.sqlite"
    for ext in (".npz", ".json", ".bars"):
        base.with_suffix(ext).write_bytes(ext.encode())
    stamp = market_sync._stamp(dataset)
    assert curve_replay.retain_market(path, dataset, resume=False)
    assert market_sync._stamp(dataset) == stamp
    assert curve_replay.retain_market(path, dataset, resume=True)
    market.remove_dataset(dataset)
    for ext in (".npz", ".json", ".bars"):
        assert path.with_suffix(".source" + ext).read_bytes() == ext.encode()
