"""Local scheduling protocol, including failure and idle cleanup without CUDA."""

import gc
import gzip
import json
import sys
import time
import weakref
from threading import Event, Thread
from urllib.request import Request, urlopen

import pytest

from studio import gpu_history, jobs, server, worker
from studio.formula import Formula
from studio.templates import default_config

SCRIPT = """
import json, os, sys, time
for line in sys.stdin.buffer:
    request = json.loads(line)
    cfg = request['config']
    print(json.dumps(dict(done=0, total=1, message='ready')), flush=True)
    if cfg['name']=='slow':
        time.sleep(60)
    if cfg['name']=='error':
        print(json.dumps(dict(error='failed')), flush=True)
        break
    row = dict(id=0, params={}, metrics=dict(sharpe=1))
    result = dict(config=cfg, rows=[row], seconds=0.1, device=str(os.getpid()), source={})
    if cfg['name']=='partial':
        result['rows'] = []
    print(json.dumps(dict(result=result), ensure_ascii=False, separators=(',', ':')), flush=True)
"""


@pytest.fixture
def local(monkeypatch, tmp_path):
    card = {"available": True, "index": 0, "uuid": "a"}
    monkeypatch.setattr(jobs, "STATE", tmp_path)
    monkeypatch.setattr(jobs, "local_devices", lambda: {"cards": [card]})
    monkeypatch.setattr(jobs, "worker_command", lambda _: [sys.executable, "-c", SCRIPT])
    monkeypatch.delenv("SDV_STUDIO_REUSE_WORKER", raising=False)
    scheduler = jobs.Scheduler()
    try:
        yield scheduler, card
    finally:
        scheduler.close()
        wait(lambda: scheduler.active is None)


def wait(predicate):
    deadline = time.monotonic() + 10
    while not predicate():
        assert time.monotonic() < deadline, "worker timeout"
        time.sleep(0.01)


def submit(scheduler, name):
    config = default_config("demo") | {"name": name, "code": "score = close", "axes": []}
    return scheduler.submit({"config": config, "ordinal": 0})["id"]


def run(scheduler, name="test"):
    uid = submit(scheduler, name)
    wait(lambda: scheduler.active is None)
    assert scheduler.status(uid)["state"] == "done", scheduler.status(uid)
    with gzip.open(jobs.run_path(uid).with_suffix(".gz")) as f:
        saved = json.load(f)
    assert saved["config"]["name"] == name
    return saved["device"]


def test_formula_builder_releases_inputs_without_cyclic_collection():
    class Panel:
        pass

    def build():
        panel = Panel()
        formula = Formula("score = delay(close, 1)", [])
        assert formula.build({"close": panel}, {}, lambda op, x, lag: x) is panel
        return weakref.ref(panel)

    enabled = gc.isenabled()
    gc.disable()
    try:
        panel = build()
        assert panel() is None
    finally:
        if enabled:
            gc.enable()


def test_job_saves_gpu_history_before_done_without_browser_polling(local, monkeypatch):
    scheduler, _ = local
    monkeypatch.setattr(server, "SCHEDULER", scheduler)
    sampled = Event()
    ticks = []

    def sample(targets, started_at):
        assert targets == ((None, 0, "a"),)
        at = started_at + len(ticks) * 500
        ticks.append(at)
        if len(ticks) == 2:
            sampled.set()
        return {"at": at, "cards": [{"reading": {
            "sampledAt": at, "used": 0, "total": 8, "utilization": 25,
        }}]}

    execute = scheduler._worker

    def run_after_readings(*args):
        assert sampled.wait(timeout=3)
        return execute(*args)

    monkeypatch.setattr(scheduler, "_sample_gpu", sample)
    monkeypatch.setattr(scheduler, "_worker", run_after_readings)
    identifier = submit(scheduler, "saved monitoring")
    wait(lambda: scheduler.status(identifier)["state"] == "done")
    wait(lambda: scheduler.active is None)
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        task = Thread(target=http.serve_forever, daemon=True)
        task.start()
        try:
            url = f"http://127.0.0.1:{http.server_port}/api/runs/{identifier}/gpu-history"
            with urlopen(url, timeout=5) as response:
                history = json.load(response)
        finally:
            http.shutdown()
            task.join(timeout=5)
    assert history["id"] == identifier
    card, = history["cards"]
    assert "key" not in card and card["ordinal"] == 0
    assert card["points"][:2] == [{"at": at, "load": 25, "memory": 0} for at in ticks[:2]]
    base = jobs.run_path(identifier)
    jobs.remove_run(identifier)
    assert not base.with_suffix(gpu_history.SUFFIX).exists()


def test_reuse_only_matching_device_and_live_worker(local, monkeypatch):
    scheduler, card = local
    first = run(scheduler)
    old = scheduler._idle[1]
    assert run(scheduler, "next") == first
    card["uuid"] = "b"
    run(scheduler)
    assert old.poll() is not None
    dead = scheduler._idle[1]
    dead.kill()
    dead.wait(timeout=5)
    run(scheduler)
    assert scheduler._idle[1] is not dead
    monkeypatch.setenv("SDV_STUDIO_REUSE_WORKER", "0")
    run(scheduler)
    assert scheduler._idle is None


def test_old_worker_must_not_echo_a_custom_ratio_without_acknowledging_it(local):
    scheduler, _ = local
    run(scheduler)
    config = default_config("demo") | {"code": "score = close", "axes": [], "longPct": 10}
    uid = scheduler.submit({"config": config, "ordinal": 0})["id"]
    wait(lambda: scheduler.active is None)
    assert scheduler.status(uid)["state"] == "error"
    assert "未确认多空比例" in scheduler.status(uid)["message"]
    assert not jobs.run_path(uid).with_suffix(".json").exists()


@pytest.mark.parametrize("mode", ["slow", "error", "partial"])
def test_reused_worker_dropped_after_cancellation_or_failure(local, mode):
    scheduler, _ = local
    run(scheduler)
    child = scheduler._idle[1]
    uid = submit(scheduler, mode)
    if mode == "slow":
        wait(lambda: scheduler.status(uid)["message"] == "ready")
        assert scheduler.process is child
        scheduler.cancel(uid)
    wait(lambda: scheduler.active is None)
    assert scheduler.status(uid)["state"] == ("cancelled" if mode == "slow" else "error")
    assert child.poll() is not None and scheduler._idle is None
    assert not jobs.run_path(uid).with_suffix(".json").exists()
    run(scheduler, "recovered")


def test_idle_expiry_and_shutdown(local, monkeypatch):
    scheduler, _ = local
    monkeypatch.setattr(jobs, "_WORKER_IDLE_SECONDS", 0.25)
    run(scheduler)
    child = scheduler._idle[1]
    wait(lambda: child.poll() is not None and scheduler._idle is None)
    run(scheduler)
    child = scheduler._idle[1]
    scheduler.close()
    assert child.poll() is not None and scheduler._idle is None


def test_broken_input_pipe_releases_slot_for_the_next_job(local):
    scheduler, _ = local
    run(scheduler)
    child = scheduler._idle[1]
    pipe = child.stdin

    class BrokenInput:
        def write(self, data):
            raise BrokenPipeError

        def close(self):
            pipe.close()
            raise BrokenPipeError

    child.stdin = BrokenInput()
    uid = submit(scheduler, "next")
    wait(lambda: scheduler.active is None)
    assert scheduler.status(uid)["state"] == "error"
    assert child.poll() is not None and scheduler._idle is None
    run(scheduler, "recovered")


def test_idle_timer_failure_reaps_worker_and_releases_slot(local, monkeypatch):
    scheduler, _ = local
    children = []
    original = jobs.Timer.start

    def start(timer):
        if timer.interval == jobs._WORKER_IDLE_SECONDS:
            children.append(scheduler._idle[1])
            raise RuntimeError("cannot start another thread")
        original(timer)

    monkeypatch.setattr(jobs.Timer, "start", start)
    run(scheduler)
    assert scheduler._idle is None and children[0].poll() is not None


def test_status_wait_is_opt_in_and_wakes_after_publication(local, monkeypatch):
    scheduler, _ = local
    monkeypatch.setattr(server, "SCHEDULER", scheduler)
    entered, release = Event(), Event()
    original_wait = scheduler._finished.wait
    prepare = jobs._prepare_report

    def block(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return prepare(*args, **kwargs)

    def waiting(timeout):
        release.set()
        return original_wait(timeout)

    monkeypatch.setattr(jobs, "_prepare_report", block)
    monkeypatch.setattr(scheduler._finished, "wait", waiting)
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        thread = Thread(target=http.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            uid = submit(scheduler, "wait")
            assert entered.wait(5)
            url = f"http://127.0.0.1:{http.server_port}/api/jobs/{uid}"
            with urlopen(url, timeout=5) as response:
                assert json.load(response)["state"] == "running" and not release.is_set()
            with urlopen(Request(url, headers={"X-Studio-Wait": "1"}), timeout=5) as response:
                assert json.load(response)["state"] == "done"
            assert jobs.history()[0]["id"] == uid
        finally:
            release.set()
            http.shutdown()
            thread.join(timeout=5)


def test_persistent_protocol_resolves_each_request(monkeypatch):
    seen = []
    monkeypatch.setattr(worker, "resolve_devices", lambda req: (seen.append(req["uuid"]) or 0, None))
    monkeypatch.setattr(worker, "evaluate", lambda *a, **kw: {})
    replies = []
    monkeypatch.setattr(worker, "send", lambda **kw: replies.append(kw))
    for uid in ("a", "b"):
        assert worker.main(line=jobs.encode({"config": {}, "ordinal": 0, "uuid": uid}))
    assert not worker.main(line=jobs.encode({"config": {}, "ordinal": 0, "uuid": "b", "package": {}}))
    assert seen == ["a", "b"] and "error" in replies[-1]


def test_compact_result_is_encoded_only_once(local, monkeypatch):
    scheduler, _ = local
    encode = jobs.encode

    def guard(value):
        assert "rows" not in value
        return encode(value)

    monkeypatch.setattr(jobs, "encode", guard)
    run(scheduler, '收益 "A" } {')
    meta, = jobs.history()
    with gzip.open(jobs.run_path(meta["id"]).with_suffix(".gz")) as f:
        saved = json.load(f)
    for key in ("id", "time", "config", "node", "device", "source"):
        assert saved[key] == meta[key]


def test_cancel_during_compression_wakes_waiters_without_publishing(local, monkeypatch):
    scheduler, _ = local
    entered, release, waiting = Event(), Event(), Event()
    compress = jobs.gzip.compress
    original = scheduler._finished.wait

    def block(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return compress(*args, **kwargs)

    def observe(timeout):
        waiting.set()
        return original(timeout)

    monkeypatch.setattr(jobs.gzip, "compress", block)
    monkeypatch.setattr(scheduler._finished, "wait", observe)
    uid = submit(scheduler, "cancel")
    states = []
    try:
        assert entered.wait(5)
        reader = Thread(target=lambda: states.append(scheduler.status(uid, wait=True)["state"]))
        reader.start()
        assert waiting.wait(2)
        scheduler.cancel(uid)
        reader.join(2)
        assert states == ["cancelled"]
    finally:
        release.set()
    wait(lambda: scheduler.active is None)
    assert jobs.history() == [] and not jobs.run_path(uid).with_suffix(".gz").exists()
    assert scheduler._idle is None
