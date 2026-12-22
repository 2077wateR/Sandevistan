"""GPU telemetry tests use disposable processes only, never real SSH."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from studio import devices, gpu_history, gpu_metrics, jobs, server
from studio.tests.test_reusable_worker import wait

SMI = r"""
import time
print("ignore this diagnostic")
print("0, GPU-BB, Second, 12288, 0, 0, [N/A], 550, 8.6")
print("1, GPU-AA, First, 8192, 4096, 31, 68, 550, 8.9", flush=True)
time.sleep(30)
"""


@pytest.fixture
def metrics(tmp_path, monkeypatch):
    service = gpu_metrics.GpuMetrics()
    monkeypatch.setattr(server, "GPU_METRICS", service)
    monkeypatch.setattr(devices, "STATE", tmp_path)
    monkeypatch.setattr(devices, "_PASSWORDS", {})
    monkeypatch.setattr(devices, "ssh_command", lambda *_: pytest.fail("unexpected SSH"))
    monkeypatch.setattr(devices, "probe", lambda _: [{"uuid": "AA"}, {"uuid": "BB"}])
    try:
        yield service
    finally:
        service.reap(close=True)


def target(**settings):
    node, = server.post("/api/nodes", {"name": "GPU", "host": "gpu.invalid", "port": 22} | settings)
    return {
        "id": node["id"], "confirmHost": node["host"], "confirmPort": node["port"],
        "confirmPlatform": devices.node_platform(node), "uuids": ["aa", "BB"],
    }


def approved(payload):
    first, second = server.post("/api/nodes/probe", payload)
    assert first["monitorId"] == second["monitorId"]
    return payload | {"monitorId": first["monitorId"]}


def poll(data):
    return server.post("/api/devices/metrics", data)


@pytest.mark.parametrize("uuids", [None, "AA", [], [None], [""], [42]])
def test_no_monitor_started_for_invalid_devices(metrics, uuids):
    with pytest.raises(ValueError):
        poll({"uuids": uuids})
    assert metrics.local.thread is None


def test_local_stream_shared_per_host_expires_and_drops_stale_values(metrics, monkeypatch):
    monkeypatch.setattr(devices, "SMI", [sys.executable, "-u", "-c", SMI])
    monkeypatch.setattr(devices, "cuda_runtime", lambda: pytest.fail("metrics must not rediscover CUDA"))
    local = metrics.local
    payload = {"uuids": ["aa", "BB"]}
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(poll, [payload] * 8))
    wait(lambda: len(poll(payload).get("readings", {})) == 2)
    proc = local.proc
    data = poll(payload)["readings"]
    assert data["aa"] == {
        "used": 4096, "total": 8192, "utilization": 31, "temperature": 68,
        "sampledAt": data["aa"]["sampledAt"],
    }
    assert 0 <= time.time() * 1000 - data["aa"]["sampledAt"] < 3000
    assert data["bb"]["used"] == data["bb"]["utilization"] == 0
    assert data["bb"]["temperature"] is None
    assert list(poll({"uuids": ["AA"]})["readings"]) == ["aa"]
    assert local.proc is proc
    with local.lock:
        local.samples["aa"] = (time.monotonic() - 4, data["aa"])
    assert list(poll(payload)["readings"]) == ["bb"]
    local.requested -= 5
    metrics.reap()
    wait(lambda: local.thread is None)
    assert proc.poll() is not None and not local.samples
    poll(payload)
    wait(lambda: local.proc is not None)
    assert local.proc is not proc


def test_only_probed_unchanged_targets_can_start_remote_monitoring(metrics, monkeypatch):
    payload = target()
    assert poll(payload)["state"] == "recheck"
    request = approved(payload)
    for patch in ({"monitorId": "forged"}, {"confirmHost": "other.invalid"}, {"confirmPort": 1},
                  {"confirmPlatform": "windows"}):
        assert poll(request | patch) == {"state": "recheck"}
    assert metrics.remote[payload["id"]].thread is None
    commands = []

    def fake(node, command):
        commands.append(command)
        return [sys.executable, "-u", "-c", SMI]

    monkeypatch.setattr(devices, "ssh_command", fake)
    wait(lambda: poll(request)["state"] == "live")
    assert poll(approved(payload))["state"] == "live"
    assert commands == [" ".join([*devices.SMI, "--loop=1"])]
    sampler = metrics.remote[request["id"]]
    node = devices.profile(payload["id"])
    server.post("/api/nodes", node | {"name": "Edited"})
    assert poll(request) == {"state": "recheck"}
    wait(lambda: sampler.thread is None)
    assert len(commands) == 1
    new = approved(payload)
    assert new["monitorId"] != request["monitorId"]
    server.post("/api/nodes/remove", {"id": payload["id"]})
    assert poll(new) == {"state": "recheck"}


def test_probe_fallback_never_opens_monitor(metrics, monkeypatch):
    payload = target()
    previous = approved(payload)
    monkeypatch.setattr(devices, "probe", lambda _: [{"uuid": "AA", "probeWarning": "no NVML"}])
    card, = server.post("/api/nodes/probe", payload)
    assert "monitorId" not in card and not metrics.remote
    assert poll(previous) == {"state": "recheck"}


def test_remote_monitor_only_reads_currently_probed_gpus(metrics, monkeypatch):
    request = approved(target())
    assert poll(request | {"uuids": ["AA", "unknown"]}) == {"state": "recheck"}
    first = metrics.remote[request["id"]]
    assert first.thread is None
    monkeypatch.setattr(devices, "ssh_command", lambda *_: [sys.executable, "-u", "-c", SMI])
    wait(lambda: poll(request)["state"] == "live")
    monkeypatch.setattr(devices, "probe", lambda _: [{"uuid": "AA"}])
    card, = server.post("/api/nodes/probe", request)
    assert card["monitorId"] != request["monitorId"]
    wait(lambda: first.thread is None)
    assert poll(request) == {"state": "recheck"}
    current = request | {"monitorId": card["monitorId"], "uuids": ["aa"]}
    wait(lambda: poll(current)["state"] == "live")
    assert list(metrics.remote[request["id"]].samples) == ["aa"]


def test_windows_requires_heartbeat_and_bounds_disconnected_child(metrics, monkeypatch):
    request = approved(target(platform="windows", autoPrepare=True))
    commands = []

    def fake(node, command):
        commands.append(command)
        return [sys.executable, "-u", "-c", "import sys; assert sys.stdin.read(1)=='1'\n" + SMI]

    monkeypatch.setattr(devices, "ssh_command", fake)
    wait(lambda: poll(request)["state"] == "live")
    cmd, = commands
    assert cmd.startswith("powershell.exe ") and "--loop=1" in cmd
    assert "ReadAsync" in cmd and ".Wait(" in cmd and "finally" in cmd and "$p.Kill()" in cmd
    assert "python" not in cmd.lower() and "CreateDirectory" not in cmd


def test_disconnect_recovers_but_a_failed_login_requires_a_fresh_probe(metrics, monkeypatch):
    request = approved(target())
    commands = []

    def fake(node, command):
        commands.append(command)
        if len(commands) == 2:
            return [sys.executable, "-c", "import sys; sys.exit('never show this remote output')"]
        return [sys.executable, "-u", "-c", SMI]

    monkeypatch.setattr(devices, "ssh_command", fake)
    wait(lambda: poll(request)["state"] == "live")
    sampler = metrics.remote[request["id"]]
    sampler.proc.kill()
    wait(lambda: sampler.thread is None)
    assert poll(request) == {"state": "retry"}
    sampler.retry = 0
    wait(lambda: poll(request) == {"state": "recheck"})
    assert poll(request) == {"state": "recheck"} and len(commands) == 2
    fresh = approved(request)
    wait(lambda: poll(fresh)["state"] == "live")
    assert len(commands) == 3


def test_stalled_reader_terminated_without_blocking_other_hosts(metrics, monkeypatch):
    request = approved(target())
    monkeypatch.setattr(devices, "ssh_command", lambda *_: [sys.executable, "-c", "import time;time.sleep(30)"])
    monkeypatch.setattr(devices, "SMI", [sys.executable, "-u", "-c", SMI])
    assert poll(request)["state"] == "starting"
    wait(lambda: poll({"uuids": ["aa"]})["state"] == "live")
    remote = metrics.remote[request["id"]]
    wait(lambda: remote.proc is not None)
    remote.deadline = 0
    metrics.reap()
    wait(lambda: remote.thread is None)
    assert poll(request) == {"state": "retry"}
    assert poll({"uuids": ["aa"]})["state"] == "live"


def test_backtest_uses_only_active_targets_and_shares_approved_sampler(metrics, monkeypatch):
    from studio.jobs import Scheduler

    payload = target()
    node = devices.profile(payload["id"], connected=True)
    scheduler = Scheduler()
    monkeypatch.setattr(server, "SCHEDULER", scheduler)
    timestamp = time.time_ns() // 1_000_000
    scheduler.active = "run"
    scheduler.jobs["run"] = {"id": "run", "state": "running", "startedAt": timestamp}
    scheduler._monitor_targets = ((node, 1, "aa"), (node, 0, "bb"), (node, 2, "other"))
    job = {"id": "run", "startedAt": timestamp}
    def read(data):
        return server.post("/api/jobs/gpu-metrics", data)

    assert read(job | {"startedAt": timestamp - 1}) == {"cards": []}
    assert read(job | {"id": "another"}) == {"cards": []}
    assert [card["state"] for card in read(job)["cards"]] == ["recheck"] * 3
    request = approved(payload)
    remote = metrics.remote[node["id"]]
    monkeypatch.setattr(devices, "ssh_command", lambda *_: [sys.executable, "-u", "-c", SMI])
    wait(lambda: read(job)["cards"][0]["reading"] is not None)
    cards = read(job)["cards"]
    assert [(c["ordinal"], c["reading"] and c["reading"]["utilization"]) for c in cards] == [
        (1, 31), (0, 0), (2, None),
    ]
    assert cards[2]["state"] == "recheck"
    proc = remote.proc
    assert poll(request)["state"] == "live" and remote.proc is proc
    with remote.lock:
        remote.samples["aa"][1]["sampledAt"] = timestamp - 1
    assert read(job)["cards"][0]["reading"] is None
    metrics.forget(node["id"])
    assert read(job)["cards"][0]["state"] == "recheck"
    scheduler.jobs["run"]["state"] = "done"
    assert read(job) == {"cards": []}


def test_gpu_history_combines_resume_attempts_and_preserves_observation_gaps(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "STATE", tmp_path)
    identifier = "a" * 32
    base = jobs.run_path(identifier)
    base.parent.mkdir()
    base.with_suffix(".sqlite").touch()
    assert gpu_history.report(base) is None
    targets = ((None, 0, "gpu-a"),)

    def point(capture, at, utilization):
        reading = None if utilization is None else {
            "sampledAt": at, "used": 4, "total": 8, "utilization": utilization,
        }
        capture._append({"at": at, "cards": [{"reading": reading}]})

    first = gpu_history.Capture(100, targets, None)
    point(first, 105, 0)
    point(first, 105, 99)
    point(first, 110, None)
    point(first, 115, 11)
    first.save(base)

    resumed = gpu_history.Capture(300, targets, None)
    point(resumed, 310, 80)
    resumed.save(base)
    record = gpu_history.report(base)
    assert record["startedAt"] == 100 and record["at"] == 310
    assert record["cards"][0]["points"] == [
        {"at": 105, "load": 0, "memory": 50},
        {"at": 115, "load": 11, "memory": 50, "breakBefore": True},
        {"at": 310, "load": 80, "memory": 50, "breakBefore": True},
    ]
    jobs.remove_run(identifier)
    assert not base.with_suffix(gpu_history.SUFFIX).exists()
    with pytest.raises(FileNotFoundError):
        gpu_history.report(base)
