"""Multi-GPU admission checks, with disposable replicas and no external SSH."""
import os
import subprocess
import sys
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest

from studio import devices, jobs, market, market_check, market_sync
from studio.templates import default_config
from studio.tests.market_fixture import replica


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(devices, "STATE", tmp_path / "state")
    monkeypatch.setattr(market, "STATE", devices.STATE)
    monkeypatch.setattr(jobs, "STATE", devices.STATE)
    monkeypatch.setattr(market, "DAILY", tmp_path / "daily")
    monkeypatch.setattr(jobs, "local_devices", lambda: {"cards": [
        {"index": 0, "uuid": "1" * 36, "available": True},
        {"index": 1, "uuid": "2" * 36, "available": True},
    ]})
    calls = []

    def loopback(node, cmd):
        calls.append(node["id"])
        return ["env", "HOME=" + str(tmp_path), "sh", "-c", cmd]

    monkeypatch.setattr(devices, "ssh_command", loopback)
    [node] = devices.update_profile({"host": "test.invalid", "port": 22, "name": "lab"})
    return node, tmp_path, calls


def test_all_local_single_and_standby_do_not_connect(setup):
    node, _, calls = setup
    market_check.require_ready("demo", [(node, {"package": {}})])
    market_check.require_ready("demo", [(None, {}), (None, {})])
    assert not calls


def test_missing_receipt_rejected_before_start(setup, monkeypatch):
    node, _, calls = setup
    scheduler = jobs.Scheduler()
    monkeypatch.setattr(scheduler, "start", lambda *a, **kw: pytest.fail("job must not start"))
    with pytest.raises(market_check.MarketNotReady) as exc:
        scheduler.submit({"config": default_config("demo"), "stream": True, "devices": [
            {"ordinal": 0},
            {"node": node["id"], "confirmHost": node["host"], "confirmPort": 22,
             "confirmPackage": "demo", "ordinal": 0, "uuid": "abcd0001-0000-0000-0000-000000000000"},
        ]})
    assert exc.value.issues == {node["id"]: "sync"}
    assert not calls and not scheduler.jobs


@pytest.mark.skipif(os.name != "posix", reason="uses a local Linux shell")
def test_healthy_missing_and_changed_remote_blocks_are_read_only(setup):
    node, home, calls = setup
    package, block = replica(node, home)
    targets = [(None, {}), (node, {"package": package}), (node, {"package": package})]
    metadata = market_sync._path(package["marketSlot"])
    before = (block.stat().st_mtime_ns, metadata.read_bytes(), metadata.stat().st_mtime_ns)
    market_check.require_ready("demo", targets)
    assert calls == [node["id"]]
    assert (block.stat().st_mtime_ns, metadata.read_bytes(), metadata.stat().st_mtime_ns) == before
    block.write_bytes(b"x" * block.stat().st_size)
    for _ in range(2):
        with pytest.raises(market_check.MarketNotReady) as failure:
            market_check.require_ready("demo", targets)
        assert failure.value.issues == {node["id"]: "sync"}
        assert metadata.read_bytes() == before[1]
        block.unlink(missing_ok=True)
    assert not block.exists()


def test_nodes_checked_concurrently_fail_closed_and_do_not_expose_output(setup, monkeypatch):
    node, home, _ = setup
    peer = devices.update_profile({"host": "other.invalid", "port": 22, "name": "other"})[-1]
    targets = [(n, {"package": replica(n, home)[0]}) for n in (node, peer)]
    both = Barrier(2)

    def fail(command, **kwargs):
        both.wait(timeout=4)
        raise subprocess.TimeoutExpired(command, 1, stderr=b"sensitive")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(market_check.MarketNotReady) as failure:
        market_check.require_ready("demo", targets)
    assert failure.value.issues == {node["id"]: "unavailable", peer["id"]: "unavailable"}
    assert "sensitive" not in str(failure.value)


@pytest.mark.skipif(os.name != "posix", reason="uses a local test project")
def test_existing_project_compares_actual_data_not_path_or_timestamps(setup, monkeypatch):
    _, home, calls = setup
    root = home / "project"
    root.mkdir()
    (root / ".venv").symlink_to(sys.prefix, target_is_directory=True)
    (root / "studio").symlink_to(Path(market.__file__).parent, target_is_directory=True)
    data = root / "remote"
    node = devices.update_profile({"host": "full.invalid", "name": "full", "port": 22,
                                    "autoPrepare": False, "root": str(root)})[-1]
    monkeypatch.setenv("SDV_STUDIO_DAILY", str(data))
    for directory in (market.DAILY, data):
        directory.mkdir()
        np.save(directory / "dates.npy", np.arange(12).astype("datetime64[D]"))
        np.save(directory / "close.npy", np.ones((12, 2), dtype="f"))
    targets = [(None, {}), (node, {})]
    market_check.require_ready("daily", targets)
    market_check.require_ready("demo", targets)
    assert calls == [node["id"]] * 2
    np.save(data / "close.npy", np.full((12, 2), 2, dtype="f"))
    with pytest.raises(market_check.MarketNotReady) as err:
        market_check.require_ready("daily", targets)
    assert err.value.issues == {node["id"]: "project"}
    (data / "close.npy").unlink()
    with pytest.raises(market_check.MarketNotReady) as err:
        market_check.require_ready("daily", targets)
    assert err.value.issues == {node["id"]: "project"}
    assert not (data / "close.npy").exists()


@pytest.mark.skipif(os.name != "posix", reason="matches native Linux store ownership and permissions")
def test_native_permissions_symlinks_and_busy_copy_fail_before_launch(setup):
    import fcntl

    node, home, _ = setup
    package, block = replica(node, home)
    targets = [(None, {}), (node, {"package": package})]
    block.parent.chmod(0o755)
    with pytest.raises(market_check.MarketNotReady):
        market_check.require_ready("demo", targets)
    block.parent.chmod(0o700)
    block.chmod(0o644)
    with pytest.raises(market_check.MarketNotReady):
        market_check.require_ready("demo", targets)
    block.chmod(0o600)
    file = block.rename(home / "other")
    block.symlink_to(file)
    with pytest.raises(market_check.MarketNotReady):
        market_check.require_ready("demo", targets)
    block.unlink()
    file.rename(block)
    directory = os.open(block.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        with pytest.raises(market_check.MarketNotReady):
            market_check.require_ready("demo", targets)
    finally:
        os.close(directory)
    market_check.require_ready("demo", targets)


def test_every_card_requires_a_confirmed_version_and_matching_slot(setup):
    node, home, calls = setup
    package, _ = replica(node, home)
    for bad in ({}, package | {"marketSlot": "0" * 32}, package | {"marketVersion": "f" * 64}):
        with pytest.raises(market_check.MarketNotReady) as failure:
            market_check.require_ready("demo", [(node, {"package": bad}), (node, {"package": package})])
        assert failure.value.issues == {node["id"]: "sync"}
        assert not calls


def test_research_checks_the_actual_replica_without_job_transfer_rights(setup):
    node, home, calls = setup
    targets = [(None, {}), (node, {"package": {"ordinal": 0}})]
    with pytest.raises(market_check.MarketNotReady):
        market_check.require_ready("demo", targets, research=True)
    assert not calls
    _, block = replica(node, home)
    market_check.require_ready("demo", targets, research=True)
    assert calls == [node["id"]]
    assert "marketVersion" not in targets[1][1]["package"]
    block.unlink()
    with pytest.raises(market_check.MarketNotReady):
        market_check.require_ready("demo", targets, research=True)


def test_profile_and_receipt_are_rechecked_after_remote_reply(setup, monkeypatch):
    node, home, _ = setup
    package, _ = replica(node, home)
    targets = [(None, {}), (node, {"package": package})]

    def clear(source, cmd, payload):
        market_sync._path(package["marketSlot"]).unlink()
        return b"SDV-READY"

    monkeypatch.setattr(market_check, "_read", clear)
    with pytest.raises(market_check.MarketNotReady):
        market_check.require_ready("demo", targets)

    def change(source, cmd, payload):
        devices.update_profile(source | {"host": "replaced.invalid"})
        return b"SDV-READY"

    replica(node, home)
    monkeypatch.setattr(market_check, "_read", change)
    with pytest.raises(market_check.MarketNotReady):
        market_check.require_ready("demo", targets)


def test_http_jobs_uses_current_sync_receipts_and_rejects_stale_busy_and_failed_hosts(setup, monkeypatch):
    import json
    from threading import Thread
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from studio import market_tasks, server

    node, home, calls = setup
    package, block = replica(node, home)
    tasks = market_tasks.MarketTasks()
    scheduler = jobs.Scheduler()
    monkeypatch.setattr(server, "SCHEDULER", scheduler)
    monkeypatch.setattr(server, "MARKET_TASKS", tasks)
    entry = {"node": node["id"], "confirmHost": node["host"], "confirmPort": 22,
             "confirmPackage": "demo", "ordinal": 0, "uuid": "abcd0001-0000-0000-0000-000000000000",
             "confirmReplica": package["marketVersion"]}
    payload = {"config": default_config("demo"), "stream": True,
               "devices": [{"ordinal": 0}, entry]}
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()

        def reject(reason, body=payload):
            req = Request(f"http://127.0.0.1:{http.server_port}/api/jobs",
                          data=json.dumps(body).encode(),
                          headers={"X-Studio": "1", "Content-Type": "application/json"})
            with pytest.raises(HTTPError) as exc:
                urlopen(req, timeout=5)
            assert exc.value.code == 409
            error = json.load(exc.value)
            assert error["marketIssues"] == {node["id"]: reason}
            assert node["host"] not in error["error"]
            assert scheduler.active is None and not scheduler.jobs

        try:
            # Submission must not scan the remote copy, even if it disappears
            # after synchronization. The worker checks the actual slices at load.
            block.unlink()
            starts = []
            monkeypatch.setattr(scheduler, "start", lambda job, *args, **kwargs: starts.append(job) or job)
            req = Request(f"http://127.0.0.1:{http.server_port}/api/jobs",
                          data=json.dumps(payload).encode(),
                          headers={"X-Studio": "1", "Content-Type": "application/json"})
            with urlopen(req, timeout=5) as result:
                assert json.load(result)["state"] == "running"
            assert len(starts) == 1 and not calls
            tasks.job = {"running": True, "items": {node["id"]: {}}, "dataset": "demo"}
            reject("busy")
            tasks.job["running"] = False
            for state in ("failed", "cancelled"):
                tasks.job["items"][node["id"]] = {"state": state}
                reject("sync")
            tasks.job = None
            entry["confirmReplica"] = "f" * 64
            reject("sync")
            # The single-card API must also keep the dialog open on a version race.
            reject("sync", {"config": payload["config"], **entry})
            entry["confirmReplica"] = package["marketVersion"]
            market_sync._path(package["marketSlot"]).unlink()
            reject("sync")
            assert len(starts) == 1 and not calls
        finally:
            http.shutdown()
            worker.join(timeout=5)


def test_market_sync_cannot_replace_an_active_check(setup):
    from studio import market_tasks

    node, _, _ = setup
    tasks = market_tasks.MarketTasks()
    payload = {"config": {"dataset": "demo"}, "devices": [{}, {"node": node["id"]}]}
    sync = {"dataset": "demo", "action": "clear", "confirmAction": "clear",
            "targets": [{"id": node["id"], "confirmHost": node["host"], "confirmPort": 22}]}
    with tasks.checking(payload):
        with pytest.raises(ValueError, match="行情操作结束"):
            tasks.start(sync)
        with tasks.checking({"dataset": "daily", "devices": [{"node": node["id"]}]}, research=True):
            assert not tasks.job
    assert not tasks.checks and not tasks.job


def test_mining_also_stops_before_start_with_missing_data(setup, monkeypatch):
    from studio import server
    from studio.plugins.rdagent import runtime
    from studio.tests.test_mining import request

    node, _, calls = setup
    scheduler = jobs.Scheduler()
    monkeypatch.setattr(server, "SCHEDULER", scheduler)
    monkeypatch.setenv("SDV_AI_MODEL", "local")
    monkeypatch.setenv("SDV_AI_KEY", "local-test")
    monkeypatch.setenv("SDV_AI_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setattr(runtime, "ready", lambda: True)
    target = {"node": node["id"], "confirmHost": node["host"], "confirmPort": 22,
              "confirmPackage": "demo", "confirmMining": "demo", "ordinal": 0,
              "uuid": "abcd0001-0000-0000-0000-000000000000"}
    with pytest.raises(market_check.MarketNotReady) as err:
        server.post("/api/mining", request(devices=[target]))
    assert err.value.issues == {node["id"]: "sync"}
    assert not calls and not scheduler.jobs


def test_presync_only_contacts_existing_project_in_mixed_jobs(setup, monkeypatch):
    from studio import project_market

    node, home, calls = setup
    package, _ = replica(node, home)
    manual = devices.update_profile({"host": "full.invalid", "name": "full", "port": 22,
                                     "autoPrepare": False, "root": "/opt/full"})[-1]
    targets = [(node, {"package": package}), (manual, {})]

    def read(host, command, body):
        calls.append(host["id"])
        return b"SDV-MARKET " + project_market.identity("demo").encode()

    monkeypatch.setattr(market_check, "_read", read)
    market_check.require_ready("demo", targets, use_presync=True)
    assert calls == [manual["id"]]


def test_confirm_dialog_requires_sync_for_single_managed_node(setup):
    from studio import market_tasks

    node, home, calls = setup
    tasks = market_tasks.MarketTasks()
    payload = {"node": node["id"], "config": {"dataset": "demo"}, "confirmPackage": "demo"}
    with pytest.raises(market_check.MarketNotReady), tasks.checking(payload):
        pytest.fail("missing version accepted")
    package, _ = replica(node, home)
    payload["confirmReplica"] = package["marketVersion"]
    with tasks.checking(payload):
        assert ("demo", node["id"]) in tasks.checks
    tasks.job = {"running": True, "items": {node["id"]: {}}, "dataset": "demo"}
    with pytest.raises(market_check.MarketNotReady), tasks.checking(payload):
        pytest.fail("busy node accepted")
    assert not calls
