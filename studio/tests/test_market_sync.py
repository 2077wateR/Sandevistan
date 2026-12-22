"""Isolated daily snapshots and real native-worker reads. No external SSH."""
import json
import platform
import sys
from threading import Event, Thread
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pytest

from studio import (
    devices,
    engine,
    jobs,
    market,
    market_check,
    market_sync,
    market_tasks,
    remote_package,
    server,
)
from studio.templates import default_config

LOCAL = {"name": "Lab", "host": "test@worker.invalid", "port": 2222}
NATIVE = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine().lower() != "x86_64",
    reason="Linux x86-64 worker",
)


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    daily = tmp_path / "daily"
    daily.mkdir()
    monkeypatch.setattr(market, "DAILY", daily)
    monkeypatch.setattr(market, "STATE", tmp_path / "studio")
    monkeypatch.setattr(devices, "STATE", market.STATE)
    monkeypatch.setattr(devices, "ssh_command", lambda node, cmd: ["env", f"HOME={home}", "sh", "-c", cmd])
    monkeypatch.setenv("SDV_CACHE_DIR", str(tmp_path / "controller"))
    [node] = devices.update_profile(LOCAL)
    return node, home


def source(n=300, size=64, seed=1216):
    rng = np.random.default_rng(seed)
    dates = np.datetime64("2023-01-01") + np.arange(n)
    data = rng.random((n, 3, size), dtype=np.float32) + 1.
    for key, array in zip(("close", "volume", "amount"), data.transpose(1, 0, 2), strict=True):
        array[17, 1] = np.nan
        if key == "volume":
            array[45, 2] = 0.
        np.save(market.DAILY / key, array, allow_pickle=False)
    np.save(market.DAILY / "dates", dates)
    np.save(market.DAILY / "codes", np.asarray([f"a{i}" for i in range(size)]))


def test_manifest_is_versioned_and_ignores_unrelated_files(fixture):
    source()
    info = market_sync.source_info()
    assert info["count"] == 64 and info["days"] == 300
    assert {"close", "volume", "returns", "vwap"} <= set(info["fields"])
    np.save(market.DAILY / "ignored", [1])
    assert market_sync.source_info() == info
    np.save(market.DAILY / "volume", np.zeros((2, 3)))
    with pytest.raises(ValueError, match="维度"):
        market_sync.source_info()


def package_for(node):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return {"node": devices.check_profile(node), "ordinal": 0,
            "uuid": str(torch.cuda.get_device_properties(0).uuid), "marketSlot": market_sync.slot(node)}


def run_action(package, action):
    with remote_package.session(package) as worker:
        return market_sync.transfer(worker, package["marketSlot"], action, market_sync.source_info()["stamp"])


@NATIVE
def test_native_manifest_changes_repair_and_scoped_cleanup(fixture):
    node, home = fixture
    source()
    package = package_for(node)
    first = run_action(package, "sync")
    assert first["uploaded"] == first["size"] > 0
    assert run_action(package, "verify")["version"] == first["version"]
    assert run_action(package, "sync")["uploaded"] == 0
    source(n=301)
    newer = run_action(package, "sync")
    assert newer["version"] != first["version"] and 0 < newer["uploaded"] <= 8 + 64 * (6 * 8 + 1)
    vol = np.load(market.DAILY / "volume.npy")
    vol[10, 2] += .1
    np.save(market.DAILY / "volume", vol)
    changed = run_action(package, "sync")
    assert 0 < changed["uploaded"] <= 64 * 2 * 8
    folder = home / ".cache/sandevistan" / ("daily-v1-" + package["marketSlot"])
    blob = next(file for file in folder.iterdir() if len(file.name) == 64)
    blob.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="校验"):
        run_action(package, "verify")
    assert run_action(package, "sync")["uploaded"] > 0
    keep = folder / "unrelated"
    keep.write_bytes(b"unrelated")
    run_action(package, "clear")
    assert list(folder.iterdir()) == [keep]
    assert (market.DAILY / "close.npy").exists()
    assert not (home / ".cache/sandevistan/blocks-v1").exists()


def _compare(a, b):
    for x, y in zip([a, *a.get("extraResults", [])], [b, *b.get("extraResults", [])], strict=True):
        assert x["dates"] == y["dates"] and x["benchmark"] == y["benchmark"]
        for left, right in zip(x["rows"], y["rows"], strict=True):
            assert left["params"] == right["params"] and left["id"] == right["id"]
            for field in ("metrics", "curves", "periods"):
                assert left[field].keys() == right[field].keys()
                for name in left[field]:
                    np.testing.assert_allclose(np.asarray(left[field][name], dtype=float),
                                               np.asarray(right[field][name], dtype=float),
                                               rtol=2e-5, atol=1e-6, equal_nan=True, err_msg=name)


@NATIVE
def test_snapshot_reads_real_slices_and_computes_static_ranks_on_worker(fixture):
    node, _home = fixture
    source()
    package = package_for(node)
    version = run_action(package, "sync")["version"]
    package["marketVersion"] = version
    cfg = default_config() | {"start": "2023-02-01", "end": "2023-05-10",
                                  "extraRanges": [{"start": "2023-08-01", "end": "2023-09-29"}]}
    for patch in ({}, {"code": "score = cs_rank(returns) - cs_rank(vwap)", "axes": []},
                  {"code": "score = close", "axes": [], "lag": 0}):
        expected = engine.evaluate(cfg | patch, 0)
        actual = engine.evaluate(cfg | patch, 0, package=package)
        _compare(actual, expected)
        tx = actual["transfer"]
        assert tx["dailyVersion"] == version and tx["dailyBytes"] > 0
        assert tx["panelUploaded"] == 0 and tx["remoteFactors"] and not tx["localFactors"]
    warm = engine.evaluate(cfg, 0, package=package | {"cache": True})
    _compare(warm, engine.evaluate(cfg, 0))
    assert warm["transfer"]["cacheEnabled"] and warm["transfer"]["dailyBytes"]
    source(n=301)
    with pytest.raises(ValueError, match="重新同步"):
        engine.evaluate(cfg, 0, package=package)


def request_for(*nodes, action="sync"):
    return {"action": action, "confirmAction": action, "dataset": "daily", "stamp": market_sync.source_info()["stamp"],
            "targets": [{"id": n["id"], "confirmHost": n["host"], "confirmPort": n["port"],
                         "confirmPlatform": devices.node_platform(n)} for n in nodes]}


def test_status_is_local_and_consent_matches_source_platform_endpoint(fixture, monkeypatch):
    node, _ = fixture
    source()
    tasks = market_tasks.MarketTasks()
    monkeypatch.setattr(server, "MARKET_TASKS", tasks)
    monkeypatch.setattr(devices, "probe", lambda *args: pytest.fail("must not open SSH"))
    assert tasks.status()["copies"] == {}
    req = request_for(node)
    entry, = req["targets"]
    for patch in ({"action": "verify"}, {"dataset": "demo"}, {"stamp": "old"},
                  {"targets": []}, {"targets": [entry, entry]}, {"targets": [False]},
                  *({"targets": [entry | p]} for p in ({"confirmHost": "other.invalid"},
                                                        {"confirmPlatform": "windows"},
                                                        {"confirmPort": 22}))):
        with pytest.raises(ValueError):
            server.post("/api/market-sync", req | patch)
    cfg = {"dataset": "daily"}
    for bad in ({"node": None}, {"confirmPackage": "demo"}, {"confirmPackage": None}):
        with pytest.raises(ValueError, match="自动准备节点"):
            jobs._target(cfg, {"node": node["id"], "confirmPackage": "daily", "confirmReplica": "abc"} | bad,
                         [], None)
    key = market_sync.slot(node)
    assert key == market_sync.slot(node | {"name": "changed"})
    assert key != market_sync.slot(node | {"port": node["port"]+1})
    (path := market_sync._path(key)).parent.mkdir(parents=True)
    path.write_text("not a receipt")
    assert tasks.status()["copies"][node["id"]] == {"state": "invalid"}
    with pytest.raises(ValueError):
        market_sync._path("../outside")


def test_one_job_and_cancellation_is_scoped(fixture, monkeypatch):
    node, _ = fixture
    source()
    other = devices.update_profile(LOCAL | {"name": "other", "host": "b.invalid"})[-1]
    started, release = Event(), Event()
    tasks = market_tasks.MarketTasks()
    monkeypatch.setattr(server, "MARKET_TASKS", tasks)
    calls = []

    def wait(n, job, stamp, item):
        calls.append(n["id"])
        started.set()
        assert release.wait(timeout=10)

    req = request_for(node, other)
    monkeypatch.setattr(tasks, "_execute", wait)
    job = server.post("/api/market-sync", req)["task"]
    assert started.wait(timeout=5)
    with pytest.raises(ValueError, match="请等待"):
        server.post("/api/nodes/remove", {"id": node["id"]})
    assert devices.profile(node["id"]) == node
    with pytest.raises(ValueError, match="已有"):
        tasks.start(req)
    with pytest.raises(ValueError):
        tasks.cancel("not-my-job")
    assert server.post("/api/market-sync/cancel", {"id": job["id"]})["task"]["cancelled"]
    release.set()
    tasks.close()
    assert calls == [node["id"]]
    final = tasks.status()["task"]
    assert not final["running"]
    assert [i["state"] for i in final["items"].values()] == ["cancelled", "cancelled"]

    def retry(n, *_):
        if n == node:
            raise OSError("SSH-private-text")
        return {"size": 7, "uploaded": 3}

    monkeypatch.setattr(tasks, "_execute", retry)
    tasks.start(req)
    tasks.thread.join(timeout=10)
    failed, good = tasks.status()["task"]["items"].values()
    assert failed["state"] == "failed" and "SSH-private-text" not in failed["error"]
    assert good["state"] == "done" and good["uploaded"] == 3


@NATIVE
def test_shared_readers_block_changes_and_stale_jobs(fixture):
    node, _ = fixture
    source()
    package = package_for(node)
    first = run_action(package, "sync")
    payload = request_for(node)["targets"][0] | {"confirmReplica": first["version"], "confirmPackage": "daily",
                                                "node": node["id"], "ordinal": 0, "uuid": package["uuid"]}
    controller = {"index": 0, "uuid": package["uuid"]}

    def target(**opts):
        return jobs._target({"dataset": "daily"}, payload | opts, [], controller)[1]["package"]

    package = target()
    with pytest.raises(ValueError, match="版本"):
        target(confirmReplica="f" * 64)
    with remote_package.session(package) as worker:
        market_sync.attach(worker, package)
        assert run_action(package, "verify")["version"] == first["version"]
        for action in ("sync", "clear"):
            with pytest.raises(ValueError, match="正在使用"):
                run_action(package, action)
    assert target() == package
    source(n=301)
    with pytest.raises(ValueError, match="版本"):
        target()
    assert market_tasks.MarketTasks().status()["copies"][node["id"]]["state"] == "stale"


@NATIVE
@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_snapshot_fallback_and_corrupt_slice(fixture, damage):
    node, home = fixture
    source()
    package = package_for(node)
    package["marketVersion"] = run_action(package, "sync")["version"]
    cfg = default_config() | {"start": "2023-02-01", "end": "2023-05-10", "code": "score = rolling_max(close, 7)", "axes": []}
    actual = engine.evaluate(cfg, 0, package=package)
    _compare(actual, engine.evaluate(cfg, 0))
    assert actual["transfer"]["localFactors"] == 1 and actual["transfer"]["panelUploaded"] > 0
    key = package["marketSlot"]
    blob = market_sync.receipt(key)["blocks"]["close"][0]["digest"]
    path = home / ".cache/sandevistan" / ("daily-v1-" + key) / blob
    size = path.stat().st_size
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"x" * size)
    with pytest.raises(ValueError, match="切片校验"):
        engine.evaluate(cfg | {"code": "score = close"}, 0, package=package)
    with pytest.raises(ValueError, match="完整性校验"):
        run_action(package, "verify")
    assert market_tasks.MarketTasks().status()["copies"][node["id"]]["state"] == "invalid"
    assert run_action(package, "sync")["uploaded"] == size == path.stat().st_size
    assert market_tasks.MarketTasks().status()["copies"][node["id"]]["state"] == "ready"


@NATIVE
def test_interrupted_transfer_reuses_completed_fields_without_publishing(fixture):
    node, _ = fixture
    source()
    pkg = package_for(node)
    key = pkg["marketSlot"]
    info = market_sync.source_info()
    sent = []

    def stop_after_close(_, uploaded):
        sent.append(uploaded)
        if len(sent) == 3:
            raise ValueError("stop")

    with pytest.raises(ValueError, match="stop"), remote_package.session(pkg) as worker:
        market_sync.transfer(worker, key, "sync", info["stamp"], stop_after_close)
    assert market_sync.receipt(key) is None and 0 < sent[-1] < info["size"]
    retried = run_action(pkg, "sync")
    assert retried["uploaded"] == info["size"] - sent[-1]
    assert run_action(pkg, "verify")["version"] == retried["version"]
    before = market_sync.receipt(key)
    source(seed=1217)
    with pytest.raises(ValueError, match="stop"), remote_package.session(pkg) as worker:
        sent.clear()
        market_sync.transfer(worker, key, "sync", market_sync.source_info()["stamp"], stop_after_close)
    assert market_sync.receipt(key) == before
    source()
    assert run_action(pkg, "verify")["version"] == before["version"]


def saved_market(seed=1, *, provided=False):
    rng = np.random.default_rng(seed)
    instruments = {f"x{i}": {} for i in range(12)}
    rows = ["date,code,close,volume,amount"]
    for day in np.datetime64("2023-01-01") + np.arange(235):
        for code in instruments:
            if code == "x5" and rng.random() < .1:
                continue
            close = rng.random() * 10 + 12
            volume = rng.integers(1, 2000)
            rows.append(f"{day},{code},{close},{volume},{volume * close}")
    return market.import_csv("\n".join(rows).encode(), "Small", instruments=instruments if provided else None)


def test_dataset_selection_uses_its_own_stamp_and_rejects_unknown_sources(fixture, monkeypatch):
    node, _ = fixture
    source()
    a, b = saved_market(provided=True), saved_market(2)
    tasks = market_tasks.MarketTasks()
    monkeypatch.setattr(devices, "probe", lambda *args: pytest.fail("no SSH"))
    info = tasks.status(a["id"])["source"]
    assert info["id"] == a["id"] and info["provider"] == "Twelve Data"
    assert info["size"] == 235 * 8 + 12 * (235 * 41 + 234 * 8)
    assert info["stamp"] != tasks.status(b["id"])["source"]["stamp"]
    assert info["stamp"] != tasks.status()["source"]["stamp"]
    assert market_sync.slot(node) == market_sync.slot(node, "daily")
    assert len({market_sync.slot(node, k) for k in ("daily", "demo", a["id"], b["id"])}) == 4
    assert tasks.status("demo")["source"]["count"] == 160
    req = request_for(node) | {"dataset": a["id"], "stamp": info["stamp"]}
    for bad in (b["id"], "daily", "demo", "", None, "csv-" + "f" * 20, "../x", ["daily"]):
        with pytest.raises(ValueError):
            tasks.start(req | {"dataset": bad})
    for bad in ("../x", None, ["daily"], "csv-short"):
        with pytest.raises(ValueError):
            tasks.start(req | {"dataset": bad, "action": "clear", "confirmAction": "clear"})
    assert not tasks.job
    assert not list((market.STATE / "daily-replicas").glob("*"))


def test_selected_status_http_only_reads_dates_and_rejects_ambiguous_queries(fixture, monkeypatch):
    source()
    key = saved_market()["id"]
    tasks = market_tasks.MarketTasks()
    monkeypatch.setattr(server, "MARKET_TASKS", tasks)
    files = np.lib.npyio.NpzFile
    read = files.__getitem__
    calls = []

    def calendar_only(data, name):
        calls.append(name)
        return read(data, name)

    monkeypatch.setattr(files, "__getitem__", calendar_only)
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()
        root = f"http://127.0.0.1:{http.server_port}/api/market-sync"
        try:
            for query, expected in (("", "daily"), ("?dataset=demo", "demo"), ("?dataset=" + key, key)):
                with urlopen(root + query, timeout=5) as response:
                    item = json.load(response)
                    assert item["dataset"] == item["source"]["id"] == expected
                    assert response.headers["Cache-Control"] == "no-store"
            for invalid in ("", "../private", "daily&dataset=demo", "demo&dataset="):
                with pytest.raises(HTTPError) as exc:
                    urlopen(root + "?dataset=" + invalid, timeout=5)
                assert exc.value.code == 400
        finally:
            http.shutdown()
            worker.join(timeout=5)
    assert calls == ["dates"]
    base = market.csv_path(key)
    np.savez(base.with_suffix(".npz"), close=np.ones((4, 4)))
    status = tasks.status(key)
    assert status["source"] is None and status["error"]
    assert tasks.status()["source"]["id"] == "daily"


def test_running_job_has_a_dataset_and_protects_only_that_dataset(fixture, monkeypatch):
    node, _ = fixture
    source()
    tasks = market_tasks.MarketTasks()
    monkeypatch.setattr(server, "MARKET_TASKS", tasks)
    a, b = saved_market()["id"], saved_market(2)["id"]
    entered, release = Event(), Event()

    def wait(_, job, stamp, item):
        assert job["dataset"] == a and stamp == market_sync.source_info(a)["stamp"]
        entered.set()
        assert release.wait(timeout=12)

    monkeypatch.setattr(tasks, "_execute", wait)
    req = request_for(node) | {"dataset": a, "stamp": market_sync.source_info(a)["stamp"]}
    job = tasks.start(req)["task"]
    try:
        assert entered.wait(timeout=5)
        assert tasks.status(b)["task"]["dataset"] == a
        with pytest.raises(ValueError, match="任务正在使用"):
            server.post("/api/datasets/remove", {"id": a})
        assert a in {d["id"] for d in server.post("/api/datasets/remove", {"id": b})}
        assert tasks.cancel(job["id"])["dataset"] == a
    finally:
        release.set()
        tasks.close()
    assert tasks.status()["task"] is None
    assert tasks.status(a)["task"]["items"][node["id"]]["state"] == "cancelled"
    market.remove_dataset(a)
    with pytest.raises(ValueError, match="已变化"):
        tasks.start(req)


def test_daily_receipts_from_before_selection_are_accepted_only_for_daily(fixture):
    node, _ = fixture
    source()
    key = market_sync.slot(node)
    blocks = {"close": []}
    legacy = {"blocks": blocks, "version": market_sync._digest(blocks), "checked": 12345, "size": 42,
              "stamp": market_sync.source_info()["stamp"], "derived": True}
    market_sync._publish(key, legacy)
    assert market_sync.confirmed(key, "daily", legacy["version"]) == legacy
    with pytest.raises(ValueError, match="重新同步"):
        market_sync.confirmed(key, "demo", legacy["version"])
    assert market_tasks.MarketTasks().status()["copies"][node["id"]]["state"] == "ready"


@pytest.mark.parametrize("width", [8191, 8192, 8193])
def test_saved_close_only_needs_no_daily_data_and_has_a_clear_size_limit(fixture, width, monkeypatch):
    node, _ = fixture
    raw = b"date,code,close\n2024-03-01,A,10\n2024-03-01,B,3\n2024-03-04,A,11\n2024-03-05,B,6\n"
    key = market.import_csv(raw, "Close")["id"]
    info, arrays, layout = market_sync._source(key)
    assert set(layout) == {"dates", "close", "mask", "returns", "fwd"}
    assert info["size"] == 3 * (8 + 2 * 17) + 2 * 2 * 8
    assert market_sync._rows(arrays, "mask", 0, 3).tolist() == [[True, True], [True, False], [False, True]]
    tasks = market_tasks.MarketTasks()
    assert not tasks.status()["source"]
    assert tasks.status(key)["source"] == info
    path = market.csv_path(key)
    dates = market.calendar_dates(key)
    np.savez(path.with_suffix(".npz"), dates=dates, close=np.ones((3, width), dtype="f"))
    meta = market.dataset_meta(key, "Large", dates, width, ["close", "returns"])
    path.with_suffix(".json").write_text(json.dumps(meta))
    target = {"node": node["id"], "confirmPackage": key}
    payload = {"config": {"dataset": key}, "devices": [target]}
    monkeypatch.setattr(server, "MARKET_TASKS", tasks)

    def submit(obj):
        assert obj == payload and tasks.checks == {(key, node["id"])}
        return "accepted"

    monkeypatch.setattr(server.SCHEDULER, "submit", submit)
    if width == 8191:
        assert tasks.status(key)["source"]["count"] == width
        with pytest.raises(market_check.MarketNotReady):
            server.post("/api/jobs", payload)
    else:
        warning = tasks.status(key)["error"]
        assert f"{width:,}" in warning and "更小的股票池或使用本机 GPU" in warning
        with pytest.raises(market_sync.MarketTooWide, match="8,192"):
            tasks.start({"action": "sync", "confirmAction": "sync", "dataset": key, "targets": [node]})
        with pytest.raises(market_sync.MarketTooWide, match="8,192") as exc:
            server.post("/api/jobs", payload)
        assert str(exc.value) == warning
    target["confirmReplica"] = "existing-replica"
    if width == 8191:
        assert server.post("/api/jobs", payload) == "accepted"
    else:
        with pytest.raises(market_sync.MarketTooWide, match="8,192") as exc:
            server.post("/api/jobs", payload)
        assert str(exc.value) == warning
    with tasks.checking({"config": {"dataset": key}, "devices": [{"ordinal": 0}]}):
        assert not tasks.checks
    assert not tasks.job


def test_single_security_dataset_can_be_synchronized(fixture):
    raw = b"date,code,close\n2024-03-01,A,10\n2024-03-04,A,11\n2024-03-05,A,9\n"
    dataset = market.import_csv(raw, "Single security")
    assert dataset["draft"]
    info, arrays, layout = market_sync._source(dataset["id"])
    assert info["id"] == dataset["id"]
    assert info["count"] == 1
    assert layout["close"] == (3, 8)
    assert arrays["close"].ravel().tolist() == [10, 11, 9]
    assert market_tasks.MarketTasks().status(dataset["id"])["source"] == info


@NATIVE
def test_two_database_copies_and_demo_survive_other_updates_and_clear(fixture):
    node, _ = fixture
    source()
    a = saved_market(provided=True)["id"]
    b = saved_market(2)["id"]
    # Old snapshots without a .bars file must still work, and sync never reads it.
    market.csv_path(b).with_suffix(".bars").unlink()
    tasks = market_tasks.MarketTasks()
    pkg = package_for(node)
    target = request_for(node)["targets"][0] | {"node": node["id"], "ordinal": 0, "uuid": pkg["uuid"]}
    controller = {"index": 0, "uuid": pkg["uuid"]}

    def use(dataset, action):
        stamp = market_sync.source_info(dataset)["stamp"] if action != "clear" else None
        with remote_package.session(pkg) as worker:
            return market_sync.transfer(worker, market_sync.slot(node, dataset), action, stamp, dataset=dataset)

    versions = {}
    for dataset in ("daily", a, b, "demo"):
        result = use(dataset, "sync")
        assert result["size"] == result["uploaded"] > 0
        assert use(dataset, "sync")["uploaded"] == 0
        versions[dataset] = result["version"]
        assert tasks.status(dataset)["copies"][node["id"]]["state"] == "ready"
    assert len(set(versions.values())) == 4

    for dataset in (a, b, "demo"):
        cfg = default_config(dataset) | {"start": "2023-06-02", "end": "2023-08-10", "topK": 2, "axes": [],
                                         "code": "score = cs_rank(returns) - cs_rank(vwap)"}
        payload = target | {"confirmPackage": dataset, "confirmReplica": versions[dataset]}
        with pytest.raises(ValueError, match="版本"):
            jobs._target(cfg, payload | {"confirmReplica": versions["daily"]}, [], controller)
        package = jobs._target(cfg, payload, [], controller)[1]["package"]
        expected = engine.evaluate(cfg, 0)
        actual = engine.evaluate(cfg, 0, package=package)
        _compare(expected, actual)
        assert actual["transfer"]["dailyVersion"] == versions[dataset]
        assert actual["transfer"]["panelUploaded"] == 0
        assert actual["transfer"]["dailyBytes"] > 0
        with pytest.raises(ValueError, match="重新同步"):
            engine.evaluate(cfg | {"dataset": "daily"}, 0, package=package)

    base = market.csv_path(a).with_suffix(".npz")
    with np.load(base, allow_pickle=False) as z:
        panels = dict(z)
    panels["volume"][23, 4] += 1
    np.savez_compressed(base, **panels)
    assert tasks.status(a)["copies"][node["id"]]["state"] == "stale"
    assert 0 < use(a, "sync")["uploaded"] <= 2 * 12 * 8
    use(a, "clear")
    assert tasks.status(a)["copies"] == {}
    for dataset in ("daily", b, "demo"):
        assert use(dataset, "verify")["version"] == versions[dataset]
