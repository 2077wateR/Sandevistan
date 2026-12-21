"""Deletion contracts use disposable files only. No live reports or compute devices."""

import json
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from studio import jobs, market, server


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "STATE", tmp_path)
    monkeypatch.setattr(market, "DAILY", tmp_path / "absent")
    monkeypatch.setattr(jobs, "STATE", tmp_path)
    monkeypatch.setattr(server, "SCHEDULER", jobs.Scheduler())
    return tmp_path


def reports(count=6):
    ids = [f"{i:032x}" for i in range(count)]
    for i, key in enumerate(ids):
        base = jobs.run_path(key)
        base.parent.mkdir(exist_ok=True)
        base.with_suffix(".json").write_text(json.dumps({"id": key, "time": i}))
        base.with_suffix(".gz").write_bytes(b"test report")
    return ids


def test_batch_removes_only_selected_files_and_keeps_single_api(home):
    ids = reports()
    untouched = home / "runs" / "unrelated.txt"
    untouched.write_text("keep")
    remaining = server.post("/api/runs/remove", {"ids": ids[1:]})
    assert [s["id"] for s in remaining] == ids[:1]
    for key in ids[1:]:
        assert not list((home / "runs").glob(key + ".*"))
    assert server.post("/api/runs/remove", {"id": ids[0]}) == []
    assert list((home / "runs").iterdir()) == [untouched]


def test_large_http_selection_and_stale_retry(home):
    ids = reports(1900)
    body = jobs.encode({"ids": ids})
    assert len(body) > 65536
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()
        url = f"http://127.0.0.1:{http.server_port}/api/runs/remove"
        req = Request(url, body, {"X-Studio": "1", "Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=10) as response:
                assert json.load(response) == []
            assert not list((home / "runs").iterdir())
            with pytest.raises(HTTPError) as error:
                urlopen(req, timeout=10)
            assert error.value.code == 404
            assert "刷新" in json.load(error.value)["error"]
        finally:
            http.shutdown()
            worker.join(timeout=5)


@pytest.mark.parametrize("invalid", [None, [], "0" * 32, [None], [[]], ["0" * 32, "../bad"], ["0" * 32] * 2])
def test_invalid_selection_does_not_delete_a_valid_prefix(invalid):
    reports(2)
    with pytest.raises(ValueError):
        server.post("/api/runs/remove", {"ids": invalid})
    assert len(jobs.history()) == 2


def test_ambiguous_selection_and_incomplete_bundle_leave_other_reports_untouched():
    ids = reports(2)
    with pytest.raises(ValueError):
        server.post("/api/runs/remove", {"id": ids[0], "ids": [ids[1]]})
    jobs.run_path(ids[1]).with_suffix(".gz").unlink()
    with pytest.raises(FileNotFoundError):
        server.post("/api/runs/remove", {"ids": ids})
    assert [r["id"] for r in jobs.history()] == ids[:1]
    assert jobs.run_path(ids[1]).with_suffix(".json").is_file()


def test_legacy_dataset_without_detail_cache_can_be_deleted(home):
    rows = b"date,code,close\n2024-01-02,A,1\n2024-01-03,A,2\n2024-01-04,B,3\n"
    key = market.import_csv(rows, "Legacy")["id"]
    market.csv_path(key).with_suffix(".bars").unlink()
    server.post("/api/datasets/remove", {"id": key})
    assert not list((home / "datasets").iterdir())


def test_missing_or_locked_report_does_not_partially_delete_selection(home, monkeypatch):
    ids = reports(3)
    before = {p: p.read_bytes() for p in (home / "runs").iterdir()}
    with pytest.raises(FileNotFoundError):
        server.post("/api/runs/remove", {"ids": [*ids, "a" * 32]})
    original = Path.replace

    def locked(path, target):
        if path == jobs.run_path(ids[1]).with_suffix(".gz"):
            raise PermissionError("busy")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", locked)
    with pytest.raises(PermissionError):
        server.post("/api/runs/remove", {"ids": ids})
    assert {p: p.read_bytes() for p in (home / "runs").iterdir()} == before


@pytest.mark.parametrize("kind", ["backtest", "mining"])
def test_delete_preserves_sibling_versions_reports_and_busy_dataset(home, kind):
    rows = b"date,code,close\n2024-01-02,A,1\n2024-01-03,A,2\n2024-01-04,B,3\n"
    first = market.import_csv(rows, "Prices")["id"]
    second = market.import_csv(rows + b"2024-01-04,C,4\n", "Prices")["id"]
    reports(1)
    server.SCHEDULER.jobs["active"] = {"kind": kind, "dataset": first}
    server.SCHEDULER.active = "active"
    for key in ("daily", "demo", "../prices", first):
        with pytest.raises(ValueError):
            server.post("/api/datasets/remove", {"id": key})
    assert [d["id"] for d in server.post("/api/datasets/remove", {"id": second})] == ["demo", first]
    assert not list((home / "datasets").glob(second + ".*"))
    assert market.csv_bars(first)
    server.SCHEDULER.active = None
    assert [d["id"] for d in server.post("/api/datasets/remove", {"id": first})] == ["demo"]
    assert len(jobs.history()) == 1
