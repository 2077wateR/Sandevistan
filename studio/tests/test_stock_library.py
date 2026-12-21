"""Isolated local price files, custom universes and their backtest inputs."""

import gzip
import io
import json
from datetime import date, datetime
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from studio import engine, jobs, market, market_sync, server, stocks
from studio.templates import default_config


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "STATE", tmp_path)
    monkeypatch.setattr(jobs, "STATE", tmp_path)
    monkeypatch.setattr(market, "DAILY", tmp_path / "daily")
    monkeypatch.setattr(server, "SCHEDULER", jobs.Scheduler())
    monkeypatch.setattr(server, "MARKET_TASKS", server.MarketTasks())
    return tmp_path


def sample():
    return (
        "date,code,close,volume,name,market\n"
        + "".join(
            f"2025-02-{i:02},{code},{10 + i}.1234567,{0 if i == 3 else 30},{label},US\n"
            for code, label in [("A", "Apple"), ("B", "Beta")]
            for i in (7, 6, 4, 3, 1)
        )
    ).encode()


def daily():
    root = market.DAILY
    root.mkdir()
    np.save(root / "dates", np.arange("2025-02-01", "2025-02-07", dtype="datetime64[D]"))
    np.save(root / "codes", np.array(["000001.SZ", "600000.SH"]))
    close = np.arange(1, 13, dtype="f").reshape(6, 2)
    close[4, 0] = np.nan
    np.save(root / "close", close)
    np.save(root / "tradable_mask", close != 3)
    np.save(root / "volume", 2 * close)


def bars(ds):
    return json.loads(gzip.decompress(market.csv_bars(ds["id"])))


def mutate(ds=None, **changes):
    obj = {"name": "首选"} if ds is None else {"id": ds["id"], "revision": ds["revision"]}
    return server.post("/api/datasets/save", obj | changes)


def pick(ds, *codes):
    return [{"source": ds, "code": code} for code in codes]


def test_library_includes_individual_stocks_and_snapshots_survive_source_deletion(home):
    daily()
    us = market.import_csv(sample(), "US")
    catalog = stocks.catalog()
    assert not catalog["unavailable"]
    assert {(r["group"], r["code"]) for r in catalog["items"]} == {
        ("CN", "000001.SZ"),
        ("CN", "600000.SH"),
        ("US", "A"),
        ("US", "B"),
    }
    assert next(r for r in catalog["items"] if r["code"] == "A")["label"] == "Apple"
    empty = mutate()
    assert empty["draft"] and empty["count"] == 0 and bars(empty) == []
    assert empty not in market.datasets() and empty in server.bootstrap()["draftDatasets"]
    one = mutate(empty, add=pick("daily", "000001.SZ"))
    assert one["count"] == 1 and one["draft"]
    with pytest.raises(ValueError, match="回测"):
        market.calendar_dates(one["id"])
    both = mutate(one, add=pick(us["id"], "A"))
    assert both["id"] == empty["id"] and both["days"] == 6 and both["rows"] == 10
    assert both in market.datasets() and not both.get("draft")
    first, second = bars(both)
    assert first["code"] == "000001.SZ" and len(first["bars"]) == 5
    assert second["bars"] == bars(us)[0]["bars"]
    assert not any(r["source"] == both["id"] for r in stocks.catalog()["items"])
    saved = market.csv_path(both["id"])
    with np.load(saved.with_suffix(".npz"), allow_pickle=False) as data:
        assert data["dates"].astype(str).tolist() == [f"2025-02-0{i}" for i in (1, 2, 3, 4, 6, 7)]
        assert np.isnan(data["close"][1, 1]) and np.isnan(data["close"][-1, 0])
        assert data["tradable_mask"][:, 0].tolist() == [True, False, True, True, True, False]
        assert data["tradable_mask"][:, 1].tolist() == [True, False, False, True, True, True]
    cfg = default_config(both["id"]) | {
        "code": "score = close",
        "axes": [],
        "topK": 1,
        "start": both["start"],
        "end": both["end"],
    }
    panel = next(market.load_market(cfg, engine.validate(cfg), None))
    assert panel["panels"]["close"].shape == (5, 2)
    assert not panel["panels"]["tradable_mask"][1, 0]
    before, arrays, _layout = market_sync._source(both["id"])
    np.testing.assert_array_equal(market_sync._rows(arrays, "mask", 0, 5), panel["panels"]["tradable_mask"])
    market.remove_dataset(us["id"])
    renamed = mutate(both, name="指数观察")
    assert renamed["name"] == "指数观察" and bars(renamed) == [first, second]
    assert market_sync.source_info(renamed["id"])["stamp"] != before["stamp"]
    back = mutate(renamed, remove=["A"])
    assert back["draft"] and bars(back) == [first]
    again = mutate(back, remove=["000001.SZ"])
    assert again["count"] == 0 and bars(again) == []
    server.post("/api/datasets/remove", {"id": again["id"], "revision": again["revision"]})
    assert not list((home / "datasets").glob(again["id"] + ".*"))
    assert (market.DAILY / "close.npy").exists()


def test_invalid_updates_are_atomic_and_cannot_modify_imports_or_busy_sets(monkeypatch):
    us = market.import_csv(sample(), "US")
    ds = mutate(add=pick(us["id"], "A"))
    snapshots = {p: p.read_bytes() for p in (market.STATE / "datasets").glob("*")}
    for change in [
        {"name": " "},
        {"name": "z" * 49},
        {"name": "bad\nname"},
        {"revision": "stale"},
        {"add": [{"source": "../bad", "code": "A"}]},
        {"add": pick(us["id"], "A")},
        {"add": pick(us["id"], "B", "B")},
        {"remove": ["missing"]},
        {"remove": "A"},
        {"add": pick(us["id"], "B", "X")},
        {"id": us["id"], "remove": ["B"]},
        {"add": [{"source": ds["id"], "code": "A"}]},
        {"id": "daily", "remove": ["A"]},
    ]:
        with pytest.raises(ValueError):
            mutate(ds, **change)
    with pytest.raises(ValueError):
        mutate()
    with pytest.raises(ValueError, match="修改"):
        server.post("/api/datasets/remove", {"id": ds["id"], "revision": "stale"})
    server.SCHEDULER.active = "job"
    server.SCHEDULER.jobs["job"] = {"dataset": ds["id"]}
    with pytest.raises(ValueError, match="任务"):
        mutate(ds, name="新名字")
    server.SCHEDULER.active = None
    server.MARKET_TASKS.job = {"dataset": ds["id"], "running": True}
    with pytest.raises(ValueError, match="任务"):
        mutate(ds, remove=["A"])
    server.MARKET_TASKS.job = None
    assert snapshots == {p: p.read_bytes() for p in (market.STATE / "datasets").glob("*")}


def test_parquet_dates_and_csv_have_equivalent_observations_and_panels():
    pl = pytest.importorskip("polars")
    frame = pl.read_csv(sample(), try_parse_dates=True)
    csv = market.import_csv(sample(), "rows")
    for dates in [pl.Date, pl.Datetime, pl.String]:
        parquet = io.BytesIO()
        frame.with_columns(pl.col("date").cast(dates)).write_parquet(parquet)
        result = market.import_parquet(parquet.getvalue(), "bars")
        assert result["format"] == "parquet" and result["id"] != csv["id"]
        assert result["fields"] == csv["fields"] and bars(result) == bars(csv)
        with (
            np.load(market.csv_path(result["id"]).with_suffix(".npz")) as a,
            np.load(market.csv_path(csv["id"]).with_suffix(".npz")) as b,
        ):
            for field in b.files:
                np.testing.assert_array_equal(a[field], b[field])


def test_reject_bad_parquet_without_writing_datasets(home):
    pl = pytest.importorskip("polars")
    frames = [
        {"date": [date.today()], "code": ["X"]},
        {"date": ["bad"], "code": ["X"], "close": [1]},
        {"date": [datetime(2025, 1, 2, 13)], "code": ["X"], "close": [2]},
        {"date": ["2025-01-01"] * 2, "code": ["X", "X"], "close": [1, 2]},
        *[{"date": ["2025-01-01"], "code": ["X"], "close": [x]} for x in (None, float("inf"), -1, 0, True)],
    ]
    invalid = [b"not parquet", b"PAR1brokenPAR1"]
    for frame in frames:
        buf = io.BytesIO()
        pl.DataFrame(frame).write_parquet(buf)
        invalid.append(buf.getvalue())
    for raw in invalid:
        with pytest.raises(ValueError, match="Parquet"):
            market.import_parquet(raw, "bad")
    assert not list((home / "datasets").glob("*"))


def test_file_api_templates_single_stock_and_errors(home):
    pytest.importorskip("polars")
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()
        root = f"http://127.0.0.1:{http.server_port}/api/"

        def submit(path, content, **headers):
            if not isinstance(content, bytes):
                content = json.dumps(content).encode()
                headers["Content-Type"] = "application/json"
            req = Request(root + path, content, {"X-Studio": "1", **headers})
            with urlopen(req, timeout=10) as res:
                return json.load(res)

        def upload(payload, kind="csv", group="auto"):
            return submit(
                "datasets", payload, **{"X-Filename": "Sample", "X-Format": kind, "X-Market": group}
            )

        try:
            for kind in ("csv", "parquet"):
                with urlopen(root + "datasets/example." + kind, timeout=10) as example:
                    payload = example.read()
                    assert payload.startswith(b"PAR1" if kind == "parquet" else b"date,code,close")
                ds = upload(payload, kind)
                assert ds["format"] == kind and ds["rows"] == 6
            single = upload(b"date,code,close\n2026-01-02,ABC,42\n", group="HK")
            assert single["draft"] and single["count"] == 1
            assert single not in market.datasets()
            with urlopen(root + "stocks", timeout=10) as response:
                symbol = next(i for i in json.load(response)["items"] if i["code"] == "ABC")
                assert symbol["group"] == "HK" and "bars" not in symbol
            choice = pick(single["id"], "ABC")
            assert submit("stocks/detail", choice[0])["bars"][0][4] == 42
            basket = submit("datasets/save", {"name": "small", "add": choice})
            assert bars(basket)[0]["code"] == "ABC"
            for raw, kind in [(b"bad", "unknown"), (b"bad", "parquet"), (b"\xff", "csv")]:
                with pytest.raises(HTTPError) as error:
                    upload(raw, kind)
                assert error.value.code == 400
                assert json.load(error.value)["error"]
            for data in [{"source": "../secret", "code": "ABC"}, {"source": "daily", "code": ""}]:
                with pytest.raises(HTTPError) as error:
                    submit("stocks/detail", data)
                assert error.value.code == 400
        finally:
            http.shutdown()
            worker.join(timeout=10)


def test_snapshot_preserves_private_fields_and_masks_across_mixed_sources():
    rich = market.import_csv(sample(), "US")
    lean = market.import_csv(b"date,code,close\n2025-02-03,00001.HK,11\n", "HK")
    basket = mutate(add=pick(rich["id"], "A") + pick(lean["id"], "00001.HK"))
    assert basket["fields"] == ["close", "returns"]
    with np.load(market.csv_path(basket["id"]).with_suffix(".npz")) as panel:
        assert "volume" not in panel.files
        assert panel["tradable_mask"][1].tolist() == [True, False]
    only_rich = mutate(basket, remove=["00001.HK"])
    assert only_rich["fields"] == ["close", "volume", "returns"]
    assert bars(only_rich)[0]["bars"] == bars(rich)[0]["bars"]


def test_partial_publication_rolls_back_all_three_files(home, monkeypatch):
    from pathlib import Path

    imported = market.import_csv(sample(), "US")
    ds = mutate(add=pick(imported["id"], "A"))
    before = {p: p.read_bytes() for p in (home / "datasets").glob("*")}
    original = Path.replace

    def replace(path, target):
        if path.parent != home / "datasets" and path.suffix == ".bars":
            raise OSError("disk failure")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", replace)
    with pytest.raises(OSError, match="disk failure"):
        mutate(ds, add=pick(imported["id"], "B"))
    assert before == {p: p.read_bytes() for p in (home / "datasets").glob("*")}


def test_unavailable_sources_do_not_hide_healthy_stocks_and_old_files_are_untouched():
    daily()
    (market.DAILY / "codes.npy").unlink()
    healthy = market.import_csv(sample().replace(b"Apple", b'"x]]},{ and {"'), "US")
    broken = market.import_csv(sample(), "missing")
    market.csv_path(broken["id"]).with_suffix(".bars").unlink()
    result = stocks.catalog()
    assert set(result["unavailable"]) == {"daily", broken["id"]}
    assert [r["code"] for r in result["items"]] == ["A", "B"]
    assert result["items"][0]["label"] == "x]]},{ and {"
    assert result["items"][0]["source"] == healthy["id"]
