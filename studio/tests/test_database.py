"""Database exports must reflect actual observations, including gaps and zero volume."""

import gzip
import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from studio import market, server, twelvedata


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(market, "STATE", tmp_path)
    monkeypatch.setattr(market, "DAILY", tmp_path / "no-daily-cache")
    return tmp_path


def test_sparse_observations_are_distinct_from_float32_panel(home):
    raw = b"""date,code,volume,close
2026-01-07,B,3,4.5
2026-01-05,A,11,12.3456789
2026-01-06,B,5,10
2026-01-07,A,0,13
"""
    meta = market.import_csv(raw, "Sparse")
    assert meta["rows"] == 4 and meta["count"] == 2 and meta["days"] == 3
    items = json.loads(gzip.decompress(market.csv_bars(meta["id"])))
    assert [s["code"] for s in items] == ["A", "B"]
    assert items[0]["bars"] == [
        ["2026-01-05", None, None, None, 12.3456789, 11, None],
        ["2026-01-07", None, None, None, 13, 0, None],
    ]
    assert items[1]["bars"][0][0] == "2026-01-06"
    base = market.csv_path(meta["id"])
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as panel:
        assert panel["close"].dtype == np.float32
        assert np.isnan(panel["close"][1, 0]) and panel["volume"][2, 0] == 0
    # Legacy installations did not retain the original symbol list.
    base.with_suffix(".bars").unlink()
    del meta["rows"]
    base.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    assert meta in market.datasets()
    with pytest.raises(FileNotFoundError):
        market.csv_bars(meta["id"])
    restored = market.import_csv(raw, "Sparse")
    assert restored["id"] == meta["id"] and restored["rows"] == 4


def test_register_local_export_is_idempotent_and_preserves_metadata(home):
    names = ["US ETF", "Magnificent Seven", "Asia ETF"]
    metadata = ["code,group,label,exposure,instrument,benchmark,currency"]
    observations = ["date,code,open,high,low,close,volume"]
    for i in range(6):
        metadata.append(f"T{i},{names[i // 2]},标的{i},地区{i},Name{i},Index{i},USD")
        for day in [7, 5, 6]:
            observations.append(f"2026-01-0{day},T{i},10,12,9,11,{100 + i}")
    (home / "instruments.csv").write_text("\n".join(metadata), encoding="utf-8-sig")
    raw = "\n".join(observations).encode()
    (home / "all_16.csv").write_bytes(raw)
    datasets = twelvedata.install(home)
    assert datasets == twelvedata.install(home)
    assert [s["rows"] for s in datasets] == [18, 6, 6, 6]
    assert all(s["provider"] == "Twelve Data" for s in datasets)
    assert len(market.datasets()) == 5  # Four persistent datasets and the in-memory demo.
    assert market.import_csv(raw, "renamed") == datasets[0]
    all_items = json.loads(gzip.decompress(market.csv_bars(datasets[0]["id"])))
    assert all_items[0]["market"] == "地区0" and all_items[0]["label"] == "标的0"
    for group in datasets[1:]:
        items = json.loads(gzip.decompress(market.csv_bars(group["id"])))
        assert items == [s for s in all_items if s["code"] in {i["code"] for i in items}]
    with pytest.raises(ValueError, match="清单"):
        market.import_csv(raw, "mismatch", instruments={})


def test_expanded_export_keeps_late_listings_sparse_in_overlapping_baskets(home):
    groups = ["US ETF"] * 2 + ["Magnificent Seven"] * 2 + ["Asia ETF"] * 4
    metadata = ["code,group,label,exposure,instrument,benchmark,currency,note"]
    prices = ["date,code,close,volume"]
    for i, group in enumerate(groups):
        market_name = "中国 A 股" if i >= 6 else "其他"
        note = "覆盖期较短" if i == 7 else ""
        metadata.append(f"T{i},{group},示例,{market_name},ETF,Benchmark,USD,{note}")
        for day in [5, 6, 7]:
            if i == 7 and day == 5:
                continue
            prices.append(f"2026-01-0{day},T{i},{day},100")
    (home / "instruments.csv").write_text("\n".join(metadata), encoding="utf-8")
    (home / "all_8.csv").write_text("\n".join(prices), encoding="utf-8")
    (home / "all_8_close_usd.csv").write_text("wide table", encoding="utf-8")
    sets = {d["name"]: d for d in twelvedata.install(home)}
    for name, n, count in [("Twelve Data 全集", 8, 23), ("亚洲市场 ETF", 4, 11), ("A 股 ETF", 2, 5)]:
        d = sets[name]
        assert d["rows"] == count and d["count"] == n
        bars = json.loads(gzip.decompress(market.csv_bars(d["id"])))
        assert bars[-1]["code"] == "T7" and bars[-1]["note"] == "覆盖期较短"
        assert bars[-1]["bars"][0][0] == "2026-01-06"
        with np.load(market.csv_path(d["id"]).with_suffix(".npz"), allow_pickle=False) as panel:
            assert np.isnan(panel["close"][0, -1])
    (home / "all_9.csv").write_text("second snapshot", encoding="utf-8")
    with pytest.raises(ValueError, match="恰有一份"):
        twelvedata.install(home)


def test_database_http_and_removal(home):
    raw = b"date,code,close\n2025-01-02,A,5\n2025-01-03,B,9\n2025-01-06,A,7\n"
    meta = market.import_csv(raw, "Test")
    key = meta["id"]
    with server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as http:
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()
        root = f"http://127.0.0.1:{http.server_port}/api/datasets/"
        url = root + key + ".json"
        try:
            with urlopen(url, timeout=5) as response:
                assert response.headers["Cache-Control"] == "no-store"
                assert not response.headers.get("Content-Encoding")
                items = json.load(response)
                assert len(items) == 2
            with urlopen(Request(url, headers={"Accept-Encoding": "gzip"}), timeout=5) as response:
                assert response.headers["Content-Encoding"] == "gzip"
                assert json.loads(gzip.decompress(response.read())) == items
            for request, code in [
                (Request(url, headers={"Sec-Fetch-Site": "cross-site"}), 403),
                (root + "../other.json", 400),
                (root + "csv-" + "0" * 20 + ".json", 404),
            ]:
                with pytest.raises(HTTPError) as error:
                    urlopen(request, timeout=5)
                assert error.value.code == code
            server.post("/api/datasets/remove", {"id": key})
            assert not list((home / "datasets").glob(key + ".*"))
            with pytest.raises(HTTPError) as error:
                urlopen(url, timeout=5)
            assert error.value.code == 404
        finally:
            http.shutdown()
            worker.join(timeout=5)
