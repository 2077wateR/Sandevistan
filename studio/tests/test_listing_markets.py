"""The library groups listings, preserves pinned datasets and ignores drafts."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import pytest

from studio import market, stocks


@pytest.mark.parametrize(
    "code, region, group",
    [
        ("000001.SZ", "", "CN"),
        ("600000.SH", "", "CN"),
        ("920001.BJ", "", "CN"),
        ("600000.XSHG", "", "CN"),
        ("000001.XSHE", "", "CN"),
        ("920001.XBSE", "", "CN"),
        ("700", "XHKG", "HK"),
        ("0700", "", "HK"),
        ("00700.HK", "", "HK"),
        ("HK:00700", "", "HK"),
        ("BRK.B", "", "US"),
        ("MSFT", "NASDAQ", "US"),
        ("XYZ", "Tokyo", "other"),
    ],
)
def test_listings(code, region, group):
    assert stocks._group({}, {"code": code, "market": region}) == group


def test_provider_market_is_listing_not_fund_exposure():
    etf = {"code": "ASHR", "market": "中国 A 股", "benchmark": "CSI 300"}
    assert stocks._group({"provider": "Twelve Data", "name": "亚洲市场 ETF"}, etf) == "US"
    assert stocks._group({"group": "HK", "provider": "feed"}, etf) == "HK"


def test_catalog_uses_consolidated_feed_without_rewriting_old_bars(monkeypatch, tmp_path):
    monkeypatch.setattr(market, "STATE", tmp_path)
    monkeypatch.setattr(market, "DAILY", tmp_path / "empty")
    old = market.import_csv(
        b"date,code,close\n2026-12-09,A,1\n2026-12-10,A,2\n2026-12-11,A,3\n",
        "old",
        instruments={"A": {}},
    )
    new = market.import_csv(
        b"date,code,close\n2026-12-16,A,4\n2026-12-17,A,5\n2026-12-18,A,6\n2026-12-18,B,7\n",
        "new",
        instruments={"A": {}, "B": {}},
    )
    new.update(asOf="2026-12-19", supersedes=[old["id"]])
    market.csv_path(new["id"]).with_suffix(".json").write_text(json.dumps(new))
    items = stocks.catalog()["items"]
    assert [(s["source"], s["code"], s["end"]) for s in items] == [
        (new["id"], "A", "2026-12-18"),
        (new["id"], "B", "2026-12-18"),
    ]
    assert stocks.detail(old["id"], "A")["bars"][-1][0] == "2026-12-11"
    market.remove_dataset(new["id"])
    assert [s["source"] for s in stocks.catalog()["items"]] == [old["id"]]


def test_library_year_excludes_missing_and_zero_volume_and_requires_full_year():
    dates = np.asarray(
        ["2023-02-27", "2023-02-28", "2023-03-01", "2023-03-08", "2024-02-29"],
        dtype="datetime64[D]",
    )
    close = np.array([
        [90, np.nan, 100],
        [100, np.nan, 100],
        [110, 90, np.nan],
        [120, 110, 130],
        [80, 100, 200],
    ], dtype=float)
    volume = np.array([[1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 0], [1, 1, 0]])
    established, recent, stopped = stocks._years(dates, close, volume)
    assert established["yearChange"] == pytest.approx(-.20)
    assert recent["yearChange"] is None
    assert stopped["yearChange"] is None
    assert established["yearTrend"][:3] == [.75, 1.0, None]
    assert established["yearTrend"][-1] == 0.0
    assert recent["yearTrend"][-1] == .5
    assert stopped["yearTrend"][:2] == [.5, None]
    assert stopped["yearTrend"][-1] is None


def test_library_removals_persist_across_sources_without_modifying_their_data(monkeypatch, tmp_path):
    monkeypatch.setattr(market, "STATE", tmp_path)
    monkeypatch.setattr(market, "DAILY", tmp_path / "empty")
    csv = b"date,code,close\n2025-03-05,AAA,10\n2026-03-05,AAA,11\n2026-03-06,AAA,12\n2026-03-05,BBB,10\n"
    us = market.import_csv(csv, "US", group="US")
    hk = market.import_csv(csv, "HK", group="HK")
    other = market.import_csv(csv.replace(b"12\n", b"13\n"), "Second US", group="US")
    originals = {p: p.read_bytes() for p in (tmp_path / "datasets").iterdir()}

    def pick(source, group, code):
        return {"source": source["id"], "group": group, "code": code}

    usa = pick(us, "US", "AAA")
    usb = pick(us, "US", "BBB")
    with pytest.raises(ValueError):
        stocks.remove({"stocks": [usa, pick(us, "HK", "AAA")]})
    assert len(stocks.catalog()["items"]) == 6
    with ThreadPoolExecutor(2) as threads:
        list(threads.map(lambda p: stocks.remove({"stocks": [p]}), [usa, usb]))
    result = stocks.remove({"stocks": [usa]})  # Retrying a valid request is harmless.
    assert [(s["source"], s["code"]) for s in result["items"]] == [(hk["id"], "AAA"), (hk["id"], "BBB")]
    assert result["excludedCounts"] == {us["id"]: {"US": 2}, other["id"]: {"US": 2}}
    assert stocks.detail(us["id"], "AAA")["bars"][-1][4] == 12
    assert all(p.read_bytes() == data for p, data in originals.items())

    @contextmanager
    def guard(key, check):
        check()
        yield

    with pytest.raises(ValueError, match="刷新"):
        stocks.save({"name": "existing tab", "add": [{"source": us["id"], "code": "AAA"}]}, guard)
