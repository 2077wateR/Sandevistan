"""The library groups listings, preserves pinned datasets and ignores drafts."""

import json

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
