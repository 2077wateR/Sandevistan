from contextlib import closing
import gzip
import json
import math

import pytest

from studio import engine, jobs, risk_free, stream_store
from studio.templates import default_config


def test_selects_longest_available_tenor_from_start_day(tmp_path, monkeypatch):
    monkeypatch.setenv("SDV_STUDIO_RISK_FREE", str(tmp_path))
    (tmp_path / "CNY.csv").write_text("date,6M,9M,1Y\n2025-01-02,0.010065,0.010216,0.010693\n")
    (tmp_path / "USD.csv").write_text("date,6M,1Y\n2025-01-02,0.0425,0.041\n")

    assert risk_free.basis("CNY", "2025-01-02", "2025-12-31") == {
        "annualRate": 0.010216, "currency": "CNY", "date": "2025-01-02", "tenor": "9M",
    }
    assert risk_free.basis("USD", "2025-01-03", "2025-12-31") == {
        "annualRate": 0.0425, "currency": "USD", "date": "2025-01-02", "tenor": "6M",
    }
    assert risk_free.basis("USD", "2024-12-31", "2025-12-31")["reason"] == "coverage"
    assert risk_free.basis("USD", "2025-01-10", "2025-12-31")["reason"] == "coverage"
    assert risk_free.basis("CNY", "2025-01-03", "2025-12-31")["reason"] == "coverage"


def test_selects_explicit_curve_independent_of_market(tmp_path, monkeypatch):
    monkeypatch.setenv("SDV_STUDIO_RISK_FREE", str(tmp_path))
    (tmp_path / "CNY.csv").write_text("date,1M\n2025-01-02,0.01\n")
    (tmp_path / "USD.csv").write_text("date,1M\n2025-01-02,0.04\n")
    source = {"id": "daily", "group": "CN"}
    dates = ("2025-01-02", "2025-12-31")

    zero = {"annualRate": 0, "reason": "zero"}
    assert risk_free.select_basis({}, source, *dates) == zero
    assert risk_free.select_basis({"riskFreeCurve": "zero"}, source, *dates) == zero
    assert risk_free.select_basis({"riskFreeCurve": "auto"}, source, *dates) == zero
    assert risk_free.select_basis({"riskFreeCurve": "USD"}, source, *dates)["annualRate"] == 0.04
    assert risk_free.select_basis({"riskFreeCurve": "CNY"}, source | {"group": "US"}, *dates)["annualRate"] == 0.01


def test_imports_custom_curves_and_uses_only_available_quotes(tmp_path, monkeypatch):
    monkeypatch.setenv("SDV_STUDIO_RISK_FREE", str(tmp_path))
    payload = b"date,annual_rate\n2025-01-02,0\n2025-02-01,-0.005\n2025-04-01,0.02\n"
    curve = risk_free.import_curve(payload, "策略对照.csv")
    assert (curve["name"], curve["start"], curve["end"]) == ("策略对照", "2025-01-02", "2025-04-01")
    assert risk_free.import_curve(payload, "another-name.csv") == curve
    assert risk_free.catalog() == [curve]
    cfg = {"riskFreeCurve": curve["id"]}
    risk_free.require_available(cfg)
    for start, quote, rate in [("2025-01-03", "2025-01-02", 0), ("2025-02-18", "2025-02-01", -0.005)]:
        assert risk_free.select_basis(cfg, {}, start, "2025-12-31") == {
            "annualRate": rate, "curveName": "策略对照", "date": quote,
        }
    for start in ("2025-01-01", "2025-04-02"):
        assert risk_free.select_basis(cfg, {}, start, "2025-12-31") == {
            "annualRate": 0, "curveName": "策略对照", "reason": "coverage",
        }
    with pytest.raises(ValueError, match="缺少所选"):
        risk_free.require_available({"riskFreeCurve": "curve-" + "0" * 24})
    with pytest.raises(ValueError, match="来源无效"):
        engine.validate(default_config("demo") | {"riskFreeCurve": "../CNY.csv"})


@pytest.mark.parametrize("payload", [
    b"date,price\n2025-01-02,102\n",
    b"date,annual_rate\n2025-01-02,NaN\n",
    b"date,annual_rate\n2025-01-02,2%\n",
    b"date,annual_rate\n2025-01-02,0.02\n2025-01-02,0.03\n",
    b"date,annual_rate\n2025-02-01,0.02\n2025-01-02,0.03\n",
])
def test_invalid_import_does_not_publish_curve(tmp_path, monkeypatch, payload):
    monkeypatch.setenv("SDV_STUDIO_RISK_FREE", str(tmp_path))
    with pytest.raises(ValueError, match="格式无效"):
        risk_free.import_curve(payload, "invalid.csv")
    assert risk_free.catalog() == []


@pytest.mark.parametrize("use_curve", [False, True])
def test_saved_report_uses_zero_or_the_selected_curve(tmp_path, monkeypatch, use_curve):
    monkeypatch.setenv("SDV_STUDIO_RISK_FREE", str(tmp_path))
    quotes = b"date,6M,1Y\n2025-01-02,0.0425,0.041\n"
    (tmp_path / "USD.csv").write_bytes(quotes)
    curve = risk_free.import_curve(quotes, "comparison.csv")
    row = {"metrics": {"annual_vol": 0.22, "sharpe": 1.0}, "params": {}}
    result = {
        "source": {"id": "csv-" + "0" * 20, "group": "US"},
        "baseDate": "2025-01-02", "dates": ["2025-01-03", "2025-12-31"],
        "rows": [row], "config": {"riskFreeCurve": curve["id"]} if use_curve else {},
        "device": "CUDA", "seconds": 0.0,
    }

    metadata, body = jobs._prepare_report(result, "id", None, encoded=jobs.encode(result))
    saved = json.loads(gzip.decompress(body))
    expected = 1 - 252 * ((1.0425 ** (1 / 252)) - 1) / 0.22 if use_curve else 1
    assert saved["rows"][0]["metrics"]["sharpe"] == pytest.approx(expected)
    assert metadata["best"]["sharpe"] == pytest.approx(expected)
    assert saved["riskFree"] == (
        {"annualRate": 0.0425, "tenor": "6M", "date": "2025-01-02", "curveName": "comparison"}
        if use_curve else {"annualRate": 0, "reason": "zero"}
    )
    assert not risk_free.apply_report(result)


def test_stream_resume_keeps_rates_frozen_per_window(tmp_path, monkeypatch):
    monkeypatch.setenv("SDV_STUDIO_RISK_FREE", str(tmp_path))
    rate_file = tmp_path / "USD.csv"
    rate_file.write_text("date,6M\n2025-01-02,0.0425\n")
    cfg = default_config("demo") | {
        "start": "2025-01-02", "end": "2025-12-31", "code": "score = close * weight",
        "axes": [{"name": "weight", "values": [0, 1]}],
        "riskFreeCurve": "USD",
    }
    combos = engine.validate(cfg, stream=True).combos
    path = tmp_path / "report.sqlite"
    calendar = {
        "source": {"id": "demo", "name": "CNY fixture", "group": "CN", "count": 12},
        "fingerprint": "a" * 64,
        "baseDate": "2025-01-02", "dates": ["2025-01-03", "2025-12-31"],
        "benchmark": {key: [0.0, 0.0] for key in ("gain", "draw", "daily")},
    }

    def row(i):
        return {
            "id": i, "params": combos[i],
            "metrics": dict.fromkeys(stream_store.FIELDS, 0.0) | {"annual_vol": 0.2, "sharpe": 1.0},
            "curves": {key: [0.0, 0.0] for key in stream_store.CURVES},
            "periods": dict.fromkeys(("2025", "2025-01", "2025-12"), 0.0),
        }

    with closing(stream_store.Store(path, "id", cfg, combos, resume=False)) as store:
        store.register(0, calendar)
        store.append(0, [row(0)])
    rate_file.write_text("date,6M\n2025-01-02,0.099\n")
    assert math.isclose(risk_free.basis("USD", "2025-01-02", "2025-12-31")["annualRate"], 0.099)
    with closing(stream_store.Store(path, "id", cfg, combos, resume=True)) as store:
        store.register(0, calendar)
        store.append(0, [row(1)])
        store.finish({}, 0.0, True)
        result = stream_store.report(store.db)
        assert result["riskFree"]["annualRate"] == 0.0425
        scores = [record["metrics"]["sharpe"] for record in result["rows"]]
        assert scores == pytest.approx([1 - risk_free.annualized_daily_rate(0.0425) / 0.2] * 2)


@pytest.mark.parametrize(("curve", "old_default", "expected"), [
    (None, None, 0),
    ("auto", None, 0),
    (None, "auto", 0.0425),
    (None, "zero", 0),
    ("auto", "zero", 0.0425),
])
def test_stream_resume_keeps_original_selection_for_unregistered_windows(
    tmp_path, monkeypatch, curve, old_default, expected,
):
    monkeypatch.setenv("SDV_STUDIO_RISK_FREE", str(tmp_path))
    (tmp_path / "USD.csv").write_text("date,6M\n2025-01-02,0.0425\n")
    cfg = default_config("demo") | {"start": "2025-01-02", "end": "2025-12-31"}
    if curve:
        cfg["riskFreeCurve"] = curve
    combos = engine.validate(cfg, stream=True).combos
    path = tmp_path / "report.sqlite"
    with closing(stream_store.Store(path, "id", cfg, combos, resume=False)) as store:
        if old_default is not None:
            with store.db:
                del store.info["riskFreeCurve"]
                if old_default == "zero":
                    store.info["defaultRiskFreeCurve"] = "zero"
                store._save_info()
    with closing(stream_store.Store(path, "id", cfg, combos, resume=True)) as store:
        store.register(0, {
            "source": {"id": "demo", "name": "USD fixture", "group": "US", "count": 12},
            "fingerprint": "a" * 64, "baseDate": "2025-01-02", "dates": ["2025-01-03", "2025-12-31"],
            "benchmark": {key: [0.0, 0.0] for key in ("gain", "draw", "daily")},
        })
        assert store.parts[0]["riskFree"]["annualRate"] == expected
