"""V1.5.1 ergonomic API acceptance and audit regressions."""

from dataclasses import fields
import inspect
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

import sandevistan as sdv


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def test_v151_backtest_signature_has_all_annotations():
    signature = inspect.signature(sdv.backtest)
    assert tuple(signature.parameters) == (
        "factor", "fwd_ret", "quantiles", "mode", "top_k", "top_pct", "long_pct", "short_pct",
        "rebalance_every", "tradable_mask", "fee_rate", "annual_periods", "slices", "return_mode",
    )
    assert all(p.annotation is not inspect.Parameter.empty for p in signature.parameters.values())
    assert signature.return_annotation is sdv.BacktestResult


def test_v151_cache_only_loads_without_polars(tmp_path):
    pytest.importorskip("polars")
    source = tmp_path / "daily.csv"
    source.write_text("date,code,close,volume\n2024-03-01,0001,50,3\n2024-03-04,0001,51,4\n", encoding="utf-8")
    low_cache, easy_cache = tmp_path / "low", tmp_path / "easy"
    sdv.load_aligned_panels(source, cache_dir=low_cache)
    sdv.load(source, cache_dir=easy_cache, device="cpu")
    script = """
import importlib.abc
import sys

class BlockPolars(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "polars" or fullname.startswith("polars."):
            raise ModuleNotFoundError(fullname, name=fullname)

sys.meta_path.insert(0, BlockPolars())
import numpy as np
import torch
import sandevistan as sdv
source, low_cache, easy_cache = sys.argv[1:]
mapped = sdv.load_aligned_panels(source, cache_dir=low_cache)
assert isinstance(mapped.inputs["close"], np.memmap)
assert mapped.inputs["close"].dtype == np.float32
loaded = sdv.load(source, cache_dir=easy_cache, device="cpu")
assert loaded.close.dtype == torch.float32 and loaded.close.tolist() == [[50.0], [51.0]]
assert "polars" not in sys.modules
for loader, kwargs in ((sdv.load_aligned_panels, {"cache_dir": low_cache}), (sdv.load, {"cache_dir": easy_cache, "device": "cpu"})):
    try:
        loader(source, fwd_horizon=2, **kwargs)
    except ImportError as error:
        assert "pip install polars" in str(error), error
    else:
        raise AssertionError("uncached load should explain how to install Polars")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(source), str(low_cache), str(easy_cache)],
        cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr


def _market_csv(path, *, intraday=None):
    if intraday is None:
        dates = np.arange("2024-02-01", "2024-02-09", dtype="datetime64[D]")
        timestamps = dates
    else:
        dates = np.arange("2024-02-01", "2024-02-09", dtype="datetime64[D]")
        timestamps = (dates[:, None] + np.timedelta64(9, "h") + np.timedelta64(30, "m")
                      + np.arange(4) * np.timedelta64(intraday, "m")).ravel()
    rng = np.random.default_rng(151)
    close = rng.integers(20, 300, size=(len(timestamps), 6))
    lines = ["date,code,close,volume,vwap" if intraday is None else "date,trade_time,code,close,vol,vwap"]
    for t, timestamp in enumerate(timestamps):
        prefix = str(timestamp) if intraday is None else f"{str(timestamp)[:10]},{timestamp}"
        for asset in range(close.shape[1]):
            vol = 0 if t % 3 == 0 and asset == 2 else t + asset + 1
            lines.append(f"{prefix},{asset:04d},{close[t, asset]},{vol},{close[t, asset] + 0.25}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return timestamps.astype("datetime64[ns]"), close


@CUDA
@pytest.mark.parametrize("minutes,periods", [(None, 252), (1, 60480), (5, 12096), (15, 4032), (60, 1008)])
def test_v151_load_detects_axes_and_uploads_panels(tmp_path, minutes, periods):
    pytest.importorskip("polars")
    source = tmp_path / "bars.csv"
    dates, close = _market_csv(source, intraday=minutes)
    data = sdv.load(source, fields=("close", "volume", "vwap", "amount"), cache_dir=tmp_path / "cache")

    assert isinstance(data, sdv.MarketData)
    assert data.annual_periods == periods
    np.testing.assert_array_equal(data.dates, dates)
    np.testing.assert_array_equal(data.codes, ["0000", "0001", "0002", "0003", "0004", "0005"])
    assert data["close"] is data.close and data["vwap"] is data.vwap
    assert not hasattr(data, "amount")
    with pytest.raises(KeyError):
        data["amount"]
    for panel in (data.close, data.volume, data.vwap, data.fwd_ret):
        assert panel.is_cuda and panel.is_contiguous() and panel.dtype == torch.float32
    assert data.tradable_mask.is_cuda and data.tradable_mask.is_contiguous() and data.tradable_mask.dtype == torch.bool
    np.testing.assert_array_equal(data.close.cpu(), close)
    np.testing.assert_array_equal(data.vwap.cpu(), close + 0.25)
    assert not data.tradable_mask[0, 2] and data.tradable_mask[1, 2]
    data.annual_periods = 365
    assert data.annual_periods == 365


def test_v151_load_detects_schema_per_file(tmp_path):
    pl = pytest.importorskip("polars")
    first, second = tmp_path / "open.csv", tmp_path / "close.parquet"
    first.write_text("date,datetime,ticker,close,vol\n20240201,2024-02-01 09:30:00,0001,10,5\n", encoding="utf-8")
    pl.DataFrame({
        "date": ["20240201"], "timestamp": ["2024-02-01 09:31:00"], "ticker": ["0001"],
        "close": [11], "volume": [0], "vol": [97],
    }).write_parquet(second)

    data = sdv.load([first, second], code_col="ticker", device="cpu", cache_dir=None)
    np.testing.assert_array_equal(data.dates, np.array(["2024-02-01T09:30", "2024-02-01T09:31"], dtype="datetime64[ns]"))
    np.testing.assert_array_equal(data.codes, ["0001"])
    np.testing.assert_array_equal(data.volume, [[5], [0]])
    np.testing.assert_array_equal(data.tradable_mask, [[True], [False]])


def _assert_backtest_equals(report, manual):
    for label in ("daily_returns", "daily_turnover", "equity_curve", "cum_pnl"):
        torch.testing.assert_close(getattr(report.raw, label), getattr(manual, label), rtol=0, atol=0)
    assert report.metrics is report.raw.summary["all"]
    assert report.raw.summary.keys() == manual.summary.keys()
    for name, expected in manual.summary.items():
        actual = report.raw.summary[name]
        for field in fields(expected):
            torch.testing.assert_close(getattr(actual, field.name), getattr(expected, field.name), rtol=0, atol=0)


@CUDA
def test_v151_quick_backtest_matches_manual_expr_window_and_slices(tmp_path):
    pytest.importorskip("polars")
    source = tmp_path / "minutes.csv"
    _market_csv(source, intraday=1)
    data = sdv.load(source, cache_dir=None)
    signal = -sdv.cs_rank(data.close / sdv.delay(data.close, 2) - 1)
    start, end = "2024-02-03", "2024-02-06"
    requested = {"日期段": ("2024-02-04", "2024-02-05"), "行段": (1, 3), "切片": slice(2, 5)}
    config = dict(mode="top_k", top_pct=0.4, rebalance_every=2, fee_rate=0.002, annual_periods=365)
    report = sdv.quick_backtest(signal, data, start=start, end=end, end_mode="signal", slices=requested,
                                compute_dtype="float64", **config)

    start_idx = np.searchsorted(data.dates, np.datetime64(start))
    stop_idx = np.searchsorted(data.dates, np.datetime64(end) + np.timedelta64(1, "D"))
    full = sdv.compute(signal, config=sdv.CompileConfig(compute_dtype="float64"))
    window = slice(start_idx, stop_idx)
    expected = sdv.backtest(
        full[window], data.fwd_ret[window], tradable_mask=data.tradable_mask[window],
        slices={"前半段": (0, 8), "后半段": (8, 16), "日期段": (4, 12), "行段": (1, 3), "切片": (2, 5)},
        **config,
    )
    assert isinstance(report, sdv.StrategyReport)
    np.testing.assert_array_equal(report.dates, data.dates[window])
    _assert_backtest_equals(report, expected)


@CUDA
def test_quick_backtest_forwards_asymmetric_selection(tmp_path):
    pytest.importorskip("polars")
    source = tmp_path / "days.csv"
    _market_csv(source)
    data = sdv.load(source, cache_dir=None)
    rules = {"mode": "long_short", "long_pct": 0.5, "short_pct": 0.1}
    report = sdv.quick_backtest(data.close, data, split_half=False, **rules)
    expected = sdv.backtest(
        data.close, data.fwd_ret, tradable_mask=data.tradable_mask,
        annual_periods=data.annual_periods, **rules,
    )
    _assert_backtest_equals(report, expected)


@CUDA
@pytest.mark.parametrize("as_expression", [False, True])
def test_v151_quick_backtest_skips_leading_empty_scores(tmp_path, as_expression):
    pytest.importorskip("polars")
    source = tmp_path / "days.csv"
    _market_csv(source)
    data = sdv.load(source, cache_dir=None)
    data.annual_periods = 365
    if as_expression:
        signal = sdv.delay(data.close, 2)
        score = sdv.compute(signal, config=sdv.CompileConfig(compute_dtype="float32"))
    else:
        score = data.close.cpu().numpy().copy()
        score[:2] = np.nan
        signal = score
    report = sdv.quick_backtest(signal, data, mode="long_short", quantiles=3, split_half=False)
    expected = sdv.backtest(score[2:], data.fwd_ret[2:], tradable_mask=data.tradable_mask[2:],
                            mode="long_short", quantiles=3, annual_periods=365)
    np.testing.assert_array_equal(report.dates, data.dates[2:])
    _assert_backtest_equals(report, expected)
    with pytest.raises(ValueError, match="no .*bars|empty"):
        sdv.quick_backtest(signal, data, start="2024-03-01")


@CUDA
@pytest.mark.parametrize("mode", ["top_k", "quantiles"])
def test_v151_strategy_report_print_and_dataframe(tmp_path, capsys, mode):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("polars")
    source = tmp_path / "minutes.csv"
    _market_csv(source, intraday=1)
    data = sdv.load(source, cache_dir=None)
    report = sdv.quick_backtest(data.close, data, mode=mode, top_k=2, quantiles=4)
    report.show(digits=3)
    printed = capsys.readouterr().out
    for label in ("夏普", "最大回撤", "期末净值", "前半段", "后半段"):
        assert label in printed

    frame = report.to_dataframe()
    assert list(frame.columns) == ["net_return", "turnover", "nav", "cum_pnl"]
    if mode == "quantiles":
        assert all(name in printed for name in ("Q01", "Q04", "Q04-Q01"))
        assert frame.index.names == ["date", "portfolio"]
        series = frame.xs("Q04-Q01", level="portfolio")
        expected = report.raw.equity_curve[-1]
    else:
        series, expected = frame, report.raw.equity_curve
    assert isinstance(series.index, pd.DatetimeIndex) and series.index.name == "date"
    np.testing.assert_array_equal(series.index, data.dates)
    np.testing.assert_array_equal(series["nav"], expected.cpu().numpy())
