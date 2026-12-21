"""Acceptance tests for multi-source loading and GPU portfolio evaluation."""

from collections.abc import Mapping
from dataclasses import fields
from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys
from typing import Literal, get_type_hints

import numpy as np
import pandas as pd
import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan import _backtest_triton


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


@_CUDA
@pytest.mark.parametrize("metric,mode", [("portfolio", "long_short"), ("top_k", "top_k")])
def test_grid_portfolios_match_standalone_after_warmup(metric, mode):
    rng = torch.Generator(device="cuda").manual_seed(1505)
    prices = torch.randn((61, 127), generator=rng, device="cuda")
    returns = torch.randn(prices.shape, generator=rng, device="cuda") * 0.015
    mask = np.ones(prices.shape, dtype=bool)
    mask[9:21, ::9] = False
    mask[26:, 1::11] = False
    periods = {"period": [3, 5, 8, 13]}
    signal = sdv.ema(prices, sdv.param("period")) - sdv.delay(prices, 1)
    portfolio_config = sdv.PortfolioConfig(
        mode="quantiles" if metric == "portfolio" else "top_k",
        top_k=9 if mode == "top_k" else None,
        rebalance_every=5,
        fee_rate=0.003,
        annual_periods=30,
    )
    windows = {"bull": (3, 35), "bear": slice(35, 60)}
    kwargs = dict(metrics=("ic", metric), portfolio_config=portfolio_config,
                  tradable_mask=mask, slices=windows, warmup_bars=4)
    grid = sdv.grid_search(signal, periods, returns, **kwargs)
    fixed = sdv.grid_search(signal, periods, returns, param_chunk_size=1, **kwargs)
    assert grid.chunk_size > 1
    torch.testing.assert_close(grid.daily_ic, fixed.daily_ic, equal_nan=True, rtol=0, atol=0)
    torch.testing.assert_close(grid.portfolio.daily_returns, fixed.portfolio.daily_returns, rtol=0, atol=1e-10)
    torch.testing.assert_close(grid.portfolio.daily_turnover, fixed.portfolio.daily_turnover, rtol=0, atol=1e-10)
    assert grid.portfolio.daily_returns.shape == (4, 61)
    assert torch.count_nonzero(grid.portfolio.daily_turnover[:, :4]).item() == 0
    assert torch.count_nonzero(grid.portfolio.daily_returns[:, :4]).item() == 0

    raw = sdv.compute_grid(signal, periods)
    for index, factor in enumerate(raw):
        single = sdv.backtest(
            factor[4:], returns[4:], mode=mode, top_k=portfolio_config.top_k,
            rebalance_every=5, tradable_mask=mask[4:], annual_periods=30, fee_rate=0.003,
            slices={"bull": (0, 31), "bear": (31, 56)},
        )
        for name in ("daily_returns", "daily_turnover", "equity_curve", "cum_pnl"):
            torch.testing.assert_close(getattr(grid.portfolio, name)[index, 4:], getattr(single, name),
                                       rtol=0, atol=1e-10)
        for name, expected in single.summary.items():
            actual = grid.portfolio.summary[name]
            for field in fields(expected):
                torch.testing.assert_close(getattr(actual, field.name)[index], getattr(expected, field.name),
                                           rtol=0, atol=1e-10)


@_CUDA
def test_grid_portfolio_only_retains_legacy_optional_fields():
    values = torch.linspace(-1, 1, 32, device="cuda").repeat(16, 1)
    signal = sdv.abs(values) + sdv.param("offset")
    grid = sdv.grid_search(signal, {"offset": [0.0, 1.0]}, values,
                           metrics=("portfolio",), warmup_bars=0)
    assert grid.daily_ic is None and grid.daily_rank_ic is None
    assert grid.ic_slices is None and grid.rank_ic_slices is None
    assert grid.portfolio.summary["all"].sharpe.shape == (2,)
    legacy = sdv.grid_search(signal, {"offset": [0.0, 1.0]}, values, warmup_bars=0)
    assert legacy.portfolio is None and legacy.daily_ic.shape == (2, 16)


@_CUDA
def test_top_k_switch_charges_both_sides():
    factor = np.array([[3, 2, 1], [2, 3, 1], [2, 3, 1]], dtype=np.float64)
    fwd_ret = np.array([[0.03, 0.01, 0.01], [0.01, 0.04, 0.01], [0.01, -0.02, 0.01]])
    result = sdv.backtest(factor, fwd_ret, mode="top_k", top_k=1, fee_rate=0.001)

    np.testing.assert_allclose(result.daily_turnover.cpu(), [1.0, 2.0, 0.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(result.daily_returns.cpu(), [0.029, 0.038, -0.02], rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        result.equity_curve.cpu(), [1.029, 1.029 * 1.038, 1.029 * 1.038 * 0.98], rtol=0, atol=1e-15,
    )


@_CUDA
def test_sparse_quantiles_use_extremes_and_stable_ties():
    factor = np.array([
        [3, 3, np.nan, 1, np.inf, -np.inf, 5],
        [np.nan, np.nan, np.nan, np.nan, 4, np.nan, np.nan],
        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
    ])
    fwd_ret = np.array([[0.04, 0.05, 0.06, 0.01, 0.12, 0.14, 0.08]] * 3)
    result = sdv.backtest(factor, fwd_ret, quantiles=5, fee_rate=0)

    expected = [
        [0.01, 0, 0], [0.04, 0, 0], [0.05, 0, 0], [0, 0, 0], [0.08, 0.12, 0], [0.07, 0.12, 0],
    ]
    np.testing.assert_allclose(result.daily_returns.cpu(), expected, rtol=0, atol=1e-15)


@_CUDA
@pytest.mark.parametrize("selection,expected", [({"top_k": 1}, 0.02), ({"top_pct": 0.3}, 0.05), ({}, 0.02)])
def test_top_k_stably_breaks_ties_and_rounds_percentages_up(selection, expected):
    factor = np.array([[2.0, 2.0, 1.0, 0.0, np.nan]])
    fwd_ret = np.array([[0.02, 0.08, 0.1, 0.5, 1.0]])
    result = sdv.backtest(factor, fwd_ret, mode="top_k", fee_rate=0, **selection)

    np.testing.assert_allclose(result.daily_returns.cpu(), [expected], rtol=0, atol=1e-15)


@_CUDA
@pytest.mark.parametrize("return_mode", ["daily", "rebalance"])
def test_rebalance_locks_positions_and_holds_off_cycle(return_mode):
    factor = np.array([[4, 3, 2, 1], [1, 2, 3, 4], [1, 2, 3, 4], [4, 3, 2, 1],
                       [np.nan, np.nan, np.nan, np.nan], [1, 2, 3, 4]])
    fwd_ret = np.array([
        [0.02, 0.04, 0.50, 0.60], [0.08, 0.04, 0.19, 0.20], [np.nan, 0.50, 0.04, 0.08],
        [0.02, 0.11, 0.08, 0.04], [0.05, 0.06, 0.07, 0.08], [0.01, 0.01, 0.01, 0.01],
    ])
    tradable = np.ones_like(factor, dtype=bool)
    tradable[1:3, 0] = False
    result = sdv.backtest(factor, fwd_ret, mode="top_k", top_k=2, rebalance_every=2,
                          tradable_mask=tradable, fee_rate=0.001, return_mode=return_mode)

    realized = [0.029, 0.06, 0.029, 0.04, -0.001, 0]
    if return_mode == "rebalance":
        realized[1::2] = [0, 0, 0]
    np.testing.assert_allclose(result.daily_returns.cpu(), realized, rtol=0, atol=1e-15)
    np.testing.assert_allclose(result.daily_turnover.cpu(), [1, 0, 1, 0, 1, 0], rtol=0, atol=1e-15)


@_CUDA
def test_slice_drawdown_starts_at_one_and_uses_net_compounding():
    factor = np.ones((3, 1))
    fwd_ret = np.array([[0.1], [-0.2], [0.125]])
    result = sdv.backtest(factor, fwd_ret, mode="top_k", fee_rate=0, annual_periods=3,
                          slices={"bull": (0, 1), "bear": slice(1, 3)})

    np.testing.assert_allclose(result.equity_curve.cpu(), [1.1, 0.88, 0.99], rtol=0, atol=1e-14)
    np.testing.assert_allclose(result.cum_pnl.cpu(), [0.1, -0.1, 0.025], rtol=0, atol=1e-14)
    assert result.summary["all"].annual_return.item() == pytest.approx(-0.01)
    assert result.summary["all"].max_drawdown.item() == pytest.approx(0.2)
    assert result.summary["all"].avg_turnover.item() == pytest.approx(1 / 3)
    assert result.summary["all"].win_rate.item() == pytest.approx(2 / 3)
    assert result.summary["bear"].max_drawdown.item() == pytest.approx(0.2)
    assert result.summary["bear"].annual_return.item() == pytest.approx(0.9 ** 1.5 - 1)
    assert result.summary["bear"].calmar.item() == pytest.approx((0.9 ** 1.5 - 1) / 0.2)
    assert result.summary["bull"].annual_vol.item() == 0
    assert result.summary["bull"].sharpe.item() == 0
    assert result.summary["bull"].calmar.item() == 0


@_CUDA
@pytest.mark.parametrize(
    "mode,n_assets,quantiles,every,batched,input_kind,lock,precision,selection",
    [
        ("quantiles", 1, 10, 1, True, "numpy", False, np.float64, {}),
        ("quantiles", 127, 5, 1, True, "cuda", True, np.float64, {}),
        ("quantiles", 1025, 10, 5, False, "cpu", True, np.float64, {}),
        ("quantiles", 4096, 10, 1, False, "cuda", False, np.float32, {}),
        ("long_short", 127, 10, 5, True, "numpy", True, np.float64, {}),
        ("long_short", 4096, 5, 1, False, "cuda", False, np.float64, {}),
        ("top_k", 1025, 5, 5, True, "cpu", True, np.float64, {"top_k": 17}),
        ("top_k", 127, 10, 1, False, "numpy", False, np.float64, {"top_pct": 0.17}),
    ],
    ids=["q10-one", "q5-lock", "q10-hold", "q10-fp32", "spread-lock", "spread-wide", "fixed-k", "pct-k"],
)
def test_gpu_portfolio_matches_numpy(mode, n_assets, quantiles, every, batched, input_kind, lock,
                                     precision, selection):
    from _v15_backtest_reference import backtest_numpy

    n_days = 29
    rng = np.random.default_rng(151 + n_assets)
    factor_shape = (2, n_days, n_assets) if batched else (n_days, n_assets)
    factor = rng.integers(-9, 10, size=factor_shape).astype(precision)
    returns = rng.normal(0, 0.007, size=(n_days, n_assets)).astype(precision)
    factor[..., 2, :] = np.nan
    factor[..., 5, :] = np.inf
    factor[..., 5, 0] = 1
    factor[..., 10, -1] = -np.inf
    returns[5, -1] = np.nan
    returns[10, 0] = np.inf
    returns[-1, :] = np.nan
    tradable = None
    if lock:
        tradable = rng.random(returns.shape) > 0.13
        tradable[5, 0] = True
        tradable[10, :max(1, n_assets // 2)] = False
        tradable[15, :] = False

    options = dict(quantiles=quantiles, mode=mode, rebalance_every=every, fee_rate=0.0013,
                   annual_periods=83, slices={"bull": (0, 13), "bear": slice(13, 29)}, **selection)
    expected = backtest_numpy(factor, returns, tradable_mask=tradable, **options)
    if input_kind == "numpy":
        factor_input, returns_input, tradable_input = factor, returns, tradable
    else:
        # Exercise non-contiguous factor and return inputs on both tensor devices.
        factor_input = torch.from_numpy(np.ascontiguousarray(factor.swapaxes(-1, -2))).transpose(-1, -2)
        returns_input = torch.from_numpy(np.ascontiguousarray(returns.T)).T
        tradable_input = None if tradable is None else torch.from_numpy(tradable)
        factor_input = factor_input.to(input_kind)
        returns_input = returns_input.to(input_kind)
        if tradable_input is not None:
            tradable_input = tradable_input.to(input_kind)
    actual = sdv.backtest(factor_input, returns_input, tradable_mask=tradable_input, **options)

    atol = 1e-10 if precision == np.float64 else 1e-5
    for field in ("equity_curve", "cum_pnl", "daily_returns", "daily_turnover"):
        result = getattr(actual, field)
        assert result.is_cuda
        assert result.shape == getattr(expected, field).shape
        assert result.isfinite().all()
        np.testing.assert_allclose(result.cpu(), getattr(expected, field), rtol=0, atol=atol, err_msg=field)
    assert actual.summary.keys() == expected.summary.keys()
    for name, metrics in expected.summary.items():
        for field in ("annual_return", "annual_vol", "sharpe", "max_drawdown", "calmar", "avg_turnover", "win_rate"):
            result = getattr(actual.summary[name], field)
            assert result.is_cuda
            assert result.shape == getattr(metrics, field).shape
            assert result.isfinite().all()
            np.testing.assert_allclose(
                result.cpu(), getattr(metrics, field), rtol=0, atol=atol, err_msg=f"{name}: {field}",
            )


@_CUDA
def test_long_panel_backtest_bounds_workspace_and_preserves_holdings():
    days, assets, groups = 50_000, 1024, 10
    direction_change = 17_003
    nonzero_days = np.array([0, 127, 128, direction_change - 1, direction_change, direction_change + 1, days - 1])
    ordering = torch.arange(assets, dtype=torch.float32, device="cuda")
    factor = ordering.expand(days, -1).contiguous()
    factor[direction_change:] = ordering.flip(0)
    labels = torch.zeros_like(factor)
    labels[nonzero_days.tolist(), 0] = 0.012
    labels[nonzero_days.tolist(), -1] = -0.008

    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    windows = {"before": (0, direction_change), "after": (direction_change, days)}
    result = sdv.backtest(factor, labels, quantiles=groups, fee_rate=0.001, slices=windows)
    torch.cuda.synchronize()
    scratch_peak = torch.cuda.max_memory_allocated() - resident
    assert scratch_peak < factor.numel() * factor.element_size(), f"peak increment {scratch_peak / 1024**2:.2f} MiB"

    expected_turnover = np.zeros((groups + 1, days))
    expected_turnover[:, 0] = 1.0
    expected_turnover[:, direction_change] = 2.0
    expected_turnover[-1, [0, direction_change]] = [2.0, 4.0]
    gross = np.zeros_like(expected_turnover)
    asc, desc = nonzero_days[nonzero_days < direction_change], nonzero_days[nonzero_days >= direction_change]
    gross[0, asc], gross[-2, asc] = 0.012 / 103, -0.008 / 102
    gross[0, desc], gross[-2, desc] = -0.008 / 103, 0.012 / 102
    gross[-1] = gross[-2] - gross[0]
    expected_daily = gross - 0.001 * expected_turnover

    np.testing.assert_allclose(result.daily_turnover.cpu(), expected_turnover, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result.daily_returns.cpu(), expected_daily, rtol=0, atol=1e-7)
    np.testing.assert_allclose(result.equity_curve.cpu(), np.cumprod(1 + expected_daily, axis=-1), rtol=0, atol=1e-5)
    for name, (start, stop) in windows.items():
        sliced_equity = np.cumprod(1 + expected_daily[:, start:stop], axis=-1)
        peak = np.maximum.accumulate(np.maximum(sliced_equity, 1.0), axis=-1)
        drawdown = np.max(1.0 - sliced_equity / peak, axis=-1)
        np.testing.assert_allclose(result.summary[name].max_drawdown.cpu(), drawdown, rtol=0, atol=1e-7)


def _io_sample():
    return pd.DataFrame(
        [
            ("2026-01-05", "002", 15, 17, 14, 16, 8, 128),
            ("2026-01-02", "001", 9, 11, 8, 10, 8, 80),
            ("2026-01-06", "003", 29, 31, 28, 30, np.inf, 30),
            ("2026-01-06", "001", 13, 15, 12, 14, 0, 0),
            ("2026-01-05", "001", 11, 13, 10, 12, 4, 48),
            ("2026-01-06", "002", 17, 19, 16, 18, np.nan, 0),
            ("2026-01-07", "001", 15, 17, 14, 16, 9, 144),
        ],
        columns=["date", "code", "open", "high", "low", "close", "volume", "amount"],
    )


def _assert_io_close_panels(panels, frame):
    dates = pd.to_datetime(sorted(frame["date"].unique())).to_numpy(dtype="datetime64[ns]")
    codes = sorted(frame["code"].unique())
    np.testing.assert_array_equal(panels.dates, dates)
    np.testing.assert_array_equal(panels.codes, codes)
    close = frame.pivot(index="date", columns="code", values="close").astype(np.float32)
    volume = frame.pivot(index="date", columns="code", values="volume").astype(np.float32)
    for field, result in panels.inputs.items():
        expected = frame.pivot(index="date", columns="code", values=field).astype(np.float32)
        assert result.dtype == np.float32 and result.flags.c_contiguous
        np.testing.assert_array_equal(result, expected.to_numpy())
    np.testing.assert_array_equal(panels.fwd_ret, (close.shift(-1) / close - 1).to_numpy())
    np.testing.assert_array_equal(panels.tradable_mask, (np.isfinite(volume) & (volume > 0)).to_numpy())


@pytest.mark.parametrize("source_kind", ["csv", "directory", "glob", "mixed"])
def test_v15_io_aligns_formats_and_missing_rows_with_pandas(tmp_path, source_kind):
    from sandevistan.io import load_aligned_panels

    pl = pytest.importorskip("polars")
    frame = _io_sample()
    if source_kind == "csv":
        source = tmp_path / "all.csv"
        frame.to_csv(source, index=False)
    elif source_kind in {"directory", "glob"}:
        source = tmp_path / "stocks"
        source.mkdir()
        (source / "empty.csv").touch()
        for code, group in frame.groupby("code"):
            group.drop(columns="code").to_csv(source / f"{code}.csv", index=False)
        if source_kind == "glob":
            source = source / "*.csv"
    else:
        csv = tmp_path / "all.csv"
        parquet = tmp_path / "additional.parquet"
        frame.iloc[:3].to_csv(csv, index=False)
        pl.DataFrame(frame.iloc[3:].to_dict("list")).write_parquet(parquet)
        source = [csv, parquet]

    panels = load_aligned_panels(source)
    assert tuple(panels.inputs) == ("open", "high", "low", "close", "volume", "amount")
    _assert_io_close_panels(panels, frame)


def test_v15_io_uses_next_open_horizon_and_keeps_intraday_times(tmp_path):
    from sandevistan.io import load_aligned_panels

    pytest.importorskip("polars")
    source = tmp_path / "intraday.csv"
    source.write_text(
        "date,code,open,close,volume\n"
        "2026-01-02 09:30:00.000000001,A,50,91,1\n"
        "2026-01-02 09:31:00,A,10,91,1\n"
        "2026-01-02 09:32:00,A,20,91,0\n"
        "2026-01-02 09:33:00,A,30,91,1\n"
        "2026-01-03 09:30:00,A,150,91,1\n",
        encoding="utf-8",
    )

    result = load_aligned_panels(
        source, fields=("close",), start_date="2026-01-02", end_date="2026-01-02",
        fwd_horizon=2, price_mode="next_open_to_open",
    )
    assert list(result.inputs) == ["close"]
    assert result.dates.dtype == np.dtype("datetime64[ns]")
    assert result.dates[0] == np.datetime64("2026-01-02T09:30:00.000000001", "ns")
    np.testing.assert_array_equal(result.fwd_ret[:, 0], np.array([2, np.nan, np.nan, np.nan], dtype=np.float32))
    np.testing.assert_array_equal(result.tradable_mask[:, 0], [True, True, False, True])

    result = load_aligned_panels(source, end_date="2026-01-02 09:31:00")
    assert len(result.dates) == 2
    assert result.dates[-1] == np.datetime64("2026-01-02T09:31:00", "ns")


def test_v15_io_maps_minute_columns_per_source_before_projection(tmp_path):
    pl = pytest.importorskip("polars")
    folder = tmp_path / "mixed"
    (folder / "2026").mkdir(parents=True)
    csv, parquet = folder / "first.csv", folder / "2026" / "second.parquet"
    csv.write_text(
        "date,trade_time,code,ticker,close,vol\n"
        "20260102,2026-01-02 09:29:00,WRONG,0007.X,5,2\n"
        "20260102,2026-01-02 09:30:00,WRONG,0007.X,10,2\n",
        encoding="utf-8",
    )
    pl.DataFrame({
        "date": ["20260102", "20260102"], "trade_time": ["2026-01-02 09:31:00", "2026-01-02 09:32:00"],
        "code": ["WRONG", "WRONG"], "ticker": ["0007.X", "0007.X"], "close": [20, 30], "qty": [0, 3],
    }).with_columns(pl.col("trade_time").str.to_datetime()).write_parquet(parquet)

    archive = tmp_path / "archive.parquet"
    panels = sdv.load_aligned_panels(
        folder, date_col="trade_time", code_col="security", code_normalize=(r"\.X$", ""),
        column_map={"ticker": "security", "vol": "volume", "qty": "volume"}, fields=("close", "volume"),
        start_date="2026-01-02 09:30:00", end_date="2026-01-02 09:31:00", export_parquet=archive,
    )
    np.testing.assert_array_equal(panels.dates, np.array(["2026-01-02T09:30", "2026-01-02T09:31"], dtype="datetime64[ns]"))
    np.testing.assert_array_equal(panels.codes, ["0007"])
    np.testing.assert_array_equal(panels.inputs["close"], [[10], [20]])
    np.testing.assert_array_equal(panels.inputs["volume"], [[2], [0]])
    np.testing.assert_array_equal(panels.fwd_ret, [[1], [np.nan]])
    np.testing.assert_array_equal(panels.tradable_mask, [[True], [False]])
    assert all(field.dtype == np.float32 and field.flags.c_contiguous for field in panels.inputs.values())
    archived = sdv.load_aligned_panels(archive)
    np.testing.assert_array_equal(archived.dates, panels.dates)
    np.testing.assert_array_equal(archived.codes, panels.codes)


def test_v15_io_cache_distinguishes_column_selection_and_mapping(tmp_path):
    pytest.importorskip("polars")
    source, cache = tmp_path / "bars.csv", tmp_path / "cache"
    source.write_text(
        "date,trade_time,code,symbol,close,vol,qty\n"
        "20260102,2026-01-02 09:30:00,A,0007,10,3,0\n"
        "20260103,2026-01-03 09:30:00,A,0007,20,0,4\n",
        encoding="utf-8",
    )
    base = dict(date_col="date", code_col="code", column_map={"vol": "volume"}, cache_dir=cache)
    expected = sdv.load_aligned_panels(source, **base)
    cached = sdv.load_aligned_panels(source, **base)
    assert isinstance(cached.inputs["volume"], np.memmap)
    np.testing.assert_array_equal(cached.tradable_mask, [[True], [False]])

    alternate_dates = sdv.load_aligned_panels(source, **(base | {"date_col": "trade_time"}))
    np.testing.assert_array_equal(alternate_dates.dates, expected.dates + np.timedelta64(570, "m"))
    alternate_codes = sdv.load_aligned_panels(source, **(base | {"code_col": "symbol"}))
    np.testing.assert_array_equal(alternate_codes.codes, ["0007"])
    alternate_volume = sdv.load_aligned_panels(source, **(base | {"column_map": {"qty": "volume"}}))
    np.testing.assert_array_equal(alternate_volume.tradable_mask, [[False], [True]])
    assert len(list(cache.iterdir())) == 4


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
@pytest.mark.parametrize("source_kind", ["directory", "directory_glob", "recursive_glob"])
def test_v15_io_scans_nested_minute_files_and_skips_empty_files(tmp_path, suffix, source_kind):
    pl = pytest.importorskip("polars")
    root = tmp_path / "minute"
    years = [root / "2020", root / "2021"]
    if source_kind != "directory_glob":
        years[1] /= "nested"
    for day, year in enumerate(years, start=2):
        year.mkdir(parents=True)
        frame = pl.DataFrame({"date": [f"2026-01-0{day} 09:30:00"], "code": ["A"], "close": [day], "volume": [1]})
        path = year / f"bars.{suffix}"
        if suffix == "parquet":
            frame.write_parquet(path)
        else:
            frame.write_csv(path)
    (years[0] / f"empty.{suffix}").touch()
    source = root
    if source_kind == "directory_glob":
        source = root / "202*" / f"*.{suffix}"
    elif source_kind == "recursive_glob":
        source = root / "**" / f"*.{suffix}"
    else:
        (root / "README.txt").write_text("unrelated file", encoding="utf-8")

    panels = sdv.load_aligned_panels(source)
    np.testing.assert_array_equal(panels.inputs["close"], [[2], [3]])
    np.testing.assert_array_equal(panels.tradable_mask, [[True], [True]])


def test_v15_io_rejects_ambiguous_column_renames(tmp_path):
    pytest.importorskip("polars")
    source = tmp_path / "collision.csv"
    source.write_text("date,code,close,vol,volume\n20260102,A,10,2,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="column_map.*volume"):
        sdv.load_aligned_panels(source, column_map={"vol": "volume"})


def test_v15_io_applies_normalization_before_last_row_wins_and_archiving(tmp_path):
    from sandevistan.io import load_aligned_panels

    pl = pytest.importorskip("polars")
    csv = tmp_path / "first.csv"
    csv.write_text(
        "date,code,open,close,volume\n"
        "2026-01-02,001.X,1,2,1\n"
        "2026-01-02,001.X,2,4,3\n"
        "2026-01-03,001.X,3,8,4\n",
        encoding="utf-8",
    )
    parquet = tmp_path / "last.parquet"
    pl.DataFrame({"date": ["2026-01-02"], "code": ["001"], "close": [6], "volume": [9]}).with_columns(
        pl.col("date").str.to_date()
    ).write_parquet(parquet)
    archive = tmp_path / "archive" / "normalized.parquet"
    cache = tmp_path / "cache"

    first = load_aligned_panels(csv, code_normalize=(r"\.X$", ""))
    assert first.inputs["close"][0, 0] == 4
    result = load_aligned_panels([csv, parquet], code_normalize=(r"\.X$", ""), cache_dir=cache)
    np.testing.assert_array_equal(result.codes, ["001"])
    np.testing.assert_array_equal(result.inputs["close"][:, 0], [6, 8])
    np.testing.assert_array_equal(result.inputs["open"][:, 0], [np.nan, 3])

    # The archive request still runs when the numeric panels come from the cache.
    cached = load_aligned_panels([csv, parquet], code_normalize=(r"\.X$", ""), cache_dir=cache, export_parquet=archive)
    assert isinstance(cached.inputs["close"], np.memmap)
    archived = pl.read_parquet(archive).sort("date")
    assert archived["code"].to_list() == ["001", "001"]
    assert archived["close"].to_list() == [6, 8]
    assert archived["close"].dtype == pl.Float32


def test_v15_io_cache_preserves_types_and_invalidates_for_options_and_input_edits(tmp_path):
    from sandevistan.io import load_aligned_panels

    pytest.importorskip("polars")
    source = tmp_path / "all.csv"
    cache = tmp_path / "cache"
    frame = _io_sample()
    frame.to_csv(source, index=False)
    first = load_aligned_panels(source, cache_dir=cache)
    hit = load_aligned_panels(source, cache_dir=cache)
    for cached, fresh in [
        (hit.dates, first.dates), (hit.codes, first.codes), (hit.fwd_ret, first.fwd_ret),
        (hit.tradable_mask, first.tradable_mask),
    ]:
        assert isinstance(cached, np.memmap)
        assert not cached.flags.writeable
        np.testing.assert_array_equal(cached, fresh)
    for key, values in hit.inputs.items():
        assert isinstance(values, np.memmap)
        assert values.flags.c_contiguous and not values.flags.writeable
        np.testing.assert_array_equal(values, first.inputs[key])

    shifted = load_aligned_panels(source, fwd_horizon=2, fields=("high",), cache_dir=cache)
    assert list(shifted.inputs) == ["high"]
    assert shifted.fwd_ret[0, 0] == np.float32(14) / np.float32(10) - np.float32(1)
    frame.loc[1, "close"] = 11
    frame.to_csv(source, index=False)
    rewritten = load_aligned_panels(source, cache_dir=cache)
    assert rewritten.inputs["close"][0, 0] == 11
    assert hit.inputs["close"][0, 0] == 10


def _run_without_polars(code, *paths):
    bootstrap = """
import importlib.abc
import sys

class WithoutPolars(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'polars' or fullname.startswith('polars.'):
            raise ModuleNotFoundError(fullname, name=fullname)

sys.meta_path.insert(0, WithoutPolars())
import sandevistan as sdv
assert 'polars' not in sys.modules
"""
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root), os.environ.get("PYTHONPATH", ""))))
    completed = subprocess.run([sys.executable, "-c", bootstrap + code, *map(str, paths)],
                               cwd=root, env=env, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_v15_io_optional_dependency_stays_lazy():
    _run_without_polars("")


def test_v151_io_cache_hit_does_not_require_polars(tmp_path):
    pytest.importorskip("polars")
    source, cache = tmp_path / "bars.csv", tmp_path / "cache"
    source.write_text("date,code,close,volume\n2026-01-02,0001,10,5\n2026-01-05,0001,20,0\n")
    sdv.load_aligned_panels(source, cache_dir=cache)

    _run_without_polars("""
import numpy as np

source, cache, archive = sys.argv[1:]
panels = sdv.load_aligned_panels(source, cache_dir=cache)
assert isinstance(panels, sdv.AlignedPanels)
assert set(panels.inputs) == {'close', 'volume'}
assert panels.dates.dtype == np.dtype('datetime64[ns]')
assert panels.codes.dtype.kind == 'U'
assert panels.tradable_mask.dtype == np.bool_
assert panels.fwd_ret.dtype == np.float32
assert all(panel.dtype == np.float32 for panel in panels.inputs.values())
for panel in (panels.dates, panels.codes, panels.fwd_ret, panels.tradable_mask, *panels.inputs.values()):
    assert isinstance(panel, np.memmap) and panel.flags.c_contiguous and not panel.flags.writeable
np.testing.assert_array_equal(panels.dates, np.array(['2026-01-02', '2026-01-05'], dtype='datetime64[ns]'))
np.testing.assert_array_equal(panels.codes, ['0001'])
np.testing.assert_array_equal(panels.inputs['close'], [[10], [20]])
np.testing.assert_array_equal(panels.inputs['volume'], [[5], [0]])
np.testing.assert_array_equal(panels.fwd_ret, [[1], [np.nan]])
np.testing.assert_array_equal(panels.tradable_mask, [[True], [False]])
assert 'polars' not in sys.modules

for options in ({'fwd_horizon': 2}, {'export_parquet': archive}):
    try:
        sdv.load_aligned_panels(source, cache_dir=cache, **options)
    except ImportError as exc:
        assert 'pip install polars' in str(exc), exc
    else:
        raise AssertionError(f'Expected a Polars installation hint for {options}')
""", source, cache, tmp_path / "archive.parquet")


def test_v151_backtest_public_type_hints():
    assert get_type_hints(sdv.backtest) == {
        "factor": np.ndarray | torch.Tensor,
        "fwd_ret": np.ndarray | torch.Tensor,
        "quantiles": int,
        "mode": Literal["quantiles", "long_short", "top_k"],
        "top_k": int | None,
        "top_pct": float | None,
        "long_pct": float | None,
        "short_pct": float | None,
        "rebalance_every": int,
        "tradable_mask": np.ndarray | torch.Tensor | None,
        "fee_rate": float,
        "annual_periods": int,
        "slices": Mapping[str, tuple[int, int] | slice] | None,
        "return_mode": Literal["daily", "rebalance"],
        "return": sdv.BacktestResult,
    }


@_CUDA
def test_v151_equity_stays_zero_after_a_total_loss():
    factor = np.repeat(np.array([[[2., 1.]], [[1., 2.]]]), 5, axis=1)
    labels = np.array([[0.25, 0.25], [-1.5, -1.0], [-2.0, 0.5], [0.25, 0.25], [0.5, 0.5]])
    result = sdv.backtest(factor, labels, mode="top_k", top_k=1, fee_rate=0, annual_periods=2,
                          slices={"loss": (1, 4), "after": (3, 5)})

    np.testing.assert_array_equal(result.equity_curve.cpu(), [[1.25, 0, 0, 0, 0]] * 2)
    np.testing.assert_array_equal(result.daily_returns.cpu(), labels.T)
    np.testing.assert_array_equal(result.cum_pnl.cpu(), labels.T.cumsum(axis=1))
    for name in ("all", "loss"):
        np.testing.assert_array_equal(result.summary[name].annual_return.cpu(), [-1, -1])
        np.testing.assert_array_equal(result.summary[name].max_drawdown.cpu(), [1, 1])
    np.testing.assert_allclose(result.summary["after"].annual_return.cpu(), [0.875, 0.875], rtol=0, atol=1e-15)


@_CUDA
def test_v151_wide_masked_quantiles_only_track_long_leg_weights(monkeypatch):
    from _v15_backtest_reference import backtest_numpy

    portfolio = import_module("sandevistan.backtest")
    run_tile = portfolio._wide_masked_tile
    state_groups = []

    def inspect_tile(ranks, counts, fwd_ret, mask, state, *args):
        state_groups.append(state.shape[1])
        return run_tile(ranks, counts, fwd_ret, mask, state, *args)

    monkeypatch.setattr(portfolio, "_wide_masked_tile", inspect_tile)
    rng = np.random.default_rng(151)
    factor = rng.standard_normal((2, 7, 4097))
    labels = rng.standard_normal((7, 4097)) * 0.01
    mask = np.ones(labels.shape, dtype=bool)
    mask[2, ::3] = False
    mask[4] = False
    options = dict(quantiles=5, rebalance_every=2, tradable_mask=mask)
    actual = sdv.backtest(factor, labels, **options)
    expected = backtest_numpy(factor, labels, **options)

    assert state_groups and set(state_groups) == {5}
    np.testing.assert_allclose(actual.daily_returns.cpu(), expected.daily_returns, rtol=0, atol=1e-10)
    np.testing.assert_allclose(actual.daily_turnover.cpu(), expected.daily_turnover, rtol=0, atol=1e-10)


@_CUDA
def test_v15_unchanged_targets_have_exactly_zero_turnover_across_tiles(monkeypatch):
    portfolio = import_module("sandevistan.backtest")
    monkeypatch.setattr(portfolio, "_REBALANCE_TILE_ROWS", 2)
    monkeypatch.setattr(portfolio, "_RANK_TILE_ELEMENTS", 3 * 49 * 2)
    factor = torch.arange(49, dtype=torch.float64, device="cuda").expand(5, 7, -1)
    labels = torch.rand((7, 49), generator=torch.Generator(device="cuda").manual_seed(1),
                        dtype=torch.float64, device="cuda")
    out = sdv.backtest(factor, labels, mode="top_k", top_k=49)
    expected = torch.zeros_like(out.daily_turnover)
    expected[:, 0] = 1
    torch.testing.assert_close(out.daily_turnover, expected, rtol=0, atol=0)


@_CUDA
def test_v15_backtest_reuses_kernels_across_shapes_and_tiles(monkeypatch):
    portfolio = import_module("sandevistan.backtest")
    monkeypatch.setattr(portfolio, "_REBALANCE_TILE_ROWS", 3)
    for kernel in _backtest_triton.KERNELS:
        kernel.device_caches.clear()
    compilations = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **_: compilations.append(fn.name))
    rng = torch.Generator(device="cuda").manual_seed(1)
    for batch, time, width, quantiles, period in ((1, 11, 127, 5, 1), (3, 17, 1025, 10, 5), (2, 13, 4096, 8, 3)):
        factor = torch.randn((batch, time, width), generator=rng, device="cuda")
        returns = torch.randn((time, width), generator=rng, device="cuda") * 0.001
        mask = factor[0] > -0.1
        kwargs = {"quantiles": quantiles, "rebalance_every": period}
        unmasked = sdv.backtest(factor, returns, **kwargs)
        masked = sdv.backtest(factor, returns, tradable_mask=mask, **kwargs)
        equivalent = sdv.backtest(factor, returns, tradable_mask=torch.ones_like(mask), **kwargs)
        assert masked.daily_returns.shape == (batch, quantiles + 1, time)
        torch.testing.assert_close(equivalent.daily_returns, unmasked.daily_returns, rtol=0, atol=1e-14)
        torch.testing.assert_close(equivalent.daily_turnover, unmasked.daily_turnover, rtol=0, atol=1e-14)
    assert sorted(compilations) == sorted(kernel.__name__ for kernel in _backtest_triton.KERNELS)
    for kernel in _backtest_triton.KERNELS:
        binaries = [binary for cache, *_ in kernel.device_caches.values() for binary in cache.values()]
        assert len(binaries) == 1 and binaries[0].n_spills == 0


@_CUDA
def test_v152_wide_masked_triton_kernel_handles_unlimited_widths_without_spills():
    from _v15_backtest_reference import backtest_numpy

    _backtest_triton._wide_masked_portfolio.device_caches.clear()
    rng = np.random.default_rng(15201)
    for width in (5718, 12000):
        factor = rng.standard_normal((2, 9, width))
        factor[:, 2, ::9] = np.nan
        returns = rng.normal(0, 0.01, (9, width))
        returns[4, ::13] = np.nan
        mask = rng.random((9, width)) > 0.15
        mask[3] = False
        for mode, extra in (("quantiles", {}), ("long_short", {}), ("top_k", {"top_k": 50})):
            for return_mode in ("daily", "rebalance"):
                options = dict(mode=mode, quantiles=5, rebalance_every=3, fee_rate=0.001,
                               return_mode=return_mode, **extra)
                actual = sdv.backtest(factor, returns, tradable_mask=mask, **options)
                expected = backtest_numpy(factor, returns, tradable_mask=mask, **options)
                np.testing.assert_allclose(actual.daily_returns.cpu(), expected.daily_returns, rtol=0, atol=1e-12)
                np.testing.assert_allclose(actual.daily_turnover.cpu(), expected.daily_turnover, rtol=0, atol=1e-12)
    binaries = [
        binary for cache, *_ in _backtest_triton._wide_masked_portfolio.device_caches.values()
        for binary in cache.values()
    ]
    assert len(binaries) == 2 and all(binary.n_spills == 0 for binary in binaries)
