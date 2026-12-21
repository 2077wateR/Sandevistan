"""Regression tests for forward labels, trading clocks and grid publication."""

from datetime import datetime, timezone

import numpy as np
import pytest
import torch

import sandevistan as sdv
from sandevistan import cluster
from sandevistan.easy import _infer_annual_periods


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def prices(path, panel):
    pytest.importorskip("polars")
    with path.open("w", encoding="utf-8") as out:
        out.write("date,code,open,close,volume\n")
        for i, row in enumerate(panel):
            for j, price in enumerate(row):
                day = np.datetime64("2025-01-01") + np.timedelta64(i, "D")
                out.write(f"{day},{j},{price},{price},1\n")
    return path


@CUDA
@pytest.mark.parametrize("method", ["ic", "icir", "max_icir"])
@pytest.mark.parametrize("mode,horizon", [("close_to_close", 2), ("next_open_to_open", 1), ("next_open_to_open", 3)])
def test_unsettled_labels_cannot_change_past_scores(tmp_path, method, mode, horizon):
    delay = horizon + int(mode == "next_open_to_open")
    scores = torch.tensor([[1., 2., 3., 4.]] * 13, device="cuda")
    rng = np.random.default_rng(613)
    values = rng.integers(90, 130, scores.shape)
    results = []
    for row in ([50, 100, 150, 200], [200, 150, 100, 50]):
        values[11] = row
        path = prices(tmp_path / "prices.csv", values)
        data = sdv.load(path, fwd_horizon=horizon, price_mode=mode, cache_dir=tmp_path / "cache")
        options = dict(method=method, win=4)
        with pytest.raises(ValueError, match=f"at least {delay}"):
            sdv.combine_factors([scores], data.fwd_ret, lag=delay - 1, **options)
        actual = sdv.combine_factors([scores], data.fwd_ret, **options)
        expected = sdv.combine_factors([scores], data.fwd_ret.clone(), lag=delay, **options)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        assert actual[:11].isfinite().any()
        results.append(actual)
    torch.testing.assert_close(results[0][:11], results[1][:11], rtol=0, atol=0, equal_nan=True)


@CUDA
def test_overlapping_returns_and_correct_nonoverlapping_mode(tmp_path):
    path = prices(tmp_path / "bars.csv", [[100], [110], [121], [133.1], [146.41]])
    data = sdv.load(path, cache_dir=None, fwd_horizon=2)
    for kwargs in ({}, {"rebalance_every": 2}, {"rebalance_every": 3, "return_mode": "rebalance"}):
        with pytest.raises(ValueError, match="fwd_horizon"):
            sdv.quick_backtest(data.close, data, **kwargs)
    with pytest.raises(ValueError, match="fwd_horizon"):
        sdv.grid_search(sdv.ema(data.close, sdv.param("p")), {"p": [1, 2]}, data.fwd_ret, metrics=("top_k",))
    with pytest.raises(ValueError, match="fwd_horizon"):
        sdv.backtest(data.close, data.fwd_ret)
    result = sdv.quick_backtest(data.close, data, fee_rate=0., top_k=1, rebalance_every=2, return_mode="rebalance")
    assert result.raw.equity_curve[-1].item() == pytest.approx(1.4641)


@CUDA
@pytest.mark.parametrize("mode", ["close_to_close", "next_open_to_open"])
def test_end_date_settlement_matches_prefiltered_labels_without_mutation(tmp_path, mode):
    path = prices(tmp_path / "bars.csv", [[100], [100], [100], [200], [400]])
    end = "2025-01-03"
    data = sdv.load(path, cache_dir=None, price_mode=mode)
    original = data.fwd_ret.clone()
    truncated = sdv.load(path, cache_dir=None, price_mode=mode, end_date=end)
    options = dict(end=end, fee_rate=0., top_k=1)
    actual = sdv.quick_backtest(data.close, data, **options)
    before = sdv.quick_backtest(truncated.close, truncated, **options)
    legacy = sdv.quick_backtest(data.close, data, end_mode="signal", **options)
    assert legacy.raw.equity_curve[-1].item() > 1.
    torch.testing.assert_close(actual.raw.equity_curve, before.raw.equity_curve)
    torch.testing.assert_close(original, data.fwd_ret, equal_nan=True)
    assert actual.raw.equity_curve[-1].item() == 1.


@CUDA
@pytest.mark.parametrize("name", ["all", "前半段", "后半段"])
def test_reserved_strategy_windows(tmp_path, name):
    data = sdv.load(prices(tmp_path / "bars.csv", [[1], [2], [3]]), cache_dir=None)
    with pytest.raises(ValueError, match="reserved"):
        sdv.quick_backtest(data.close, data, slices={name: (1, 2)})
    if name == "all":
        with pytest.raises(ValueError, match="reserved"):
            sdv.backtest(data.close, data.fwd_ret, slices={name: (1, 2)})


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
@pytest.mark.parametrize("filename", ["bars", "20250401", "2025-04-03"])
@pytest.mark.parametrize("freq", [None, "1d", "5m"])
def test_row_dates_take_precedence_over_filename(tmp_path, suffix, filename, freq):
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame({"date": ["2025-04-01 14:59:00", "2025-04-02 14:59:00"],
                          "code": ["A", "A"], "close": [100., 500.], "volume": [1, 2]})
    source = tmp_path / (filename + suffix)
    (frame.write_csv if suffix == ".csv" else frame.write_parquet)(source)
    panels = sdv.load_aligned_panels(source, freq=freq, end_date="2025-04-01")
    np.testing.assert_array_equal(panels.inputs["close"], [[100.]])
    np.testing.assert_array_equal(panels.inputs["volume"], [[1.]])
    if freq:
        both = sdv.load_aligned_panels(source, freq=freq)
        np.testing.assert_array_equal(both.inputs["close"], [[100.], [500.]])


def test_mispartitioned_days_are_deduplicated_together(tmp_path):
    pytest.importorskip("polars")
    for name, price in [("20250101", 10), ("20250102", 30)]:
        (tmp_path / f"{name}.csv").write_text(
            f"date,code,close,volume\n2025-01-01 09:31:00,A,{price},1\n", encoding="utf-8",
        )
    panels = sdv.load_aligned_panels(tmp_path, freq="1d")
    np.testing.assert_array_equal(panels.inputs["close"], [[30.]])
    np.testing.assert_array_equal(panels.inputs["volume"], [[1.]])


@pytest.mark.parametrize("zone", ["", "+08:00", "UTC"])
@pytest.mark.parametrize("named", [True, False])
def test_shanghai_sessions_keep_auction_and_exclude_out_of_session_ticks(tmp_path, zone, named):
    pl = pytest.importorskip("polars")
    times = ["09:01", "09:25", "09:31", "11:30", "11:31", "12:45", "13:00", "14:59", "15:00", "15:20"]
    local = ["2025-04-01T" + t + ":00" for t in times]
    if zone == "UTC":
        values = [datetime.fromisoformat(t + "+08:00").astimezone(timezone.utc) for t in local]
    else:
        values = [t + zone for t in local]
    data = pl.DataFrame({"date": values, "code": ["X"] * len(times), "volume": [1] * len(times),
                         "close": list(range(len(times)))})
    path = tmp_path / ("20250401.parquet" if named else "prices.parquet")
    data.write_parquet(path)
    panels = sdv.load_aligned_panels(path, freq="5m", session="cn_a",
                                     start_date="2025-04-01T09:00:00+08:00", end_date="2025-04-01T07:30:00Z")
    np.testing.assert_array_equal(panels.inputs["volume"].ravel(), [2, 1, 1, 2])
    np.testing.assert_array_equal(panels.inputs["close"].ravel(), [2, 3, 6, 8])
    np.testing.assert_array_equal(panels.dates, np.array(["2025-04-01T" + t for t in
                                                          ["09:35", "11:30", "13:05", "15:00"]], "datetime64[ns]"))


@pytest.mark.parametrize("unit", ["D", "s", "ms", "us", "ns"])
def test_annualization_uses_timestamp_units(unit):
    days = np.arange("2025-01-01", "2025-01-05", dtype="datetime64[D]")
    assert _infer_annual_periods(days.astype(f"datetime64[{unit}]")) == 252
    with pytest.raises(ValueError, match="strictly increasing"):
        _infer_annual_periods(days[::-1])


def test_compact_export_cannot_create_stale_pair(tmp_path):
    path, side, staging = [tmp_path / f"{name}.npy" for name in ("out", "out.fields", "next")]
    for i, file in enumerate((path, side, staging)):
        np.save(file, [i])
    with pytest.raises(FileExistsError, match="stale"):
        cluster._publish_summaries(staging, path, None, None)
    for i, file in enumerate((path, side, staging)):
        np.testing.assert_array_equal(np.load(file), [i])


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "uint64", "int32"])
def test_unsigned_period_axes(dtype):
    expr = sdv.ema(torch.ones((5, 3)), sdv.param("p"))
    assert sdv.infer_lookback(expr, {"p": np.array([2, 3], dtype)}) == 2
    with pytest.raises(ValueError, match="positive"):
        sdv.infer_lookback(expr, {"p": np.array([2, 0], dtype)})
    if dtype == "uint64":
        with pytest.raises(ValueError, match="positive"):
            sdv.infer_lookback(expr, {"p": np.array([2**63], dtype)})


@CUDA
def test_ray_grid_and_factors_inherit_annualization_unless_configured(tmp_path):
    ray = pytest.importorskip("ray")
    rng = np.random.default_rng(261212)
    x = rng.uniform(50, 80, (48, 64)).astype("f")
    returns = (0.001 * (x - 65) + rng.normal(0., .04, x.shape)).astype("f")
    source = {"inputs": {"close": x}, "fwd_ret": returns, "annual_periods": 12096}

    def build(data):
        return sdv.ema(data.close, sdv.param("period"))

    options = dict(metrics=("long_short",), warmup_bars=4, num_gpus=1, shared_dir=tmp_path)
    ray.init(address="local", num_cpus=2, include_dashboard=False, _node_ip_address="127.0.0.1")
    try:
        base = sdv.cluster_grid_search(build, {"period": [2, 3]}, source, **options)
        explicit = sdv.cluster_grid_search(build, {"period": [2, 3]}, source, **options,
                                           portfolio_config=sdv.PortfolioConfig(annual_periods=252))
        named = sdv.cluster_eval_factors({"p2": lambda d: sdv.ema(d.close, 2),
                                          "p3": lambda d: sdv.ema(d.close, 3)}, source, **options)
        np.testing.assert_allclose(base.sharpe, explicit.sharpe * np.sqrt(48), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(named.sharpe, base.sharpe, rtol=1e-12, atol=1e-12)
    finally:
        ray.shutdown()


def test_label_metadata_survives_weights_only_roundtrip(tmp_path):
    path = prices(tmp_path / "bars.csv", [[100], [103], [150], [200]])
    data = sdv.load(path, device="cpu", cache_dir=None, price_mode="next_open_to_open", fwd_horizon=2)
    torch.save(data.fwd_ret, tmp_path / "labels.pt")
    restored = torch.load(tmp_path / "labels.pt", weights_only=True)
    with pytest.raises(ValueError, match="at least 3"):
        sdv.combine_factors([data.close], restored, lag=2)


def test_file_source_inherits_and_overrides_annualization(tmp_path):
    path = prices(tmp_path / "bars.csv", [[100], [103], [150], [200]])
    source = {"sources": path, "freq": "5m", "cache_dir": tmp_path / "cache", "fwd_horizon": 2}
    manifest = cluster._source_manifest(source, None, tmp_path, None)
    assert manifest.annual_periods == 12096 and manifest.label.horizon == 2
    explicit = cluster._source_manifest(source, {"annual_periods": 365}, tmp_path, None)
    assert explicit.annual_periods == 365
