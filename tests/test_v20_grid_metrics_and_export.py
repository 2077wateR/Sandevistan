"""Grid report, date slices and cluster scalar transport contracts."""

import builtins
import csv
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import sandevistan as sdv
from sandevistan.cluster import ClusterGridResult

METRICS = ("ic", "rank_ic", "top_k")
SLICES = {"训练": ("2024-12-30", "2024-12-31"), "测试": ("2025-01-01", "2025-01-02")}
ROWS = {"训练": slice(0, 8), "测试": (8, 16)}


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _report():
    fields = np.array([[[1, 5], [np.nan, 2]], [[3, 5], [3, .25]], [[np.nan, 4], [1, .5]]])
    return ClusterGridResult(fields[..., :1], ("factor",), (("甲", "乙", "丙"),), 1., 3, 3., [],
                             ("训练", "测试"), ("ic",), field_names=("ic_mean", "ic_win_rate"),
                             field_summary=fields)


@pytest.mark.parametrize("ascending", [True, False])
def test_report_sorting_top_ties_and_nan(tmp_path, ascending):
    result = _report()
    ordered = _read(result.to_csv(tmp_path / "ordered.csv", sort_by="ic_mean", ascending=ascending))
    assert [r["ic_mean"] for r in ordered[-2:]] == ["nan", "nan"]
    assert [r["factor"] for r in ordered if r["ic_mean"] == "3.0"] == ["乙", "乙"]
    for n in (1, 2, 3, 5, 6):
        selected = result.to_csv(tmp_path / "top.csv", sort_by="ic_mean", ascending=ascending, top_n=n)
        assert _read(selected) == ordered[:n]


def test_show_scopes_wide_encoding_and_optional_pandas(tmp_path, capsys, monkeypatch):
    result = _report()
    import_module = builtins.__import__

    def without_pandas(name, *args, **kwargs):
        if name == "pandas":
            raise ModuleNotFoundError("No module named 'pandas'", name="pandas")
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_pandas)
    with pytest.raises(ImportError, match="requires pandas"):
        result.to_dataframe()

    for scope, count in (("all", 6), ("filtered", 3), ("shown", 1)):
        path = result.show(slice_name="测试", fields=("ic_mean",), sort_by="ic_mean", top_n=1,
                           csv_path=tmp_path / "nested" / f"{scope}.csv", csv_scope=scope)
        assert path.is_absolute() and path.read_bytes().startswith(b"\xef\xbb\xbf")
        rows = _read(path)
        assert len(rows) == count
        assert rows[0]["factor"] == "乙"
        if scope != "all":
            assert list(rows[0]) == ["factor", "slice", "ic_mean"]
            assert {row["slice"] for row in rows} == {"测试"}
        assert f"Exported {count} rows" in capsys.readouterr().out

    wide = _read(result.to_csv(tmp_path / "wide.csv", layout="wide", sort_by="测试__ic_mean",
                              fields=("ic_win_rate",), format_values=True))
    assert list(wide[0]) == ["factor", "训练__ic_win_rate", "测试__ic_win_rate"]
    assert wide[0] == {"factor": "乙", "训练__ic_win_rate": "500.00%", "测试__ic_win_rate": "25.00%"}


def test_large_memmap_export_and_legacy_result(tmp_path):
    data = np.lib.format.open_memmap(tmp_path / "grid.npy", mode="w+", dtype=np.float64, shape=(250, 400, 1, 1))
    data[:, :, 0, 0] = np.arange(100_000).reshape(250, 400)
    result = ClusterGridResult(data, ("a", "b"), (range(250), range(400)), 1., 100_000, 100_000., [],
                               ("all",), ("ic",))
    assert np.shares_memory(result.field("ic_mean"), data)
    path = result.to_csv(tmp_path / "grid.csv", chunk_size=137)
    with path.open(encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        assert next(rows) == ["a", "b", "slice", "ic_mean"]
        assert next(rows) == ["0", "0", "all", "0.0"]
        assert sum(1 for _ in rows) == 99_999
    assert _read(result.to_csv(tmp_path / "top.csv", sort_by="ic_mean", top_n=1))[0]["b"] == "399"


def test_invalid_cluster_fields_fail_before_ray(monkeypatch):
    ray = pytest.importorskip("ray")

    def unexpected_start(*args, **kwargs):
        pytest.fail("invalid fields started Ray")

    monkeypatch.setattr(ray, "init", unexpected_start)
    for fields in ((), ("annual_return",), ("unknown",)):
        with pytest.raises(ValueError, match="field"):
            sdv.cluster_grid_search(lambda data: data.close, {"p": [1]}, {}, summary_fields=fields)


@pytest.fixture
def market():
    if not torch.cuda.is_available():
        pytest.skip("Requires physical CUDA")
    rng = np.random.default_rng(55)
    x = rng.normal(size=(16, 32)).astype(np.float32)
    returns = (rng.normal(size=x.shape) / 100).astype(np.float32)
    dates = np.datetime64("2024-12-30T00", "h") + np.arange(16) * np.timedelta64(6, "h")
    return {"inputs": {"close": x}, "fwd_ret": returns, "dates": dates}


def _grid(data):
    return sdv.ema(data.close, sdv.param("period"))


def _factor(data):
    return sdv.ema(data.close, 2)


def _factor_other(data):
    return sdv.ema(data.close, 3)


def _device(source):
    return SimpleNamespace(close=torch.tensor(source["inputs"]["close"], device="cuda"),
                           dates=source["dates"], fwd_ret=torch.tensor(source["fwd_ret"], device="cuda"))


def _options():
    return dict(metrics=METRICS, warmup_bars=3, portfolio_config=sdv.PortfolioConfig(mode="top_k", top_k=3))


def test_local_grid_and_named_factors_date_slices(market, tmp_path):
    data = _device(market)
    vectors = np.array([2, 3])
    result = sdv.grid_search(_grid(data), {"period": vectors}, data.fwd_ret, dates=data.dates,
                             slices=SLICES, **_options())
    factors = {"两期": _factor, "三期": _factor_other}
    named = sdv.eval_factors(factors, data.fwd_ret, data=data, slices=SLICES, **_options())
    integer = sdv.eval_factors(factors, data.fwd_ret, data=data, slices=ROWS, **_options())
    vectors[0] = 8
    np.testing.assert_array_equal(result.param_values[0], [2, 3])
    assert result.slice_names == named.slice_names == tuple(SLICES)
    assert result.field_names == named.field_names and len(result.field_names) == 17
    for name in SLICES:
        for field in result.field_names:
            np.testing.assert_allclose(result.field(field, name), named.field(field, name), rtol=0, atol=1e-12)
            np.testing.assert_array_equal(named.field(field, name), integer.field(field, name))
    np.testing.assert_array_equal(result.field("sharpe", "all"), result.portfolio.summary["all"].sharpe.cpu())
    rows = _read(result.show(top_n=1, csv_path=tmp_path / "local.csv"))
    assert rows[0]["valid_days"] == "5" and rows[1]["valid_days"] == "8"
    for row in rows:
        i = {2: 0, 3: 1}[int(float(row["period"]))]
        for field in result.field_names:
            assert float(row[field]) == result.field(field, row["slice"])[i]
    pd = pytest.importorskip("pandas")
    table = named.to_dataframe(layout="wide", fields=("sharpe",))
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == ["factor", "训练__sharpe", "测试__sharpe"]


def test_dates_validate_and_preserve_empty_slices(market):
    data = _device(market)
    args = (_grid(data), {"period": [2]}, data.fwd_ret)
    with pytest.raises(ValueError, match="require passing dates"):
        sdv.grid_search(*args, slices=SLICES)
    with pytest.raises(ValueError, match="no bars"):
        sdv.grid_search(*args, dates=data.dates, slices={"empty": ("2023-01-01", "2023-01-02")})
    with pytest.raises(ValueError, match="warmup"):
        sdv.grid_search(*args, dates=data.dates, slices={"early": ("2024-12-30", "2024-12-30")},
                        warmup_bars=5)
    with pytest.raises(ValueError, match="ordered"):
        sdv.grid_search(*args, dates=data.dates[::-1], slices=SLICES)
    assert sdv.grid_search(*args, slices={}).slice_names == ()


def test_ray_full_compact_and_custom(market, tmp_path):
    ray = pytest.importorskip("ray")
    ray.init(num_cpus=2, include_dashboard=False)
    try:
        data = _device(market)
        options = _options()
        local = sdv.grid_search(_grid(data), {"period": [2, 3]}, data.fwd_ret,
                                dates=data.dates, slices=SLICES, **options)
        path = tmp_path / "grid.npy"
        source = market.copy()
        np.save(tmp_path / "dates.npy", source["dates"])
        source["dates"] = tmp_path / "dates.npy"
        def build_grid(data):
            return sdv.ema(data.close, sdv.param("period"))

        grid_args = (build_grid, {"period": [2, 3]}, source)
        workers = min(2, torch.cuda.device_count())
        grid = sdv.cluster_grid_search(*grid_args, slices=SLICES, out_memmap_path=path,
                                      num_gpus=workers, **options)
        assert grid.summary.shape == (2, 2, 3)
        assert grid.field_summary.shape == (2, 2, 17)
        np.testing.assert_array_equal(np.load(path), grid.summary)
        np.testing.assert_array_equal(np.load(tmp_path / "grid.fields.npy"), grid.field_summary)
        assert np.shares_memory(grid.calmar, grid.field_summary)
        for name in SLICES:
            for field in local.field_names:
                np.testing.assert_allclose(grid.field(field, name), local.field(field, name), rtol=0, atol=1e-12)

        factors = {"两期": lambda data: sdv.ema(data.close, 2),
                   "三期": lambda data: sdv.ema(data.close, 3)}
        for requested in ("full", ("annual_return", "annual_return", "icir")):
            named = sdv.cluster_eval_factors(factors, source, slices=SLICES, num_gpus=workers,
                                            summary_fields=requested, **options)
            np.testing.assert_array_equal(named.summary, grid.summary)
            expected = grid.field_names if requested == "full" else ("annual_return", "icir")
            assert named.field_names == expected
            for field in expected:
                np.testing.assert_allclose(named.field(field), grid.field(field), rtol=0, atol=1e-12)
        with pytest.raises(KeyError, match="summary_fields"):
            _ = named.sharpe

        compact = sdv.cluster_grid_search(*grid_args, slices=ROWS, num_gpus=workers, summary_fields="compact",
                                         out_memmap_path=tmp_path / "compact.npy", **options)
        np.testing.assert_array_equal(compact.summary, grid.summary)
        assert compact.field_summary is compact.summary
        assert not (tmp_path / "compact.fields.npy").exists()
    finally:
        ray.shutdown()


def test_strategy_show_csv_contains_overall_slices_and_quantiles(tmp_path):
    from sandevistan._strategy_report import StrategyReport
    from sandevistan.backtest import BacktestMetrics, BacktestResult

    net = torch.ones((3, 2), dtype=torch.float64)
    metrics = BacktestMetrics(*(net[:, 0] for _ in range(7)))
    report = StrategyReport(BacktestResult(net, net, net, net, {"all": metrics, "早期": metrics}),
                            np.array([datetime(2024, 1, 1), datetime(2024, 1, 2)]), "quantiles")
    path = report.show(csv_path=tmp_path / "nested" / "strategy.csv")
    rows = _read(path)
    assert [(r["slice"], r["portfolio"]) for r in rows] == [
        ("all", "Q01"), ("all", "Q02"), ("all", "Q02-Q01"),
        ("早期", "Q01"), ("早期", "Q02"), ("早期", "Q02-Q01"),
    ]
    assert rows[0]["annual_return"] == "1.0" and rows[-1]["final_nav"] == ""


def test_parameter_headers_and_repeated_compact_metrics(tmp_path):
    data = np.full((1, 1, 1, 2), .25)
    result = ClusterGridResult(data, ("slice", "all__ic_mean"), (("custom",), ("value",)), 1., 1, 1., [],
                               ("all",), ("ic", "ic"), field_names=("ic_mean", "ic_mean"), field_summary=data)
    assert _read(result.to_csv(tmp_path / "long.csv")) == [
        {"param__slice": "custom", "all__ic_mean": "value", "slice": "all", "ic_mean": "0.25"},
    ]
    assert _read(result.to_csv(tmp_path / "wide.csv", layout="wide")) == [
        {"slice": "custom", "param__all__ic_mean": "value", "all__ic_mean": "0.25"},
    ]


def test_grid_preserves_cuda_parameter_dtype_compatibility(market):
    data = _device(market)
    values = torch.tensor([1., 2.], dtype=torch.float32, device="cuda").to(torch.float8_e4m3fn)
    result = sdv.grid_search(data.close * sdv.param("scale"), {"scale": values}, data.fwd_ret)
    np.testing.assert_array_equal(result.param_values[0], [1., 2.])


def test_factor_integer_slices_do_not_read_data_calendar(market):
    data = _device(market)

    class Inputs:
        close = data.close

        @property
        def dates(self):
            pytest.fail("row slices do not require a calendar")

    result = sdv.eval_factors({"factor": _factor}, data.fwd_ret, data=Inputs(), slices=ROWS)
    assert result.slice_names == tuple(ROWS)


@pytest.mark.parametrize("previous_fields", [True, False])
def test_memmap_pair_publication_rolls_back_when_main_rename_fails(tmp_path, monkeypatch, previous_fields):
    from pathlib import Path

    from sandevistan.cluster import _publish_summaries

    primary = tmp_path / "grid.npy"
    fields = tmp_path / "grid.fields.npy"
    primary.write_bytes(b"old summary")
    if previous_fields:
        fields.write_bytes(b"old fields")
    staged_primary = tmp_path / "next-summary.npy"
    staged_fields = tmp_path / "next-fields.npy"
    staged_primary.write_bytes(b"new summary")
    staged_fields.write_bytes(b"new fields")
    original_replace = Path.replace

    def fail_primary(self, target):
        if target == primary:
            raise PermissionError("main file is busy")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_primary)
    with pytest.raises(PermissionError, match="main file is busy"):
        _publish_summaries(staged_primary, primary, staged_fields, fields)
    assert primary.read_bytes() == b"old summary"
    if previous_fields:
        assert fields.read_bytes() == b"old fields"
    else:
        assert not fields.exists()
