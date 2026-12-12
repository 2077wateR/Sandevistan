"""Acceptance tests for native OHLCV resampling and date pruning."""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import sandevistan as sdv


_OHLCVA = ("open", "high", "low", "close", "volume", "amount")


@pytest.fixture
def polars():
    return pytest.importorskip("polars")


def _minute_prices():
    rows = []
    for day, day_offset in (("2024-01-02", 0), ("2024-01-04", 100)):
        times = pd.date_range(f"{day} 09:30", periods=101, freq="min")
        for code, code_offset in (("A", 0), ("B", 200)):
            for minute, timestamp in enumerate(times):
                if code == "B" and minute % 5 == 4:
                    continue
                price = 100 + day_offset + code_offset + minute
                rows.append((timestamp, code, price, price + 5, price - 5, price + 1,
                             minute % 11, (minute % 11) * price))
    return pd.DataFrame(rows, columns=("date", "code", *_OHLCVA))


def _calendar_reference(records, freq):
    ordered = records.drop_duplicates(["date", "code"], keep="last").sort_values("date")
    ordered = ordered.assign(bucket=ordered["date"].dt.floor(freq))
    market_closes = ordered.groupby("bucket")["date"].max()
    grouped = ordered.groupby(["bucket", "code"])
    resampled = grouped.agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), amount=("amount", "sum"),
    ).reset_index()
    resampled["date"] = resampled["bucket"] if freq == "D" else resampled["bucket"].map(market_closes)
    return {
        field: resampled.pivot(index="date", columns="code", values=field).astype(np.float32)
        for field in _OHLCVA
    }


def _assert_pandas_panels(panels, expected, *, horizon=1):
    close, volume = expected["close"], expected["volume"]
    np.testing.assert_array_equal(panels.dates, close.index.to_numpy(dtype="datetime64[ns]"))
    np.testing.assert_array_equal(panels.codes, close.columns)
    assert tuple(panels.inputs) == _OHLCVA
    for field, table in expected.items():
        assert panels.inputs[field].dtype == np.float32
        np.testing.assert_array_equal(panels.inputs[field], table.to_numpy())
    expected_returns = (close.shift(-horizon) / close - 1).to_numpy()
    np.testing.assert_allclose(panels.fwd_ret, expected_returns, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(panels.tradable_mask, (volume > 0).to_numpy())


@pytest.mark.parametrize("freq, pandas_freq", [
    ("1M", "1min"), ("5m", "5min"), ("15m", "15min"), ("30m", "30min"),
    ("60m", "60min"), ("1H", "1h"), ("120m", "120min"), ("2h", "2h"), ("1D", "D"),
])
@pytest.mark.parametrize("shuffled", [False, True], ids=["ordered", "shuffled"])
def test_calendar_resampling_matches_pandas_per_day_files(tmp_path, polars, freq, pandas_freq, shuffled):
    records = _minute_prices()
    for day, day_rows in records.groupby(records["date"].dt.strftime("%Y%m%d")):
        path = tmp_path / f"{day}.csv"
        if shuffled:
            day_rows = day_rows.sample(frac=1, random_state=23)
        day_rows.to_csv(path, index=False)

    panels = sdv.load_aligned_panels(tmp_path, freq=freq)

    _assert_pandas_panels(panels, _calendar_reference(records, pandas_freq))


@pytest.mark.parametrize("freq, pandas_freq", [("5m", "5min"), ("1d", "D")])
def test_overlapping_sources_keep_last_whole_minute_before_resampling(tmp_path, polars, freq, pandas_freq):
    records = _minute_prices()
    original = tmp_path / "20240102.csv"
    records[records["date"].dt.day == 2].to_csv(original, index=False)
    corrections = tmp_path / "corrections"
    corrections.mkdir()
    replacement = records.iloc[[0, 1, 4]].copy()
    replacement["open"] = replacement["open"] * -1
    replacement["volume"] = 0
    replacement["high"] = np.nan
    replacement["amount"] = 50
    final_revision = replacement.iloc[[0]].copy()
    final_revision["open"] = 42
    final_revision["amount"] = 123
    overlay = pd.concat([replacement, final_revision])
    polars.DataFrame(overlay.to_dict("list")).with_columns(
        polars.col("volume", "amount").cast(polars.Float32),
    ).write_parquet(corrections / "2024-01-02.parquet")
    records[records["date"].dt.day == 4].to_csv(tmp_path / "20240104.csv", index=False)
    sources = [original, tmp_path / "20240104.csv", corrections]

    panels = sdv.load_aligned_panels(sources, freq=freq, fwd_horizon=2)

    expected = _calendar_reference(pd.concat([records, overlay]), pandas_freq)
    _assert_pandas_panels(panels, expected, horizon=2)


@pytest.mark.parametrize("shuffled", [False, True], ids=["ordered", "shuffled"])
def test_one_daily_file_keeps_last_duplicate_after_code_normalization(tmp_path, polars, shuffled):
    source = tmp_path / "20240102.csv"
    rows = [
        "2024-01-02 09:34:00,A.X,45,40,99\n",
        "2024-01-02 09:31:00,A.X,85,75,100\n",
        "2024-01-02 09:33:00,A.X,20,30,3\n",
        "2024-01-02 09:31:00,A.Y,10,15,1\n",
        "2024-01-02 09:34:00,A.Y,42,55,2\n",
    ]
    if not shuffled:
        rows.sort(key=lambda row: row[:19])
    source.write_text("date,code,open,close,volume\n" + "".join(rows), encoding="utf-8")

    panels = sdv.load_aligned_panels(source, freq="1d", code_normalize={"A.X": "A", "A.Y": "A"})

    np.testing.assert_array_equal(panels.codes, ["A"])
    np.testing.assert_array_equal(panels.inputs["open"], [[10]])
    np.testing.assert_array_equal(panels.inputs["close"], [[55]])
    np.testing.assert_array_equal(panels.inputs["volume"], [[6]])


@pytest.mark.parametrize("freq, width, count", [("5m", 5, 48), ("15m", 15, 16), ("30m", 30, 8), ("60m", 60, 4)])
@pytest.mark.parametrize("stem", ["20240102", "minutes"], ids=["per-day", "general"])
def test_cn_a_uses_right_closed_endpoints_and_keeps_auction(tmp_path, polars, stem, freq, width, count):
    morning = pd.date_range("2024-01-02 09:30", "2024-01-02 11:30", freq="min")
    afternoon = pd.date_range("2024-01-02 13:00", "2024-01-02 15:00", freq="min")
    times = morning.insert(0, pd.Timestamp("2024-01-02 09:25")).append(afternoon)
    numbers = np.arange(len(times), dtype=np.float32) + 1
    records = pd.DataFrame({"date": times, "code": "A", "open": numbers, "close": numbers, "volume": 1})
    # The second asset stops at 09:30. Its one bucket shares the market's axis.
    other = records.iloc[[1]].assign(code="B")
    source = tmp_path / f"{stem}.csv"
    pd.concat([records, other]).to_csv(source, index=False)

    panels = sdv.load_aligned_panels(source, freq=freq, session="cn_a")

    morning_closes = morning[width::width]
    afternoon_closes = afternoon[width::width]
    assert len(panels.dates) == count
    np.testing.assert_array_equal(
        panels.dates, morning_closes.append(afternoon_closes).to_numpy(dtype="datetime64[ns]"),
    )
    np.testing.assert_array_equal(panels.inputs["close"][:, 0], records.set_index("date").loc[panels.dates]["close"])
    np.testing.assert_array_equal(panels.inputs["open"][[0, count // 2], 0], [1, len(morning) + 2])
    np.testing.assert_array_equal(panels.inputs["volume"][[0, count // 2], 0], [width + 2, width + 1])
    assert panels.inputs["volume"][0, 1] == 1
    assert np.isnan(panels.inputs["volume"][1:, 1]).all()


@pytest.mark.parametrize("stem", ["20240102", "minutes"], ids=["per-day", "general"])
def test_aggregation_ignores_nonfinite_values_and_accumulates_in_float64(tmp_path, polars, stem):
    source = tmp_path / f"{stem}.parquet"
    large = 2 ** 27
    polars.DataFrame({
        "date": [f"2024-01-02 09:{minute:02d}:00" for minute in (30, 31, 32, 33, 34, 35, 36, 37)],
        "code": ["A"] * 8,
        "open": [np.inf, 10.0, None, 20.0, np.nan, None, np.nan, np.inf],
        "high": [np.inf, 12.0, 30.0, 15.0, None, np.nan, None, np.inf],
        "low": [-np.inf, 8.0, 5.0, 12.0, None, np.nan, None, -np.inf],
        "close": [np.inf, 11.0, 17.0, None, -np.inf, np.nan, None, -np.inf],
        "volume": [float(large), 7.0, -float(large), None, np.nan, None, np.inf, -np.inf],
        "amount": [-np.inf, float(large), 9.0, -float(large), np.nan, np.nan, None, np.inf],
        "weighted": [np.nan, 12.0, 16.0, np.inf, None, None, np.nan, -np.inf],
        "custom": [np.nan, 1.0, 2.0, np.inf, None, None, np.nan, -np.inf],
    }).write_parquet(source)

    panels = sdv.load_aligned_panels(source, freq="5m", fields=(*_OHLCVA, "weighted", "custom"),
                                    agg_map={"weighted": "mean"})

    for field, value in zip(panels.inputs, (10, 30, 5, 17, 7, 9, 14, 2)):
        np.testing.assert_array_equal(panels.inputs[field][:, 0], [value, np.nan])
    np.testing.assert_array_equal(panels.tradable_mask[:, 0], [True, False])
    assert np.isnan(panels.fwd_ret).all()


@pytest.mark.parametrize("name", ["20240102.csv", "20240102.parquet", "market.csv", "market.parquet"])
def test_sum_and_mean_preserve_source_precision_until_after_reduction(tmp_path, polars, name):
    source = tmp_path / name
    frame = polars.DataFrame({
        "date": ["2024-01-02 09:31:00", "2024-01-02 09:32:00"],
        "code": ["A", "A"],
        "close": [10, 11],
        "volume": [16_777_217, 1],
        "amount": [16_777_217, 1],
        "custom": [16_777_217, 1],
    })
    if source.suffix == ".csv":
        frame.write_csv(source)
    else:
        frame.write_parquet(source)

    panels = sdv.load_aligned_panels(source, freq="1d", fields=("volume", "amount", "custom"),
                                    agg_map={"custom": "mean"})

    np.testing.assert_array_equal(panels.inputs["volume"], [[16_777_218]])
    np.testing.assert_array_equal(panels.inputs["amount"], [[16_777_218]])
    np.testing.assert_array_equal(panels.inputs["custom"], [[8_388_609]])


@pytest.mark.parametrize("freq", [None, "1d", "5m"])
def test_pruning_skips_out_of_range_files_before_reading_and_fingerprinting(tmp_path, polars, freq):
    source = tmp_path / "source"
    source.mkdir()
    before, after = source / "20240101.parquet", source / "2024-01-03.parquet"
    for path in (before, after):
        path.write_bytes(b"Not a valid Parquet file")
    (source / "20240102.csv").write_text(
        "date,code,close,volume\n"
        "2024-01-02 09:30:59.999999999,A,10,1\n"
        "2024-01-02 09:31:00.000000000,A,20,2\n"
        "2024-01-02 09:33:00.000000004,A,30,3\n"
        "2024-01-02 09:33:00.000000005,A,40,4\n",
        encoding="utf-8",
    )
    options = dict(date_partitioned=True, start_date="2024-01-02 09:31:00", end_date="2024-01-02 09:33:00.000000004",
                   cache_dir=tmp_path / "cache")
    if freq is not None:
        options["freq"] = freq

    panels = sdv.load_aligned_panels(source, **options)

    expected = {
        None: (["2024-01-02T09:31", "2024-01-02T09:33:00.000000004"], [20, 30], [2, 3]),
        "1d": (["2024-01-02"], [30], [5]),
        "5m": (["2024-01-02T09:33:00.000000004"], [30], [5]),
    }[freq]
    dates, close, volume = expected
    np.testing.assert_array_equal(panels.dates, np.array(dates, dtype="datetime64[ns]"))
    np.testing.assert_array_equal(panels.inputs["close"][:, 0], close)
    np.testing.assert_array_equal(panels.inputs["volume"][:, 0], volume)

    before.write_bytes(b"Changing a pruned source must not cause a cache miss.")
    cached = sdv.load_aligned_panels(source, **options)
    assert isinstance(cached.inputs["close"], np.memmap)
    np.testing.assert_array_equal(cached.inputs["close"], panels.inputs["close"])


@pytest.mark.parametrize("freq", [None, "1d"])
def test_pruning_keeps_non_daily_names_and_uses_row_filter(tmp_path, polars, freq):
    filenames = ["20240102.csv", "000001.SZ.csv", "2024-02-30.csv"]
    for code, name in zip("ABC", filenames):
        rows = f"date,code,close,volume\n2024-01-02 09:31:00,{code},10,2\n"
        if code != "A":
            rows += f"2024-01-03 09:31:00,{code},999,999\n"
        (tmp_path / name).write_text(rows, encoding="utf-8")

    options = {"freq": freq} if freq is not None else {}
    panels = sdv.load_aligned_panels(tmp_path, start_date="2024-01-02", end_date="2024-01-02", **options)

    np.testing.assert_array_equal(panels.codes, ["A", "B", "C"])
    np.testing.assert_array_equal(panels.inputs["close"], [[10, 10, 10]])
    np.testing.assert_array_equal(panels.inputs["volume"], [[2, 2, 2]])


@pytest.mark.parametrize("freq", [None, "1d"])
def test_pruning_reports_empty_file_selection(tmp_path, freq):
    source = tmp_path / "20240101.parquet"
    source.write_bytes(b"Not a valid Parquet file")

    options = {"freq": freq} if freq is not None else {}
    with pytest.raises(ValueError, match=r"(?i)(date|range|bound)"):
        sdv.load_aligned_panels(source, date_partitioned=True, start_date="2024-01-02", **options)


@pytest.mark.parametrize("kwargs", [
    {"freq": "0m"}, {"freq": "05m"}, {"freq": "5min"}, {"freq": "1w"}, {"freq": " 1d"},
    {"freq": 15}, {"freq": "5m", "session": "always_open"},
    {"session": "cn_a"}, {"agg_map": {}},
    {"freq": "5m", "agg_map": [("close", "mean")]},
    {"freq": "5m", "agg_map": {"": "max"}},
    {"freq": "5m", "agg_map": {3: "mean"}},
    {"freq": "5m", "agg_map": {"close": "median"}},
    {"freq": "5m", "agg_map": {"open": None}},
    {"freq": "7m", "session": "cn_a"}, {"freq": "45m", "session": "cn_a"},
])
def test_resampling_rejects_invalid_options(tmp_path, kwargs):
    source = tmp_path / "regular.csv"
    source.write_text("date,code,close,volume\n2024-01-02 09:31:00,A,10,1\n", encoding="utf-8")

    with pytest.raises(ValueError):
        sdv.load_aligned_panels(source, **kwargs)


_BLOCK_POLARS = """
import importlib.abc
import sys

class BlockPolars(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "polars" or fullname.startswith("polars."):
            raise ModuleNotFoundError("polars blocked for this test", name=fullname)

sys.meta_path.insert(0, BlockPolars())

import numpy as np
import sandevistan as sdv
"""


def _assert_cache_without_polars(script, source, cache):
    child = subprocess.run([sys.executable, "-c", _BLOCK_POLARS + script, str(source), str(cache)],
                           text=True, capture_output=True, check=False, timeout=30)
    assert child.returncode == 0, child.stderr


def test_resampling_cache_distinguishes_options_and_loads_without_polars(tmp_path, polars):
    source, cache = tmp_path / "20240102.csv", tmp_path / "cache"
    source.write_text(
        "date,code,close,volume\n2024-01-02 09:31:00,A,10,1\n2024-01-02 09:34:00,A,20,2\n",
        encoding="utf-8",
    )
    for freq in ("1d", "15m"):
        panels = sdv.load_aligned_panels(source, freq=freq, cache_dir=cache)
        np.testing.assert_array_equal(panels.inputs["close"], [[20]])
    session_panels = sdv.load_aligned_panels(source, freq="15m", session="cn_a", cache_dir=cache)
    np.testing.assert_array_equal(session_panels.dates, np.array(["2024-01-02T09:45"], dtype="datetime64[ns]"))
    override = sdv.load_aligned_panels(source, freq="15m", agg_map={"close": "first"}, cache_dir=cache)
    np.testing.assert_array_equal(override.inputs["close"], [[10]])
    sdv.load(source, freq="15m", cache_dir=cache, device="cpu")

    _assert_cache_without_polars("""
source, cache = sys.argv[1:]
for freq, expected_date in (("1D", "2024-01-02"), ("15M", "2024-01-02T09:34")):
    panels = sdv.load_aligned_panels(source, freq=freq, cache_dir=cache)
    assert isinstance(panels.inputs["close"], np.memmap)
    assert not panels.inputs["close"].flags.writeable
    np.testing.assert_array_equal(panels.dates, np.array([expected_date], dtype="datetime64[ns]"))
    np.testing.assert_array_equal(panels.inputs["close"], [[20]])
    np.testing.assert_array_equal(panels.inputs["volume"], [[3]])
data = sdv.load(source, freq="15M", cache_dir=cache, device="cpu")
np.testing.assert_array_equal(data.close.numpy(), [[20]])
assert data.annual_periods == 4032
try:
    sdv.load_aligned_panels(source, freq="30m", cache_dir=cache)
except ImportError as error:
    assert "Polars" in str(error)
else:
    raise AssertionError("uncached resampling should require Polars")
""", source, cache)


def _write_v151_cache(sources, cache, *, easy, start=None):
    # Write the v1.5.1 wire format directly so this regression never fingerprints
    # or serializes through the release under test.
    fingerprint = []
    for source in sources:
        stat = source.stat()
        fingerprint.append((str(source.absolute()), stat.st_dev, stat.st_ino, stat.st_size,
                            stat.st_mtime_ns, stat.st_ctime_ns))
    start_ns = None if start is None else int(np.datetime64(start, "ns").astype(np.int64))
    options = (None, start_ns, None, 1, "close_to_close", None)
    if easy:
        options = (_OHLCVA, *options[1:], None, "code", {}, True, True)
    payload = json.dumps((1, fingerprint, options), sort_keys=True).encode("utf-8")
    entry = cache / hashlib.sha256(payload).hexdigest()
    entry.mkdir(parents=True)
    files = {
        "dates": np.array(["2024-01-02T09:31", "2024-01-02T09:32"], dtype="datetime64[ns]"),
        "codes": np.array(["A"]),
        "fwd_ret": np.array([[1], [np.nan]], dtype=np.float32),
        "tradable_mask": np.array([[True], [False]], dtype=bool),
        "field_0": np.array([[10], [20]], dtype=np.float32),
        "field_1": np.array([[1], [0]], dtype=np.float32),
    }
    for name, array in files.items():
        np.save(entry / f"{name}.npy", array, allow_pickle=False)
    (entry / "fields.json").write_text('["close", "volume"]', encoding="utf-8")


def test_default_loads_preexisting_v151_caches_without_polars(tmp_path):
    # Deliberately unreadable input: only a cache hit can produce valid panels.
    source, cache = tmp_path / "source", tmp_path / "cache"
    source.mkdir()
    previous, selected = source / "20240101.parquet", source / "20240102.parquet"
    for path in (previous, selected):
        path.write_bytes(b"Previously fingerprinted v1.5.1 data")
    _write_v151_cache([previous, selected], cache, easy=False)
    _write_v151_cache([previous, selected], cache, easy=False, start="2024-01-02")
    _write_v151_cache([previous, selected], cache, easy=True)

    _assert_cache_without_polars("""
source, cache = sys.argv[1:]
panels = sdv.load_aligned_panels(source, cache_dir=cache)
assert isinstance(panels.inputs["close"], np.memmap)
np.testing.assert_array_equal(panels.inputs["close"], [[10], [20]])
np.testing.assert_array_equal(panels.fwd_ret, [[1], [np.nan]])
np.testing.assert_array_equal(panels.tradable_mask, [[True], [False]])
bounded = sdv.load_aligned_panels(source, start_date="2024-01-02", cache_dir=cache)
np.testing.assert_array_equal(bounded.fwd_ret, panels.fwd_ret)
data = sdv.load(source, cache_dir=cache, device="cpu")
np.testing.assert_array_equal(data.close.numpy(), [[10], [20]])
np.testing.assert_array_equal(data.dates, panels.dates)
assert data.annual_periods == 60480
""", source, cache)


@pytest.mark.parametrize("freq, session, periods, bucket", [
    ("1D", "calendar", 252, "2024-01-02"),
    ("1m", "calendar", 60480, "2024-01-02T09:31:10"),
    ("5m", "calendar", 12096, "2024-01-02T09:31:10"),
    ("15m", "cn_a", 4032, "2024-01-02T09:45"),
    ("1H", "cn_a", 1008, "2024-01-02T10:30"),
    ("50m", "calendar", 1260, "2024-01-02T09:31:10"),
])
def test_explicit_frequency_annualizes_one_observed_bar(tmp_path, polars, freq, session, periods, bucket):
    source = tmp_path / "2024-01-02.csv"
    source.write_text(
        "date,datetime,code,close,vol\n20240102,2024-01-02 09:31:00,A,10,1\n"
        "20240102,2024-01-02 09:31:10,A,22,1\n",
        encoding="utf-8",
    )

    data = sdv.load(source, freq=freq, session=session, agg_map={"close": "mean"},
                    cache_dir=None, device="cpu")

    assert data.annual_periods == periods
    np.testing.assert_array_equal(data.dates, np.array([bucket], dtype="datetime64[ns]"))
    np.testing.assert_array_equal(data.close.numpy(), [[16]])
    np.testing.assert_array_equal(data.volume.numpy(), [[2]])


@pytest.mark.parametrize("stem", ["20240102", "minutes"], ids=["per-day", "general"])
def test_export_parquet_writes_aggregated_long_rows(tmp_path, polars, stem):
    source = tmp_path / f"{stem}.csv"
    source.write_text(
        "date,code,close,volume,other\n2024-01-02 09:31:00,A,10,1,100\n"
        "2024-01-02 09:34:00,A,20,2,200\n2024-01-02 09:35:00,A,30,0,300\n",
        encoding="utf-8",
    )
    archive = tmp_path / "export" / "bars.parquet"

    expected = sdv.load_aligned_panels(source, freq="5m", fields=("close", "volume"), export_parquet=archive)

    frame = polars.read_parquet(archive)
    assert frame.columns == ["date", "code", "close", "volume"]
    assert frame.height == 2
    archived = sdv.load_aligned_panels(archive)
    np.testing.assert_array_equal(archived.dates, expected.dates)
    np.testing.assert_array_equal(archived.inputs["close"], [[20], [30]])
    np.testing.assert_array_equal(archived.inputs["volume"], [[3], [0]])
    np.testing.assert_array_equal(archived.fwd_ret, [[0.5], [np.nan]])
    np.testing.assert_array_equal(archived.tradable_mask, [[True], [False]])


@pytest.mark.parametrize("freq, session", [("1d", "calendar"), ("15m", "cn_a")])
@pytest.mark.parametrize(
    "anomaly",
    ["dispersed_codes", "reversed_time", "duplicate_time", "whitespace_code", "nonfinite_float", "iso_t_format"],
)
def test_fast_parquet_path_falls_back_on_every_guard(tmp_path, polars, freq, session, anomaly):
    source = tmp_path / "20240102.parquet"
    rows = [
        ("2024-01-02 09:31:00", "A", 10.0, 12.0, 9.0, 11.0, 2.0, 22.0),
        ("2024-01-02 09:32:00", "A", 11.0, 15.0, 10.0, 14.0, 3.0, 42.0),
        ("2024-01-02 09:31:00", "B", 20.0, 22.0, 19.0, 21.0, 4.0, 84.0),
        ("2024-01-02 09:32:00", "B", 21.0, 25.0, 20.0, 24.0, 5.0, 120.0),
    ]
    if anomaly == "dispersed_codes":
        rows = [rows[0], rows[2], rows[1], rows[3]]
    elif anomaly == "reversed_time":
        rows = [rows[1], rows[0], rows[2], rows[3]]
    elif anomaly == "duplicate_time":
        rows = [
            ("2024-01-02 09:31:00", "A", 99.0, 99.0, 99.0, 99.0, 99.0, 99.0),
            *rows,
        ]
    elif anomaly == "whitespace_code":
        rows[0] = (rows[0][0], " A ", *rows[0][2:])
    elif anomaly == "nonfinite_float":
        rows.insert(0, ("2024-01-02 09:30:00", "A", float("nan"), float("inf"), float("-inf"), float("nan"), None, float("nan")))
    elif anomaly == "iso_t_format":
        rows = [(r[0].replace(" ", "T"), *r[1:]) for r in rows]

    polars.DataFrame(
        rows,
        schema={
            "trade_time": polars.String,
            "code": polars.String,
            "open": polars.Float32,
            "high": polars.Float32,
            "low": polars.Float32,
            "close": polars.Float32,
            "vol": polars.Float32,
            "amount": polars.Float32,
        },
        orient="row",
    ).write_parquet(source)

    panels = sdv.load_aligned_panels(
        source, date_col=None, auto_column_map=True, freq=freq, session=session,
    )
    np.testing.assert_array_equal(panels.codes, ["A", "B"])
    np.testing.assert_array_equal(panels.inputs["open"], [[10.0, 20.0]])
    np.testing.assert_array_equal(panels.inputs["high"], [[15.0, 25.0]])
    np.testing.assert_array_equal(panels.inputs["low"], [[9.0, 19.0]])
    np.testing.assert_array_equal(panels.inputs["close"], [[14.0, 24.0]])
    np.testing.assert_array_equal(panels.inputs["volume"], [[5.0, 9.0]])
    np.testing.assert_array_equal(panels.inputs["amount"], [[64.0, 204.0]])
