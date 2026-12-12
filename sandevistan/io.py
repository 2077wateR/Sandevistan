"""Load and align long-form OHLCV data without loading Polars at package import."""

from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from glob import glob
import errno
import hashlib
import json
from operator import index
from os import PathLike
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple

import numpy as np


PathInput = str | PathLike[str]
DateInput = str | date | np.datetime64
Normalizations = tuple[str, str] | Mapping[str, str]
AggName = Literal["first", "max", "min", "last", "sum", "mean"]
SessionMode = Literal["calendar", "cn_a"]
_PANEL_FIELDS = ("open", "high", "low", "close", "volume", "amount")
_SOURCE_SUFFIXES = {".csv", ".parquet"}
_DATE_ALIASES = ("trade_time", "datetime", "timestamp", "date")
_TS, _CODE = "__ts", "__code"
_PRICE_MODES = {"close_to_close": "close", "next_open_to_open": "open"}
_TIMESTAMP_OFFSET = re.compile(r"(?:Z|[+-][0-9]{2}:?[0-9]{2})$")
_DAY_STEM = re.compile(r"[0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2}")
_FREQUENCY = re.compile(r"([1-9][0-9]*)([mhdMHD])")
_MINUTE_NS = 60_000_000_000
_DAY_NS = 86_400_000_000_000
_FREQ_UNITS = {"m": _MINUTE_NS, "h": 60 * _MINUTE_NS, "d": _DAY_NS}
_AGGREGATIONS = {"first", "max", "min", "last", "sum", "mean"}
_CACHE_VERSION = 2


class AlignedPanels(NamedTuple):
    """Time and asset axes, price/volume inputs, return labels, and tradability."""

    dates: np.ndarray
    codes: np.ndarray
    inputs: dict[str, np.ndarray]
    fwd_ret: np.ndarray
    tradable_mask: np.ndarray


def _require_polars():
    try:
        import polars
    except ImportError as exc:
        raise ImportError("load_aligned_panels requires Polars. Run `pip install polars` or `pip install sandevistan[io]`.") from exc
    return polars


def _source_files(sources):
    paths = [sources] if isinstance(sources, (str, PathLike)) else sources
    files = []
    for source in paths:
        path = Path(source).expanduser()
        if path.is_dir():
            matches = sorted(item for item in path.rglob("*")
                             if item.suffix.lower() in _SOURCE_SUFFIXES and item.is_file())
        elif path.is_file():
            matches = [path]
        else:
            matches = sorted(item for name in glob(str(path), recursive=True) if (item := Path(name)).is_file())
            if not matches:
                raise FileNotFoundError(f"No input files match {source!s}")
        for match in matches:
            if match.suffix.lower() not in _SOURCE_SUFFIXES:
                raise ValueError(f"Unsupported input format for {match}; expected CSV or Parquet")
            if match.stat().st_size:
                files.append(match.absolute())
    if not files:
        raise ValueError("No nonempty CSV or Parquet input files were found")
    return files


def _file_day_start(path):
    stem = path.stem
    if _DAY_STEM.fullmatch(stem) is None:
        return None
    digits = stem.replace("-", "")
    try:
        day = date(int(digits[:4]), int(digits[4:6]), int(digits[6:]))
    except ValueError:
        return None
    return (day - date(1970, 1, 1)).days * _DAY_NS


def _prune_files_by_date(files, start, end):
    if start is None and end is None:
        return files
    kept = []
    for path in files:
        day = _file_day_start(path)
        if day is not None and ((start is not None and day + _DAY_NS - 1 < start) or
                                (end is not None and day > end)):
            continue
        kept.append(path)
    if not kept:
        raise ValueError("No input files remain after pruning by the requested date range")
    return kept


def _parse_freq(freq):
    if freq is None:
        return None, None
    match = _FREQUENCY.fullmatch(freq) if isinstance(freq, str) else None
    if match is None:
        raise ValueError("freq must be a positive integer followed by m, h or d, such as '15m' or '1d'")
    width = int(match[1]) * _FREQ_UNITS[match[2].lower()]
    if width > np.iinfo(np.int64).max:
        raise ValueError("freq is too large for nanosecond timestamps")
    return freq.lower(), width


def _resample_options(freq, session, agg_map):
    freq, width = _parse_freq(freq)
    if not isinstance(session, str) or session not in ("calendar", "cn_a"):
        raise ValueError("session must be 'calendar' or 'cn_a'")
    if freq is None and (session != "calendar" or agg_map is not None):
        raise ValueError("session and agg_map require freq")
    if session == "cn_a" and width is not None and width < _DAY_NS and (120 * _MINUTE_NS) % width:
        raise ValueError("An intraday cn_a freq must divide a 120-minute trading session")
    if agg_map is not None:
        if not isinstance(agg_map, Mapping) or any(
            not isinstance(name, str) or not name or not isinstance(op, str) or op not in _AGGREGATIONS
            for name, op in agg_map.items()
        ):
            raise ValueError("agg_map must map nonempty field names to first, max, min, last, sum or mean")
        agg_map = dict(agg_map)
    return freq, width, agg_map


def _date_bound(value, *, end=False, exchange_local=False):
    if value is None:
        return None
    if not isinstance(value, (str, date, np.datetime64)):
        raise TypeError("Date bounds must be ISO date strings, dates, or datetimes")
    offset = 0
    aware = isinstance(value, datetime) and value.utcoffset() is not None
    if aware:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    if isinstance(value, str):
        value = value.strip()
        if match := _TIMESTAMP_OFFSET.search(value, 10):
            aware = True
            zone = match[0]
            value = value[:match.start()]
            if zone != "Z":
                offset = int(zone[1:3]) * 60 + int(zone[-2:])
                if zone[0] == "-":
                    offset = -offset
    timestamp = np.datetime64(value)
    unit = np.datetime_data(timestamp.dtype)[0]
    bound = timestamp.astype("datetime64[ns]")
    if np.isnat(timestamp) or unit not in {"D", "h", "m", "s", "ms", "us", "ns"} or bound.astype(timestamp.dtype) != timestamp:
        raise ValueError("Date bounds must be representable as nanosecond timestamps")
    bound_ns = int(bound.astype(np.int64)) - offset * 60 * 1_000_000_000
    if aware and exchange_local:
        from zoneinfo import ZoneInfo

        local = datetime.fromtimestamp(bound_ns // 1_000_000_000, ZoneInfo("Asia/Shanghai"))
        bound_ns += int(local.utcoffset().total_seconds()) * 1_000_000_000
    if end and unit == "D":
        bound_ns += _DAY_NS - 1
    limits = np.iinfo(np.int64)
    if not limits.min < bound_ns <= limits.max:
        raise ValueError("Date bounds must be representable as nanosecond timestamps")
    return bound_ns


def _parsed_date(pl, value, dtype, exchange_local=False):
    def naive(aware):
        if exchange_local:
            aware = aware.dt.convert_time_zone("Asia/Shanghai")
        return aware.dt.replace_time_zone(None)

    if isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        return naive(value).cast(pl.Datetime("ns")) if exchange_local else value.cast(pl.Datetime("ns"))
    if dtype == pl.Date or isinstance(dtype, pl.Datetime):
        return value.cast(pl.Datetime("ns"))
    text = value.cast(pl.String).str.strip_chars().str.replace("T", " ", literal=True)
    return pl.coalesce(
        text.str.to_datetime("%Y-%m-%d", time_unit="ns", strict=False),
        text.str.to_datetime("%Y-%m-%d %H:%M:%S%.f", time_unit="ns", strict=False),
        text.str.to_datetime("%Y-%m-%d %H:%M", time_unit="ns", strict=False),
        naive(text.str.to_datetime("%+", time_unit="ns", strict=False)),
        text.str.to_datetime("%Y%m%d", time_unit="ns", strict=False),
    )


def _date_predicate(pl, value, dtype, parsed, start, end):
    native = dtype == pl.Date or isinstance(dtype, pl.Datetime)
    if dtype == pl.Date:
        precision, physical = _DAY_NS, pl.Int32
    elif native:
        precision, physical = {"ns": 1, "us": 1_000, "ms": 1_000_000}[dtype.time_unit], pl.Int64
    else:
        precision, physical, dtype = 1, pl.Int64, pl.Datetime("ns")
    if not native:
        value = parsed
    lower = None if start is None else pl.lit(-(-start // precision), dtype=physical).cast(dtype)
    upper = None if end is None else pl.lit(end // precision, dtype=physical).cast(dtype)
    if lower is None:
        limit = value <= upper
    elif upper is None:
        limit = value >= lower
    else:
        limit = value.is_between(lower, upper)
    # Retain nulls for validation, even when filtering by a date range.
    return limit | value.is_null() if native else limit.fill_null(True)


def _scan_one_source(pl, path, fields, start, end, normalize, *,
                     date_col, code_col, column_map, auto_column_map, resampling=False, want_fast_spec=False,
                     exchange_local=False):
    is_csv = path.suffix.lower() == ".csv"
    if is_csv:
        scan = pl.scan_csv(path, infer_schema=False, glob=False)
    else:
        scan = pl.scan_parquet(path, glob=False)
    source_schema = scan.collect_schema()
    if auto_column_map and not column_map and "vol" in source_schema and "volume" not in source_schema:
        column_map = {"vol": "volume"}
    renames = {name: target for name, target in column_map.items() if name in source_schema and name != target}
    reverse_names = {}
    schema = {}
    for name, dtype in source_schema.items():
        target = renames.get(name, name)
        if target in schema:
            raise ValueError(f"column_map would create duplicate column {target!r} in {path}")
        schema[target] = dtype
        reverse_names[target] = name
    if date_col is None:
        date_col = next((name for name in _DATE_ALIASES if name in schema), None)
        if date_col is None:
            raise ValueError(f"Input {path} must include a timestamp column ({', '.join(_DATE_ALIASES)})")
    if date_col not in schema or (not is_csv and code_col not in schema):
        raise ValueError(f"Input {path} must include a {date_col!r} column and, for Parquet, a {code_col!r} column")
    available = [field for field in fields if field in schema and field not in (date_col, code_col)]
    # Do not round wider sources before reducing them. Native FP32 can stay compact.
    dtypes = {name: pl.Float64 if resampling and schema[name] != pl.Float32 else pl.Float32 for name in available}
    if is_csv:
        # Older Polars releases can misread CSV headers when overrides name absent columns.
        overrides = {name: dtypes[target] for name in source_schema
                     if (target := renames.get(name, name)) in dtypes}
        if overrides:
            scan = pl.scan_csv(path, infer_schema=False, schema_overrides=overrides, glob=False)
    if renames:
        scan = scan.rename(renames)
    code = pl.col(code_col).cast(pl.String).str.strip_chars() if code_col in schema else pl.lit(path.stem)
    if isinstance(normalize, tuple):
        code = code.str.replace_all(*normalize)
    elif normalize:
        code = code.replace(normalize)
    raw_date = pl.col(date_col)
    dtype = schema[date_col]
    parsed = _parsed_date(pl, raw_date, dtype, exchange_local)
    if start is not None or end is not None:
        if exchange_local and isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
            raw_date, dtype = parsed, pl.Datetime("ns")
        scan = scan.filter(_date_predicate(pl, raw_date, dtype, parsed, start, end))
    rows = scan.select(
        parsed.alias(_TS),
        code.alias(_CODE),
        *(pl.col(field).cast(dtypes[field]) for field in available),
    )
    if not want_fast_spec:
        return rows, available
    date_dtype = schema[date_col]
    fast_spec = None
    if (not is_csv and not exchange_local and start is None and end is None and normalize is None
            and code_col in schema and schema[code_col] == pl.String
            and (date_dtype == pl.String or date_dtype == pl.Date or isinstance(date_dtype, pl.Datetime))
            and all(schema[field].is_float() or schema[field].is_integer() for field in available)):
        fast_spec = (
            path,
            reverse_names[date_col],
            reverse_names[code_col],
            tuple((reverse_names[field], field, schema[field].is_float()) for field in available),
            date_dtype,
        )
    return rows, available, fast_spec


def _long_rows(pl, files, fields, price, start, end, normalize, *,
               date_col, code_col, column_map, auto_column_map, allow_missing_fields,
               width_ns, session, agg_map):
    candidates = _PANEL_FIELDS if fields is None else tuple(dict.fromkeys((*fields, price, "volume")))
    days = [_file_day_start(path) for path in files] if width_ns is not None and width_ns <= _DAY_NS else []
    fast = bool(days) and None not in days and len(set(days)) == len(days)
    scans = []
    for i, path in enumerate(files):
        day = days[i] if fast else None
        # Always filter by the actual timestamp, even for date-named files.
        result = _scan_one_source(
            pl, path, candidates, start, end, normalize,
            date_col=date_col, code_col=code_col, column_map=column_map,
            auto_column_map=auto_column_map, resampling=width_ns is not None,
            want_fast_spec=fast, exchange_local=session == "cn_a",
        )
        rows, found = result[:2]
        if session == "cn_a" and width_ns < _DAY_NS:
            from ._resample_io import _trading_rows

            rows = _trading_rows(pl, rows)
        scans.append((rows, found, day, start is None and end is None, result[2] if fast else None))
    available = set().union(*(set(found) for _, found, *_ in scans))
    required = {price, "volume"}
    if fields is not None and not allow_missing_fields:
        required.update(fields)
    if missing := required - available:
        raise ValueError(f"No input source provides required fields: {', '.join(sorted(missing))}")
    requested = candidates if fields is None else fields
    selected = tuple(field for field in requested if field in available)
    if fast:
        from ._resample_io import _aggregate_daily_files

        return _aggregate_daily_files(pl, scans, width_ns, session, agg_map), selected
    mode = "diagonal" if width_ns is None else "diagonal_relaxed"
    combined = pl.concat([rows for rows, *_ in scans], how=mode)
    # Keeping the last whole record applies the same precedence to all fields,
    # including nulls when the winning input did not provide a field.
    rows = combined.unique(subset=[_TS, _CODE], keep="last")
    if width_ns is not None:
        from ._resample_io import _aggregate_rows

        numeric_fields = [field for field in candidates if field in available]
        return _aggregate_rows(pl, rows, numeric_fields, width_ns, session, agg_map), selected
    return rows.rename({_TS: "date", _CODE: "code"}), selected


def _forward_returns(prices, horizon, open_offset):
    returns = np.full(prices.shape, np.nan, dtype=np.float32)
    periods = len(prices) - horizon - open_offset
    if periods > 0:
        earlier = prices[open_offset:open_offset + periods]
        later = prices[horizon + open_offset:]
        valid = np.isfinite(earlier) & np.isfinite(later) & (earlier != 0)
        out = returns[:periods]
        with np.errstate(over="ignore", invalid="ignore"):
            np.divide(later, earlier, out=out, where=valid)
            out -= np.float32(1)
        out[~np.isfinite(out)] = np.nan
    return returns


def _dense_panels(pl, rows, fields, price, horizon):
    frame = rows.collect(engine="streaming")
    date_col, code_col = frame["date"], frame["code"]
    if date_col.null_count() or code_col.null_count() or (code_col == "").any():
        raise ValueError("Input dates must be valid timestamps and codes must be nonempty")
    dates = date_col.unique().sort()
    codes = code_col.unique().sort()
    shape = len(dates), len(codes)

    t_idx, n_idx, linear_idx = (f"_{name}" for name in ("date", "code", "index"))
    while {t_idx, n_idx, linear_idx}.intersection(frame.columns):
        t_idx, n_idx, linear_idx = "_" + t_idx, "_" + n_idx, "_" + linear_idx
    time = dates.to_frame().with_columns(pl.int_range(0, shape[0], dtype=pl.Int64).alias(t_idx))
    assets = codes.to_frame().with_columns(pl.int_range(0, shape[1], dtype=pl.Int64).alias(n_idx))
    needed = tuple(dict.fromkeys((*fields, price, "volume")))
    indexed = frame.join(time, on="date").join(assets, on="code").select(
        (pl.col(t_idx) * shape[1] + pl.col(n_idx)).alias(linear_idx), *needed,
    )
    del frame, date_col, code_col
    positions = indexed[linear_idx].to_numpy()
    buffer = {}
    for field in needed:
        dense = np.full(shape[0] * shape[1], np.nan, dtype=np.float32)
        dense[positions] = indexed[field].to_numpy()
        buffer[field] = dense.reshape(shape)
    del indexed, positions
    volume = buffer["volume"]
    return AlignedPanels(
        dates.to_numpy(), np.asarray(codes.to_list(), dtype=str), {field: buffer[field] for field in fields},
        _forward_returns(buffer[price], horizon, int(price == "open")), np.isfinite(volume) & (volume > 0),
    )


def _cache_fingerprint(files, options, *, version=_CACHE_VERSION):
    sources = []
    for path in files:
        stat = path.stat()
        sources.append((str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    payload = json.dumps((version, sources, options), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_cache(entry):
    try:
        with (entry / "fields.json").open(encoding="utf-8") as manifest:
            fields = json.load(manifest)
    except FileNotFoundError:
        return None

    def load(name):
        return np.load(entry / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    return AlignedPanels(
        load("dates"), load("codes"), {field: load(f"field_{i}") for i, field in enumerate(fields)},
        load("fwd_ret"), load("tradable_mask"),
    )


def _save_cache(entry, panels):
    entry.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".panels-", dir=entry.parent) as directory:
        staging = Path(directory)
        for name in ("dates", "codes", "fwd_ret", "tradable_mask"):
            np.save(staging / f"{name}.npy", getattr(panels, name), allow_pickle=False)
        for i, panel in enumerate(panels.inputs.values()):
            np.save(staging / f"field_{i}.npy", panel, allow_pickle=False)
        (staging / "fields.json").write_text(json.dumps(list(panels.inputs)), encoding="utf-8")
        try:
            staging.rename(entry)
        except OSError as exc:
            # Another process may have published this complete cache entry.
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                raise


def load_aligned_panels(
    sources: PathInput | Sequence[PathInput],
    *,
    fields: Sequence[str] | str | None = None,
    date_col: str | None = "date",
    code_col: str = "code",
    column_map: Mapping[str, str] | None = None,
    auto_column_map: bool = False,
    allow_missing_fields: bool = False,
    freq: str | None = None,
    session: SessionMode = "calendar",
    agg_map: Mapping[str, AggName] | None = None,
    start_date: DateInput | None = None,
    end_date: DateInput | None = None,
    fwd_horizon: int = 1,
    price_mode: Literal["close_to_close", "next_open_to_open"] = "close_to_close",
    code_normalize: Normalizations | None = None,
    export_parquet: PathInput | None = None,
    cache_dir: PathInput | None = None,
    date_partitioned: bool = False,
) -> AlignedPanels:
    """Read CSV/Parquet files, globs, or directories into aligned NumPy panels.

    Directories are searched recursively. Glob and directory matches are sorted,
    and empty files are skipped. ``column_map`` renames existing columns in
    each file from source names to target names. ``date_col``, ``code_col``, and
    ``fields`` refer to the resulting names. With ``date_col=None``, each file
    uses its first available column among trade_time, datetime, timestamp, and
    date. ``auto_column_map`` also recognizes vol when volume is absent and
    no column mapping is provided. A CSV without the selected code
    column uses its filename stem as the code. Repeated (date, code) rows use
    the last whole record after code normalization. The normalization accepts a
    mapping of exact codes or a Polars regex ``(pattern, replacement)`` pair.

    With ``fields=None``, inputs include the available OHLCV and amount fields.
    Set ``allow_missing_fields`` to omit requested fields absent from all files.
    The label price and volume are read internally for any field selection. The
    dates are ascending ``datetime64[ns]``; offset-aware timestamps are stored
    in UTC for calendar bars and in Shanghai local time for cn_a bars.
    Day-only bounds are inclusive of the whole day. Return labels use
    ``close[t+h] / close[t] - 1`` or ``open[t+h+1] / open[t+1] - 1`` on the
    filtered time axis. Missing or undefined labels are NaN. The tradability
    mask marks positive finite volumes at the signal row.

    ``freq`` aggregates source rows before panel alignment and return labels.
    Calendar intraday bars use the last observed market timestamp in each bin.
    ``session="cn_a"`` keeps intraday records in 09:25–11:30 and 13:00–15:00
    inclusive, with the opening auction in the first interval. Labels are
    scheduled closes. Set date_partitioned=True only when date-named files
    are guaranteed to contain that date exclusively. It skips files outside
    the requested range.
    ``agg_map`` overrides the default price and volume aggregations by field.

    ``export_parquet`` writes the filtered, normalized long-form table.
    ``cache_dir`` keys each entry by source fingerprints and panel options.
    Hits load read-only memory maps for axes, inputs, labels, and the mask.
    Polars is required when scanning source data or exporting Parquet.
    """
    if isinstance(fwd_horizon, (bool, np.bool_)):
        raise ValueError("fwd_horizon must be a positive integer")
    try:
        horizon = index(fwd_horizon)
    except TypeError as exc:
        raise ValueError("fwd_horizon must be a positive integer") from exc
    if horizon < 1:
        raise ValueError("fwd_horizon must be a positive integer")
    freq, width_ns, agg_map = _resample_options(freq, session, agg_map)
    if price_mode not in _PRICE_MODES:
        raise ValueError(f"Unsupported price_mode: {price_mode!r}")
    price = _PRICE_MODES[price_mode]
    if not isinstance(code_col, str) or not code_col or (
        date_col is not None and (not isinstance(date_col, str) or not date_col)
    ):
        raise TypeError("code_col must be a nonempty string and date_col must be a nonempty string or None")
    if column_map is not None and (not isinstance(column_map, Mapping) or any(
        not isinstance(name, str) or not name or not isinstance(target, str) or not target
        for name, target in column_map.items()
    )):
        raise TypeError("column_map must map nonempty source column names to nonempty target column names")
    column_map = {} if column_map is None else dict(column_map)
    if fields is not None:
        fields = (fields,) if isinstance(fields, str) else tuple(fields)
        axis_columns = {"date", "code", _TS, _CODE, date_col, code_col}
        if any(not isinstance(field, str) or not field or field in axis_columns for field in fields):
            raise ValueError("fields must contain names of numeric columns")
        fields = tuple(dict.fromkeys(fields))
    if not isinstance(date_partitioned, bool):
        raise TypeError("date_partitioned must be a bool")
    start = _date_bound(start_date, exchange_local=session == "cn_a")
    end = _date_bound(end_date, end=True, exchange_local=session == "cn_a")
    if start is not None and end is not None and start > end:
        raise ValueError("start_date must not be later than end_date")
    if isinstance(code_normalize, Mapping):
        code_normalize = dict(code_normalize)
        if any(not isinstance(key, str) or not isinstance(value, str) for key, value in code_normalize.items()):
            raise TypeError("code_normalize mapping keys and values must be strings")
    elif code_normalize is not None and (
        not isinstance(code_normalize, tuple) or len(code_normalize) != 2 or
        not all(isinstance(item, str) for item in code_normalize)
    ):
        raise TypeError("code_normalize must be a (pattern, replacement) tuple or a string mapping")

    source_files = _source_files(sources)
    files = _prune_files_by_date(source_files, start, end) if date_partitioned else source_files
    archive = None if export_parquet is None else Path(export_parquet).expanduser().resolve()
    if archive is not None and archive in {path.resolve() for path in source_files}:
        raise ValueError("export_parquet must not overwrite an input file")
    options = fields, start, end, horizon, price_mode, code_normalize
    if (date_col, code_col) != ("date", "code") or column_map:
        options += (date_col, code_col, column_map)
    if allow_missing_fields or auto_column_map:
        options += (allow_missing_fields, auto_column_map)
    if freq is not None:
        options += (freq, session, agg_map)
    entry = None
    cached = None
    if cache_dir is not None:
        parent = Path(cache_dir).expanduser()
        entry = parent / _cache_fingerprint(files, options)
        cached = _load_cache(entry)
        # Raw, unresampled v1 entries keyed on *all* source files used the
        # same row filtering. Never reuse a resampled or pruned v1 entry.
        if cached is None and freq is None and files == source_files:
            cached = _load_cache(parent / _cache_fingerprint(files, options, version=1))
        if cached is not None and archive is None:
            return cached

    pl = _require_polars()
    rows, selected = _long_rows(pl, files, fields, price, start, end, code_normalize,
                                date_col=date_col, code_col=code_col, column_map=column_map,
                                auto_column_map=auto_column_map, allow_missing_fields=allow_missing_fields,
                                width_ns=width_ns, session=session, agg_map=agg_map)
    if archive is None:
        panels = _dense_panels(pl, rows, selected, price, horizon)
    else:
        archive.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".archive-", dir=archive.parent) as directory:
            staging = Path(directory) / "panel.parquet"
            columns = ("date", "code", *selected)
            if cached is not None:
                export = rows if freq is None else rows.select(columns)
                export.sink_parquet(staging, engine="streaming")
                panels = cached
            else:
                rows.sink_parquet(staging, engine="streaming")
                staged = pl.scan_parquet(staging)
                panels = _dense_panels(pl, staged, selected, price, horizon)
                if freq is not None and tuple(staged.collect_schema()) != columns:
                    staging = Path(directory) / "selected.parquet"
                    staged.select(columns).sink_parquet(staging, engine="streaming")
            staging.replace(archive)
    if entry is not None and cached is None and _cache_fingerprint(files, options) == entry.name:
        _save_cache(entry, panels)
    return panels
