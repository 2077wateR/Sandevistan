"""Resample normalized market data before building dense panels."""

_TS, _CODE = "__ts", "__code"
_MINUTE_NS = 60_000_000_000
_DAY_NS = 1440 * _MINUTE_NS
_DEFAULT_FIELD_AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "amount": "sum",
}
_BATCH_FILES = 128
_CONCURRENT_SCANS = 16


def _temporary_name(name, fields):
    while name in fields:
        name = "_" + name
    return name


def _trading_rows(pl, rows):
    # Keep the opening auction, reject lunch and after-hours prints.
    clock = pl.col(_TS).cast(pl.Int64) % _DAY_NS
    trading = (clock.is_between(565 * _MINUTE_NS, 690 * _MINUTE_NS)
               | clock.is_between(780 * _MINUTE_NS, 900 * _MINUTE_NS))
    return rows.filter(trading.fill_null(True))


def _bucket_start(pl, width_ns, session):
    timestamp = pl.col(_TS).cast(pl.Int64)
    if width_ns >= _DAY_NS or session == "calendar":
        return (timestamp // width_ns) * width_ns
    day_start = (timestamp // _DAY_NS) * _DAY_NS
    time_of_day = timestamp - day_start
    half_start = pl.when(time_of_day <= 690 * _MINUTE_NS).then(570 * _MINUTE_NS).otherwise(780 * _MINUTE_NS)
    elapsed = (time_of_day - half_start - 1).clip(lower_bound=0)
    index = elapsed // width_ns
    return day_start + half_start + (index + 1) * width_ns


def _field_aggregation(pl, field, kind, ordered):
    values = pl.col(field)
    finite = values.is_finite()
    clean = pl.when(finite).then(values).otherwise(None)
    if kind in {"first", "last"}:
        finite_values = values.filter(finite)
        if ordered:
            result = finite_values.first() if kind == "first" else finite_values.last()
        else:
            # The finite value at an extreme timestamp is the chronological
            # endpoint. This avoids sorting each group and works on Polars 1.32,
            # where sorting followed by dropping group nulls can misindex values.
            timestamps = pl.col(_TS).filter(finite)
            endpoint = timestamps.arg_min() if kind == "first" else timestamps.arg_max()
            result = finite_values.get(endpoint)
    elif kind == "sum":
        result = pl.when(clean.count() > 0).then(clean.cast(pl.Float64).sum())
    elif kind == "mean":
        result = clean.cast(pl.Float64).mean()
    else:
        result = clean.max() if kind == "max" else clean.min()
    return result.cast(pl.Float32).alias(field)


def _fast_field_aggregation(pl, source_name, target_name, kind):
    values = pl.col(source_name)
    if kind == "first":
        result = values.first()
    elif kind == "last":
        result = values.last()
    elif kind == "max":
        result = values.max()
    elif kind == "min":
        result = values.min()
    elif kind == "sum":
        result = values.cast(pl.Float64).sum()
    else:
        result = values.cast(pl.Float64).mean()
    return result.cast(pl.Float32).alias(target_name)


def _fast_daily_plan(pl, fast_spec, width_ns, session, agg_map, day_ns, order_flag):
    """Build a guarded zero-overhead plan for clean single-day Parquet files."""
    path, raw_date_col, raw_code_col, raw_fields, date_dtype = fast_spec
    target_names = tuple(target for _, target, _ in raw_fields)
    selected_sources = list(dict.fromkeys((raw_date_col, raw_code_col, *(src for src, _, _ in raw_fields))))
    scan = pl.scan_parquet(path, glob=False).select(selected_sources)
    if date_dtype == pl.String:
        ts_expr = pl.col(raw_date_col).str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="ns", strict=False)
    else:
        ts_expr = pl.col(raw_date_col).cast(pl.Datetime("ns"))

    expressions = [
        _fast_field_aggregation(
            pl, src, target, agg_map.get(target, _DEFAULT_FIELD_AGG.get(target, "last")),
        )
        for src, target, _ in raw_fields
    ]
    bad_row = pl.col(_TS).is_null()
    for src, _, is_float in raw_fields:
        col = pl.col(src)
        bad_row = bad_row | (col.is_null() | ~col.is_finite() if is_float else col.is_null())
    bad_order = (
        (pl.col(raw_code_col) == pl.col(raw_code_col).shift()) & (pl.col(_TS) <= pl.col(_TS).shift())
    ).fill_null(False)
    bad_col = _temporary_name("__bad_row", (*selected_sources, *target_names))
    run = _temporary_name("__code_run", (*selected_sources, *target_names))

    if day_ns is not None:
        result = (
            scan.with_columns(
                ts_expr.alias(_TS),
                pl.col(raw_code_col).rle_id().alias(run),
            )
            .with_columns((bad_row | bad_order).alias(bad_col))
            .group_by(run)
            .agg(
                pl.col(raw_code_col).first().alias("code"),
                *expressions,
                pl.col(bad_col).any().alias(order_flag),
            )
            .with_columns(pl.lit(day_ns, dtype=pl.Int64).cast(pl.Datetime("ns")).alias("date"))
            .select("date", "code", *target_names, order_flag)
        )
        return result

    calendar_intraday = width_ns < _DAY_NS and session == "calendar"
    bucket = _temporary_name("__bucket", (*selected_sources, *target_names))
    if calendar_intraday:
        expressions.append(pl.col(_TS).max().alias(_TS))
    guard = pl.col(bad_col).any() | (pl.col(run).min() != pl.col(run).max())
    result = (
        scan.with_columns(
            ts_expr.alias(_TS),
            pl.col(raw_code_col).rle_id().alias(run),
        )
        .with_columns(
            (bad_row | bad_order).alias(bad_col),
            _bucket_start(pl, width_ns, session).alias(bucket),
        )
        .group_by(bucket, pl.col(raw_code_col).alias("code"))
        .agg(*expressions, guard.alias(order_flag))
    )
    label = pl.col(_TS).max().over(bucket) if calendar_intraday else pl.col(bucket).cast(pl.Datetime("ns"))
    return result.with_columns(label.alias("date")).select("date", "code", *target_names, order_flag)


def _needs_fast_fallback(frame, order_flag, *, check_contiguous_codes):
    if frame.height == 0:
        return False
    if bool(frame[order_flag].any()):
        return True
    codes = frame["code"]
    if check_contiguous_codes and codes.n_unique() != frame.height:
        return True
    if codes.null_count() > 0:
        return True
    if bool((codes == "").any()) or bool((codes != codes.str.strip_chars()).any()):
        return True
    return False


def _aggregate(pl, rows, fields, width_ns, session, agg_map, ordered, day_ns, order_flag=None):
    bucket = _temporary_name("__bucket", fields)
    calendar_intraday = width_ns < _DAY_NS and session == "calendar"
    expressions = [
        _field_aggregation(pl, field, agg_map.get(field, _DEFAULT_FIELD_AGG.get(field, "last")), ordered)
        for field in fields
    ]
    if order_flag is not None:
        run = _temporary_name("__code_run", fields)
        rows = rows.with_columns(pl.col(_CODE).rle_id().alias(run))
        timestamp = pl.col(_TS)
        reversed_or_duplicate = (timestamp <= timestamp.shift()).any()
        dispersed_assets = pl.col(run).min() != pl.col(run).max()
        expressions.append((reversed_or_duplicate | dispersed_assets).alias(order_flag))
    if day_ns is not None:
        # Preserve invalid timestamps for the same validation as unaggregated input.
        date_value = pl.when(pl.col(_TS).null_count() == 0).then(pl.lit(day_ns, dtype=pl.Int64))
        result = rows.group_by(_CODE).agg(date_value.cast(pl.Datetime("ns")).alias("date"), *expressions)
    else:
        if calendar_intraday:
            expressions.append(pl.col(_TS).max().alias(_TS))
        result = rows.with_columns(_bucket_start(pl, width_ns, session).alias(bucket)).group_by(bucket, _CODE).agg(
            *expressions
        )
        label = pl.col(_TS).max().over(bucket) if calendar_intraday else pl.col(bucket).cast(pl.Datetime("ns"))
        result = result.with_columns(label.alias("date"))
    metadata = () if order_flag is None else (order_flag,)
    return result.rename({_CODE: "code"}).select("date", "code", *fields, *metadata)


def _aggregate_rows(pl, rows, fields, width_ns, session, agg_map, *, ordered=False, day_ns=None):
    """Aggregate normalized, deduplicated rows and label their market-wide buckets."""
    return _aggregate(pl, rows, fields, width_ns, session, agg_map or {}, ordered, day_ns)


def _deduplicate(rows):
    return rows.unique(subset=[_TS, _CODE], keep="last")


def _verified_daily_partitions(pl, scans):
    # Project only timestamps. Per-file aggregation requires each (timestamp,
    # asset) to occur in only one file, even for intraday intervals.
    timestamp = pl.col(_TS).cast(pl.Int64)
    for start in range(0, len(scans), _CONCURRENT_SCANS):
        checks = [
            rows.select(timestamp.is_between(day, day + _DAY_NS - 1).fill_null(False).all())
            for rows, _, day, *_ in scans[start:start + _CONCURRENT_SCANS]
        ]
        if not all(frame.item() for frame in pl.collect_all(checks, engine="streaming")):
            return False
    return True


def _aggregate_daily_files(pl, scans, width_ns, session, agg_map):
    """Aggregate distinct date-named files with bounded concurrent raw scans."""
    agg_map = {} if agg_map is None else agg_map
    fields = tuple(dict.fromkeys(field for _, available, *_ in scans for field in available))
    # A calendar bucket may cross midnight even when it is shorter than one day.
    # Collect those files together so the shared bucket still has one market close.
    if (session == "calendar" and _DAY_NS % width_ns) or not _verified_daily_partitions(pl, scans):
        rows = _deduplicate(pl.concat([rows for rows, *_ in scans], how="diagonal_relaxed"))
        return _aggregate_rows(pl, rows, fields, width_ns, session, agg_map)
    outputs = []
    order_flag = _temporary_name("__needs_sort", fields)
    for batch_start in range(0, len(scans), _BATCH_FILES):
        batch = scans[batch_start : batch_start + _BATCH_FILES]
        # Non-streamable per-file expressions can retain an entire raw file.
        # Bound that working set independently of the Polars thread-pool size.
        for start in range(0, len(batch), _CONCURRENT_SCANS):
            chunk = batch[start : start + _CONCURRENT_SCANS]
            day_labels = [day if full_day and width_ns == _DAY_NS else None for _, _, day, full_day, _ in chunk]
            use_fast = [spec is not None for *_, spec in chunk]
            plans = [
                _fast_daily_plan(pl, spec, width_ns, session, agg_map, day_ns, order_flag)
                if spec is not None
                else _aggregate(pl, rows, available, width_ns, session, agg_map, True, day_ns, order_flag)
                for (rows, available, _, _, spec), day_ns in zip(chunk, day_labels)
            ]
            collected = (
                pl.collect_all(plans) if all(use_fast) else pl.collect_all(plans, engine="streaming")
            )
            for frame, (rows, available, _, _, spec), day_ns in zip(collected, chunk, day_labels):
                if spec is not None:
                    needs_fallback = _needs_fast_fallback(
                        frame, order_flag, check_contiguous_codes=day_ns is not None,
                    )
                else:
                    needs_fallback = bool(frame[order_flag].any())
                if needs_fallback:
                    frame = _aggregate_rows(
                        pl, _deduplicate(rows), available, width_ns, session, agg_map, day_ns=day_ns
                    ).collect(engine="streaming")
                else:
                    frame = frame.drop(order_flag)
                outputs.append(frame)
    return pl.concat(outputs, how="diagonal").lazy().select("date", "code", *fields)
