"""Local, date-aligned daily panels. Never take a filesystem path from the client."""

import csv
import gzip
import hashlib
import io
import json
import os
import re
import tempfile
from datetime import date, datetime, time
from pathlib import Path

import numpy as np

from .formula import FIELDS
from .records import file_lock, remove_records

ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_HOME = ROOT / "cache" / "studio"
if os.name == "nt":
    _DEFAULT_HOME = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Sandevistan/Studio"
STATE = Path(os.environ.get("SDV_STUDIO_HOME", _DEFAULT_HOME)).expanduser().resolve()
DAILY = Path(os.environ.get("SDV_STUDIO_DAILY", ROOT / "cache" / "dual_gpu_real_datasets" / "real_daily"))
BASE = ("open", "high", "low", "close", "volume", "amount")
DEMO_DATES = np.arange("2022-01-03", "2026-04-18", dtype="datetime64[D]")
DEMO_DATES = DEMO_DATES[np.is_busday(DEMO_DATES)]
DEMO_COUNT = 160
DEMO_SEED = 138
REPLICA_REQUIRED = "CSV、Parquet、下载行情和自建数据集需先同步到所选节点，或选择本机 GPU"
MAX_RANGES = 32
_MIN_PRICE = float(np.finfo(np.float64).tiny)


def requested_ranges(cfg):
    """The first window retains the original single-period wire format."""
    return [{"start": cfg.get("start"), "end": cfg.get("end")}, *cfg.get("extraRanges", [])]


def plan_ranges(cfg, formula, dates):
    """Validate the entire job on the trading calendar before computing any grid."""
    warmup = formula.warmup + cfg["lag"] + int("returns" in formula.fields)
    plans = []
    for index, window in enumerate(requested_ranges(cfg)):
        begin, end = window["start"], window["end"]
        label = f"时段 {index + 1}（{begin} 至 {end}）" if cfg.get("extraRanges") else ""
        if begin < str(dates[0]) or end > str(dates[-1]):
            raise ValueError(f"{label}日期超出数据范围 {dates[0]} 至 {dates[-1]}")
        # A signal observed at t-lag trades at close t and settles on t+1.
        # No forward label may settle past this window's end, even on a weekend.
        first = int(np.searchsorted(dates, np.datetime64(begin)))
        last = int(np.searchsorted(dates, np.datetime64(end), side="right")) - 1
        start = max(first, warmup)
        if last - start < 2:
            raise ValueError(f"{label}预热及结算后不足两个交易日，请延长区间或缩短窗口")
        plans.append((max(0, start - max(128, warmup)), start, last))
    if not formula.stream and sum(last - start for _, start, last in plans) * len(formula.combos) > 160_000:
        raise ValueError("组合数与所有时段结算日总数的乘积不能超过 16 万，请减少组合或缩短时段")
    return plans


def calendar_dates(key, *, signals=False):
    """Read the trading calendar without loading any price panels."""
    if key == "daily":
        return daily_data()[0]
    if key == "demo":
        return DEMO_DATES
    base = csv_path(key)
    with file_lock, np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
        saved_dataset(base, signals=signals)
        return data["dates"]


def calendar_days(cfg, formula):
    dates = calendar_dates(cfg["dataset"], signals=formula.signals)
    return [last - start for _, start, last in plan_ranges(cfg, formula, dates)]


def dataset_meta(key, label, dates, count, fields):
    if len(dates) < 3 or np.isnat(dates).any() or not (dates[1:] > dates[:-1]).all():
        raise ValueError("行情至少要有三个不同的有效交易日，日期必须严格递增")
    if count < 2:
        raise ValueError("请至少提供两个标的")
    return {
        "id": key,
        "name": label,
        "start": str(dates[0]),
        "end": str(dates[-1]),
        "days": len(dates),
        "count": int(count),
        "fields": list(fields),
    }


def daily_data():
    dates = np.load(DAILY / "dates.npy", allow_pickle=False).astype("datetime64[D]")
    shape = np.load(DAILY / "close.npy", mmap_mode="r", allow_pickle=False).shape
    if len(shape) != 2 or len(dates) != shape[0]:
        raise ValueError("日线缓存维度不匹配")
    fields = [k for k in FIELDS if (DAILY / f"{k}.npy").is_file()]
    if "returns" not in fields:
        fields.append("returns")
    if "vwap" not in fields and {"volume", "amount"} <= set(fields):
        fields.append("vwap")
    name = "本地行情" if "SDV_STUDIO_DAILY" in os.environ else "A 股全市场"
    return dates, dataset_meta("daily", name, dates, shape[1], fields)


def demo_meta():
    return dataset_meta("demo", "模拟市场", DEMO_DATES, DEMO_COUNT, FIELDS)


def datasets(*, include_drafts=False):
    result = []
    if (DAILY / "dates.npy").is_file():
        try:
            result.append(daily_data()[1])
        except (ValueError, OSError):
            pass
    result.append(demo_meta())
    with file_lock:
        for path in sorted((STATE / "datasets").glob("*.json")):
            if path.with_suffix(".npz").is_file():
                data = json.loads(path.read_bytes())
                if include_drafts or not data.get("draft"):
                    result.append(data)
    return result


def demo(device):
    """Generate the demo price series directly on the selected CUDA device."""
    import torch

    if device.type != "cuda":
        raise ValueError("模拟行情需要 CUDA 显卡")
    rng = torch.Generator(device=device).manual_seed(DEMO_SEED)
    shape = (len(DEMO_DATES), DEMO_COUNT)

    def normal(size=shape):
        return torch.randn(size, device=device, generator=rng, dtype=torch.float64)

    market = normal((shape[0], 1)) * 0.007 + 0.0003
    noise = normal() * 0.018
    movement = market + noise
    movement[1:] -= 0.055 * noise[:-1]
    close = 20 * movement.cumsum(0).exp()
    opening = close * (-movement * 0.62).exp()
    high = torch.maximum(opening, close) * (1 + torch.rand(shape, device=device, generator=rng, dtype=torch.float64) * 0.015)
    low = torch.minimum(opening, close) * (1 - torch.rand(shape, device=device, generator=rng, dtype=torch.float64) * 0.015)
    volume = (14 + normal() * 0.51).exp()
    vwap = (opening + close + low + high) / 4
    return {
        "open": opening,
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
        "amount": vwap * volume,
        "vwap": vwap,
    }


def _fields(headers, kind):
    if not {"date", "code", "close"} <= set(headers) or len(set(headers)) != len(headers):
        raise ValueError(f"{kind} 表头至少需要 date,code,close，且字段不能重名")
    return [k for k in BASE if k in headers]


def csv_fields(reader):
    return _fields(reader.fieldnames or [], "CSV")


def _day(value):
    if isinstance(value, datetime):
        if value.tzinfo is not None or value.time() != time.min:
            raise ValueError
        value = value.date()
    if isinstance(value, date):
        return value.isoformat()
    return date.fromisoformat(value.strip()).isoformat()


def csv_observation(row, keys, line, kind="CSV"):
    try:
        day = _day(row["date"])
        raw_code = row["code"]
        code = str(raw_code) if type(raw_code) is int else raw_code.strip()
        if not code or len(code) > 48 or None in row or not code.isprintable():
            raise ValueError
        if any(isinstance(row[k], bool) for k in keys):
            raise ValueError
        values = {k: float(row[k]) for k in keys}
        if any(not (0 <= v <= 1e18) for v in values.values()) or values["close"] < _MIN_PRICE:
            raise ValueError
    except (AttributeError, TypeError, ValueError, KeyError, OverflowError):
        raise ValueError(f"{kind} 第 {line} 行字段、数值无效或日期与代码重复") from None
    return day, code, values


def _polars():
    try:
        import polars as pl
    except ImportError as exc:
        raise ValueError("Parquet 需要 Polars，请在工作台环境安装 sandevistan[io]") from exc
    return pl


def example(parquet):
    rows = (
        b"date,code,close,volume\n2025-01-02,000001.SZ,10.2,10000\n2025-01-02,600000.SH,21,13980\n"
        b"2025-01-03,000001.SZ,10.5,13000\n2025-01-03,600000.SH,20.6,12980\n"
        b"2025-01-06,000001.SZ,10.9,10500\n2025-01-06,600000.SH,20.1,13500\n"
    )
    if not parquet:
        return rows, "text/csv; charset=utf-8"
    output = io.BytesIO()
    _polars().read_csv(rows, try_parse_dates=True).write_parquet(output)
    return output.getvalue(), "application/vnd.apache.parquet"


def _parquet_rows(payload):
    pl = _polars()
    try:
        schema = pl.read_parquet_schema(io.BytesIO(payload))
        keys = _fields(list(schema), "Parquet")
        columns = [k for k in ("date", "code", *keys, "name", "market") if k in schema]
        if any(schema[k].is_nested() or schema[k] == pl.Binary for k in columns):
            raise ValueError("Parquet 需要普通日期、文本或数字列")
        frame = pl.read_parquet(
            io.BytesIO(payload), columns=columns, n_rows=200001, parallel="none", low_memory=True
        )
    except (pl.exceptions.PolarsError, pl.exceptions.PanicException, OSError, EOFError) as exc:
        raise ValueError("无法读取 Parquet，请检查文件是否完整、格式是否正确") from exc
    if frame.height > 200000:
        raise ValueError("Parquet 最多支持 20 万行")
    return keys, frame.iter_rows(named=True)


def import_parquet(payload, name, *, group="auto"):
    return _import_prices(payload, name, "Parquet", group)


def import_csv(payload, name, *, instruments=None, group="auto"):
    return _import_prices(payload, name, "CSV", group, instruments)


def dataset_name(name):
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 48 or not name.strip().isprintable():
        raise ValueError("数据集名称应为 1 到 48 个字符")
    return name.strip()


def saved_meta(key, name, dates, count, keys, rows):
    """Keep partial universes in the library until they can form a backtest panel."""
    fields = [*keys, "returns"] if keys else []
    if "amount" in keys and "volume" in keys:
        fields.append("vwap")
    if count < 2 or len(dates) < 3:
        return {
            "id": key, "name": name, "start": str(dates[0]) if len(dates) else "",
            "end": str(dates[-1]) if len(dates) else "", "count": count,
            "days": len(dates), "fields": fields, "rows": rows, "draft": True,
        }
    return dataset_meta(key, name, dates, count, fields) | {"rows": rows}


def _import_prices(payload, name, kind, group, instruments=None):
    """Unify row validation and alignment while preserving existing CSV identities."""
    name = dataset_name(name)
    if group not in ("auto", "CN", "US", "HK", "ETF", "other"):
        raise ValueError("市场分类无效")
    digest = hashlib.sha256(payload)
    if group != "auto":
        digest.update(b"\0market=" + group.encode())
    key = "csv-" + digest.hexdigest()[:20]
    base = csv_path(key)
    with file_lock:
        if instruments is None and all(base.with_suffix(s).is_file() for s in (".json", ".npz", ".bars")):
            existing = json.loads(base.with_suffix(".json").read_bytes())
            if existing.get("provider"):
                return existing
    if kind == "CSV":
        try:
            reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        except UnicodeError as exc:
            raise ValueError("请使用 UTF-8 编码的 CSV 文件") from exc
        keys = csv_fields(reader)
    else:
        keys, reader = _parquet_rows(payload)
    rows = {}
    details = {}
    for line, row in enumerate(reader, 2 if kind == "CSV" else 1):
        if len(rows) >= 200000:
            raise ValueError(f"{kind} 最多支持 20 万行")
        day, code, values = csv_observation(row, keys, line, kind)
        if (day, code) in rows:
            raise ValueError(f"{kind} 第 {line} 行字段、数值无效或日期与代码重复")
        rows[day, code] = values
        if instruments is None:
            item = details.setdefault(code, {})
            for column, attr in (("name", "label"), ("market", "market")):
                value = row.get(column)
                if value is None or value == "":
                    continue
                if not isinstance(value, str) or len(value) > 120 or not value.isprintable():
                    raise ValueError(f"{kind} 第 {line} 行名称或市场无效，同一代码请保持一致")
                value = value.strip()
                if value and item.setdefault(attr, value) != value:
                    raise ValueError(f"{kind} 第 {line} 行名称或市场无效，同一代码请保持一致")
    if not rows:
        raise ValueError("文件中没有日线记录")
    days = {d: i for i, d in enumerate(sorted({d for d, _ in rows}))}
    codes = {c: i for i, c in enumerate(sorted({c for _, c in rows}))}
    if len(days) * len(codes) > 3_000_000 or len(days) > 5000 or len(codes) > 10000:
        raise ValueError("对齐后的数据过大，请缩小时间或标的范围")
    dates = np.asarray(list(days), dtype="datetime64[D]")
    meta = saved_meta(key, name, dates, len(codes), keys, len(rows))
    if instruments is not None:
        if set(instruments) != set(codes):
            raise ValueError("标的清单与行情代码不匹配")
        meta["provider"] = "Twelve Data"
        details = instruments
    else:
        meta["format"] = kind.lower()
        if group != "auto":
            meta["group"] = group
    series = {code: [] for code in codes}
    panels = {k: np.full((len(days), len(codes)), np.nan, dtype=np.float64) for k in keys}
    for (day, code), values in rows.items():
        series[code].append([day, *(values.get(k) for k in BASE)])
        for k in keys:
            panels[k][days[day], codes[code]] = values[k]
    items = ({**details[code], "code": code, "bars": sorted(bars)} for code, bars in series.items())
    return store_csv(meta, dates, panels, items)


def store_csv(meta, dates, panels, items, *, guard=None):
    """Publish validated panels and stream one instrument at a time to the browser cache."""
    key = meta["id"]
    base = csv_path(key)
    folder = STATE / "datasets"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        temp = Path(staging) / key
        np.savez_compressed(temp.with_suffix(".npz"), dates=dates, **panels)
        with gzip.open(temp.with_suffix(".bars"), "wt", encoding="utf-8", compresslevel=3) as output:
            output.write("[")
            for index, item in enumerate(items):
                if index:
                    output.write(",")
                output.write(json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
            output.write("]")
        temp.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        with guard() if guard else file_lock:
            # Keep the old bundle recoverable until every replacement succeeds.
            backups, published = [], []
            try:
                for suffix in (".npz", ".bars", ".json"):
                    path = base.with_suffix(suffix)
                    if path.exists():
                        backup = temp.with_suffix(suffix + ".old")
                        path.replace(backup)
                        backups.append((backup, path))
                    temp.with_suffix(suffix).replace(path)
                    published.append(path)
            except OSError:
                for path in published:
                    path.unlink(missing_ok=True)
                for backup, path in backups:
                    backup.replace(path)
                raise
    return meta


def single_instrument(meta):
    return meta.get("count") == 1 and meta.get("days", 0) >= 3 and "close" in meta.get("fields", ())


def saved_dataset(base, *, signals=False):
    meta = json.loads(base.with_suffix(".json").read_bytes())
    if meta.get("draft") and not (signals and single_instrument(meta)):
        raise ValueError("回测至少需要两个标的和三个交易日")
    return meta


def csv_path(key):
    if not isinstance(key, str) or not re.fullmatch(r"csv-[a-f0-9]{20}", key):
        raise ValueError("数据集编号无效")
    return STATE / "datasets" / key


def csv_bars(key):
    base = csv_path(key)
    with file_lock:
        if not base.with_suffix(".json").is_file() or not base.with_suffix(".npz").is_file():
            raise FileNotFoundError
        return base.with_suffix(".bars").read_bytes()


def remove_dataset(key):
    remove_records([csv_path(key)], ".npz", optional=(".bars",))


def saved_panels(key, data, dates, count, fields):
    """Read FP64 panels, restoring legacy imports from the original archived bars."""
    source = {name: data[name] for name in fields}
    legacy = [name for name, value in source.items() if value.dtype.kind == "f" and value.itemsize < 8]
    if legacy and not csv_path(key).with_suffix(".bars").is_file():
        # Older panel-only imports cannot recover digits already rounded away.
        for name in legacy:
            source[name] = source[name].astype(np.float64)
    elif legacy:
        from .stocks import _read

        shape = len(dates), count
        columns = [(name, BASE.index(name)) for name in legacy]
        for name in legacy:
            source[name] = np.full(shape, np.nan, dtype=np.float64)
        seen = set()
        for col, series in enumerate(_read(key)):
            idx = np.searchsorted(dates, series.dates)
            code = series.info["code"]
            if (col >= count or code in seen or (idx >= len(dates)).any()
                    or not np.array_equal(dates[idx], series.dates) or (np.diff(idx) <= 0).any()):
                raise ValueError("行情档案与日期或标的清单不匹配，请重新导入")
            seen.add(code)
            for name, position in columns:
                source[name][idx, col] = series.values[:, position]
        if len(seen) != count:
            raise ValueError("行情档案与标的清单不匹配，请重新导入")
    if "tradable_mask" in data.files:
        source["tradable_mask"] = data["tradable_mask"]
    return source


def load_market(cfg, formula, device):
    """Open one data source, then yield independent panels in request order."""
    key = cfg["dataset"]
    from .lot_account import MODE, TOP_K

    codes = None
    integer_lots = cfg["mode"] == MODE
    want_codes = formula.signals or integer_lots
    lot_sizes = None
    needed = {"close", *formula.fields}
    if key == "daily":
        if "vwap" in needed:
            needed.add("amount")
        dates, meta = daily_data()
        if want_codes:
            path = DAILY / "codes.npy"
            if path.is_file():
                names = np.load(path, allow_pickle=False)
                if names.ndim != 1 or names.dtype.kind not in "USiu":
                    raise ValueError("标的清单与行情代码不匹配")
                codes = [s.strip() for s in names.astype(str).tolist()]
        needed.update({"tradable_mask", "volume"})
        if integer_lots:
            needed.add("execution_close")
            if (DAILY / "lot_sizes.npy").is_file():
                lot_sizes = np.load(DAILY / "lot_sizes.npy", allow_pickle=False)
        source = {
            k: np.load(DAILY / f"{k}.npy", mmap_mode="r", allow_pickle=False)
            for k in needed
            if (DAILY / f"{k}.npy").is_file()
        }
    elif key == "demo":
        dates, source = DEMO_DATES, demo(device)
        meta = demo_meta()
    else:
        base = csv_path(key)
        with file_lock, np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
            meta = saved_dataset(base, signals=formula.signals)
            archive = base.with_suffix(".bars")
            if want_codes and archive.is_file():
                from .stocks import _index

                stat = archive.stat()
                codes = [row["code"] for row in _index(archive, (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))]
            dates = data["dates"]
            # NPZ members are compressed independently. Do not inflate unused
            # OHLC columns just to discard them when slicing the window.
            needed.add("volume")
            if "vwap" in needed:
                needed.add("amount")
            fields = [k for k in BASE if k in needed and k in data.files]
            source = saved_panels(key, data, dates, meta["count"], fields)
            if integer_lots and "execution_close" in data.files:
                source["execution_close"] = data["execution_close"]
    if cfg["mode"] == "top_k" and cfg["topK"] > meta["count"]:
        raise ValueError(f"持仓数超过数据集的 {meta['count']} 个标的")
    close = source["close"]
    execution_close = source.pop("execution_close", close)
    if execution_close is not close and (
        execution_close.shape != close.shape or execution_close.dtype.kind not in "fiu"
    ):
        raise ValueError("成交价矩阵须与收盘价矩阵对齐，且为数值类型")
    if integer_lots and meta["count"] < TOP_K:
        raise ValueError("Top 10 整手至少需要 10 个标的")
    if lot_sizes is not None and (
        lot_sizes.shape != (close.shape[1],) or lot_sizes.dtype.kind not in "iu"
        or (lot_sizes < 1).any() or (lot_sizes > 1000000).any()
    ):
        raise ValueError("每只股票的整手股数无效")
    if want_codes:
        if codes is None:
            prefix = "DEMO" if key == "demo" else "COL"
            codes = [f"{prefix}-{i + 1:04}" for i in range(meta["count"])]
        if len(codes) != meta["count"] or len(set(codes)) != len(codes) or not all(codes):
            raise ValueError("标的清单与行情代码不匹配")
    if any(arr.shape != close.shape for arr in source.values()):
        raise ValueError("行情字段形状不一致")
    # Only input I/O and calendar alignment live here. Returns, tradability,
    # benchmarks, factor graphs and portfolio calculations run on CUDA.
    if "vwap" in formula.fields and "vwap" not in source:
        needed.update({"volume", "amount"})
    needed.update({"volume", "tradable_mask"})

    def extract(value, mask=False):
        if key == "demo":
            return value
        return np.array(value, dtype=bool if mask else np.float64, order="C", copy=True)

    for left, start, last in plan_ranges(cfg, formula, dates):
        execution = {}
        if integer_lots:
            execution_prices = execution_close[start:last + 1]
            if key == "demo":
                execution_prices = execution_prices.detach().cpu().numpy()
            execution = {
                "executionClose": np.array(execution_prices, dtype=np.float64, order="C", copy=True),
                "lotSizes": lot_sizes,
            }
        yield {
            **execution,
            "panels": {
                k: extract(v[left:last], k == "tradable_mask") for k, v in source.items() if k in needed
            },
            "nextClose": extract(close[left + 1 : last + 1]),
            "firstRow": left,
            "offset": start - left,
            "dataset": meta,
            **({"codes": codes} if codes is not None else {}),
            "dates": dates[start + 1 : last + 1].astype(str).tolist(),
            "baseDate": str(dates[start]),
        }
