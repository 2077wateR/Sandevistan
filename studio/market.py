"""Local, date-aligned daily panels. Never take a filesystem path from the client."""

import csv
import gzip
import hashlib
import io
import json
import os
import re
import tempfile
from datetime import date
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
REPLICA_REQUIRED = "导入的 CSV 或下载的行情需先同步到所选节点，或选择本机 GPU"
MAX_RANGES = 32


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


def calendar_dates(key):
    """Read the trading calendar without loading any price panels."""
    if key == "daily":
        return daily_data()[0]
    if key == "demo":
        return DEMO_DATES
    with np.load(csv_path(key).with_suffix(".npz"), allow_pickle=False) as data:
        return data["dates"]


def calendar_days(cfg, formula):
    dates = calendar_dates(cfg["dataset"])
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


def datasets():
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
                result.append(json.loads(path.read_bytes()))
    return result


def demo(device):
    """Generate the demo price series directly on the selected CUDA device."""
    import torch

    if device.type != "cuda":
        raise ValueError("模拟行情需要 CUDA 显卡")
    rng = torch.Generator(device=device).manual_seed(DEMO_SEED)
    shape = (len(DEMO_DATES), DEMO_COUNT)

    def normal(size=shape):
        return torch.randn(size, device=device, generator=rng, dtype=torch.float32)

    market = normal((shape[0], 1)) * 0.007 + 0.0003
    noise = normal() * 0.018
    movement = market + noise
    movement[1:] -= 0.055 * noise[:-1]
    close = 20 * movement.cumsum(0).exp()
    opening = close * (-movement * 0.62).exp()
    high = torch.maximum(opening, close) * (1 + torch.rand(shape, device=device, generator=rng) * 0.015)
    low = torch.minimum(opening, close) * (1 - torch.rand(shape, device=device, generator=rng) * 0.015)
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


def csv_fields(reader):
    headers = reader.fieldnames or []
    if not {"date", "code", "close"} <= set(headers) or len(set(headers)) != len(headers):
        raise ValueError("CSV 表头至少需要 date,code,close，且字段不能重名")
    return [k for k in BASE if k in headers]


def csv_observation(row, keys, line):
    try:
        day = date.fromisoformat(row["date"].strip()).isoformat()
        code = row["code"].strip()
        if not code or len(code) > 48 or None in row:
            raise ValueError
        values = {k: float(row[k]) for k in keys}
        if any(not (0 <= v <= 1e18) for v in values.values()) or values["close"] <= 0:
            raise ValueError
    except (AttributeError, TypeError, ValueError, KeyError):
        raise ValueError(f"CSV 第 {line} 行字段、数值无效或日期与代码重复") from None
    return day, code, values


def import_csv(payload, name, *, instruments=None):
    """Keep the original observations separate from the aligned float32 panel."""
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 48:
        raise ValueError("数据集名称应为 1 到 48 个字符")
    key = "csv-" + hashlib.sha256(payload).hexdigest()[:20]
    base = csv_path(key)
    with file_lock:
        if instruments is None and all(base.with_suffix(s).is_file() for s in (".json", ".npz", ".bars")):
            existing = json.loads(base.with_suffix(".json").read_bytes())
            if existing.get("provider"):
                return existing
    try:
        reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    except UnicodeError as exc:
        raise ValueError("请使用 UTF-8 编码的 CSV 文件") from exc
    keys = csv_fields(reader)
    rows = {}
    for line, row in enumerate(reader, 2):
        day, code, values = csv_observation(row, keys, line)
        if (day, code) in rows:
            raise ValueError(f"CSV 第 {line} 行字段、数值无效或日期与代码重复")
        if line > 200001:
            raise ValueError("CSV 最多支持 20 万行")
        rows[day, code] = values
    days = {d: i for i, d in enumerate(sorted({d for d, _ in rows}))}
    codes = {c: i for i, c in enumerate(sorted({c for _, c in rows}))}
    if len(days) * len(codes) > 3_000_000 or len(days) > 5000 or len(codes) > 10000:
        raise ValueError("对齐后的数据过大，请缩小时间或标的范围")
    dates = np.asarray(list(days), dtype="datetime64[D]")
    fields = [*keys, "returns"]
    if "amount" in keys and "volume" in keys:
        fields.append("vwap")
    meta = dataset_meta(key, name.strip(), dates, len(codes), fields)
    meta["rows"] = len(rows)
    if instruments is not None:
        if set(instruments) != set(codes):
            raise ValueError("标的清单与行情代码不匹配")
        meta["provider"] = "Twelve Data"
    # Do not turn missing trading days into fabricated rows in previews or exports.
    series = {code: [] for code in codes}
    panels = {k: np.full((len(days), len(codes)), np.nan, dtype="f") for k in keys}
    for (day, code), values in rows.items():
        series[code].append([day, *(values.get(k) for k in BASE)])
        for k in keys:
            panels[k][days[day], codes[code]] = values[k]
    items = []
    for code, bars in series.items():
        bars.sort()
        details = instruments[code] if instruments else {}
        items.append({**details, "code": code, "bars": bars})
    return store_csv(meta, dates, panels, items)


def store_csv(meta, dates, panels, items):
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
        with file_lock:
            for suffix in (".npz", ".bars", ".json"):
                temp.with_suffix(suffix).replace(base.with_suffix(suffix))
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


def load_market(cfg, formula, device):
    """Open one data source, then yield independent panels in request order."""
    key = cfg["dataset"]
    needed = {"close", *formula.fields}
    if key == "daily":
        if "vwap" in needed:
            needed.add("amount")
        dates, meta = daily_data()
        needed.update({"tradable_mask", "volume"})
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
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
            dates = data["dates"]
            # NPZ members are compressed independently. Do not inflate unused
            # OHLC columns just to discard them when slicing the window.
            needed.add("volume")
            if "vwap" in needed:
                needed.add("amount")
            source = {k: data[k] for k in BASE if k in needed and k in data.files}
        meta = json.loads(base.with_suffix(".json").read_bytes())
    if cfg["mode"] == "top_k" and cfg["topK"] > meta["count"]:
        raise ValueError(f"持仓数超过数据集的 {meta['count']} 个标的")
    close = source["close"]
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
        return np.array(value, dtype=bool if mask else "f", order="C", copy=True)

    for left, start, last in plan_ranges(cfg, formula, dates):
        yield {
            "panels": {
                k: extract(v[left:last], k == "tradable_mask") for k, v in source.items() if k in needed
            },
            "nextClose": extract(close[left + 1 : last + 1]),
            "firstRow": left,
            "offset": start - left,
            "dataset": meta,
            "dates": dates[start + 1 : last + 1].astype(str).tolist(),
            "baseDate": str(dates[start]),
        }
