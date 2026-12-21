"""Local instrument index and independent, editable daily datasets."""

import gzip
import json
import os
import re
import secrets
import tempfile
from calendar import monthrange
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import market
from .records import file_lock

_STALE = "数据集已被修改，请刷新后重试"
_TOO_LARGE = "对齐后的数据过大，请缩小时间或标的范围"
_MAX_CELLS = 3_000_000
_LISTING_GROUPS = ("CN", "HK", "US")


def _group(source, item):
    if source.get("group") in ("CN", "HK", "US"):
        return source["group"]
    if source.get("provider"):
        # The bundled ETFs trade in the US. Their market field describes exposure.
        return "US"
    region = item.get("market", "").upper().replace(" ", "")
    if region:
        if region in ("A股", "中国A股", "CN", "CHINA", "SH", "SZ", "BJ", "沪深", "中国", "XSHG", "XSHE", "XBSE"):
            return "CN"
        if region in ("US", "USA", "美股", "美国", "NYSE", "NASDAQ", "XNYS", "XNAS", "XASE", "ARCA"):
            return "US"
        if region in ("HK", "港股", "香港", "中国香港", "HONGKONG", "HKEX", "XHKG"):
            return "HK"
        if region != "ETF":
            return "other"
    code = item["code"].upper()
    if re.fullmatch(r"(?:SH|SZ|BJ)?[0-9]{6}(?:\.(?:SH|SZ|BJ|SS|XSHG|XSHE|XBSE))?", code):
        return "CN"
    if code.endswith(".HK") or re.fullmatch(r"(?:HK[:.]?)?[0-9]{4,5}", code):
        return "HK"
    return "US" if re.fullmatch(r"[A-Z]{1,5}(?:[.-][A-Z]|\.US)?", code) else "other"


def _daily_index():
    dates, meta = market.daily_data()
    codes = np.load(market.DAILY / "codes.npy", allow_pickle=False)
    if codes.shape != (meta["count"],) or codes.dtype.kind not in "USiu":
        raise ValueError("标的代码维度或类型无效")
    codes = [str(c).strip() for c in codes.astype(str)]
    if any(not c or len(c) > 48 for c in codes) or len(set(codes)) != len(codes):
        raise ValueError("标的代码维度或类型无效")
    return dates, meta, codes


def _stamp(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _years(dates, close, activity=None):
    """Use actual closing prices from the year ending on the feed's last session."""
    if close.ndim != 2 or close.shape[0] != len(dates) or not len(dates):
        raise ValueError("日线字段维度或类型不匹配")
    if activity is not None and activity.shape != close.shape:
        raise ValueError("日线字段维度或类型不匹配")
    last_day = dates[-1].astype("datetime64[D]").item()
    year = last_day.year - 1
    anniversary = np.datetime64(last_day.replace(
        year=year, day=min(last_day.day, monthrange(year, last_day.month)[1]),
    )) if year >= 1 else dates[0]
    # Weekly buckets use their last observed close. Leave empty weeks empty.
    start = dates.searchsorted(anniversary, side="left")
    base_end = dates.searchsorted(anniversary, side="right")
    week = (dates[start:] - anniversary).astype("timedelta64[D]").astype(int) // 7
    points = int(week[-1]) + 1
    boundary = np.searchsorted(week, np.arange(points + 1))
    recent = close[start:]
    valid = np.isfinite(recent) & (recent > 0)
    if activity is not None:
        valid &= activity[start:] > 0
    observed = np.where(valid, np.arange(len(recent))[:, None], -1)
    samples = np.full((points, close.shape[1]), np.nan)
    for i, (first, end) in enumerate(zip(boundary[:-1], boundary[1:])):
        if first == end:
            continue
        rows = observed[first:end].max(axis=0)
        columns = np.flatnonzero(rows >= 0)
        samples[i, columns] = recent[rows[columns], columns]
    summaries = []
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for i, trail in enumerate(samples.T):
            usable = np.isfinite(trail)
            if not usable.any():
                summaries.append({})
                continue
            observed_close = trail[usable]
            prior = close[:base_end, i]
            valid_prior = np.isfinite(prior) & (prior > 0)
            if activity is not None:
                valid_prior &= activity[:base_end, i] > 0
            base = np.flatnonzero(valid_prior)
            has_year = year >= 1 and len(base) and (observed[:, i] >= base_end - start).any()
            change = float(observed_close[-1] / prior[base[-1]] - 1) if has_year else None
            # The thumbnail needs shape only, so normalize its vertical scale and keep payloads small.
            high, low = observed_close.max(), observed_close.min()
            if high > low:
                trail = (trail - low) / (high - low)
            else:
                trail = np.where(usable, 0.5, np.nan)
            summaries.append({
                "yearTrend": [round(float(value), 3) if ok else None for value, ok in zip(trail, usable)],
                "yearChange": change if change is None or np.isfinite(change) else None,
            })
    return summaries


@lru_cache(maxsize=4)
def _daily_catalog(folder, stamp):
    dates, meta, codes = _daily_index()
    close = np.load(folder / "close.npy", mmap_mode="r", allow_pickle=False)
    activity = next((np.load(folder / name, mmap_mode="r", allow_pickle=False)
                     for name in ("tradable_mask.npy", "volume.npy") if (folder / name).is_file()), None)
    trends = _years(dates, close, activity)
    present = np.isfinite(close) & (close > 0)
    first = present.argmax(axis=0)
    last = len(dates) - 1 - present[::-1].argmax(axis=0)
    days = dates.astype(str).tolist()
    return [
        {
            "source": "daily",
            "code": code,
            "group": _group(meta, {"code": code}),
            "start": days[first[i]],
            "end": days[last[i]],
            **trends[i],
        }
        for i, code in enumerate(codes)
        if present[first[i], i]
    ]


def _stored(path):
    """Stream Studio's own compact JSON array. Skip unselected numeric bars.

    store_csv writes metadata first and a final bars array of dates and
    numbers. Neither a quoted name nor a code can contain the unescaped
    property delimiter. This avoids materializing millions of Python rows.
    """
    marker = b',"bars":'
    # Open the snapshot under the publication lock, then release it before decompression.
    with ExitStack() as stack:
        with file_lock:
            stream = stack.enter_context(gzip.open(path, "rb"))
        data = b""
        while True:
            chunk = stream.read(256 * 1024)
            data += chunk
            start = 0
            while (slot := data.find(marker, start)) >= 0:
                end = data.find(b"}", slot + len(marker))
                if end < 0:
                    break
                info = json.loads(data[start + 1 : slot] + b"}")
                yield info, data[slot + len(marker) : end]
                start = end + 1
            data = data[start:]
            if not chunk:
                if data not in (b"]", b"[]"):
                    raise ValueError("标的清单与行情代码不匹配")
                return


@lru_cache(maxsize=32)
def _index(path, stamp):
    rows = []
    for info, raw in _stored(path):
        # Dates in the internal wire format are always ten ASCII characters.
        first, last = raw.find(b'["'), raw.rfind(b'["')
        if first < 0:
            raise ValueError("标的清单与行情代码不匹配")
        rows.append(
            {**info, "start": raw[first + 2 : first + 12].decode(), "end": raw[last + 2 : last + 12].decode()}
        )
    return rows


@lru_cache(maxsize=16)
def _csv_years(path, stamp):
    with file_lock, np.load(path, allow_pickle=False) as data:
        dates = data["dates"].astype("datetime64[D]")
        close = data["close"]
        activity = data["volume"] if "volume" in data.files else None
    return _years(dates, close, activity)


def _catalog_items():
    items, unavailable = [], []
    datasets = market.datasets(include_drafts=True)
    # A consolidated feed is a new dataset. Keep the old IDs directly readable
    # for saved strategies, but avoid decompressing all their duplicate bars.
    superseded = {
        key
        for data in datasets
        if data.get("provider") and not data.get("draft")
        for key in data.get("supersedes", ())
    }
    for source in datasets:
        key = source["id"]
        if key == "demo" or source.get("custom") or (source.get("provider") and key in superseded):
            continue
        try:
            if key == "daily":
                folder = market.DAILY
                files = ("dates.npy", "codes.npy", "close.npy", "tradable_mask.npy", "volume.npy")
                items.extend(_daily_catalog(folder, tuple(_stamp(folder / f) for f in files if (folder / f).exists())))
            else:
                path = market.csv_path(key).with_suffix(".bars")
                rows = _index(path, _stamp(path))
                panel = path.with_suffix(".npz")
                trends = _csv_years(panel, _stamp(panel))
                if len(rows) != source["count"] or len(trends) != len(rows):
                    raise ValueError("标的清单与行情代码不匹配")
                items.extend({**row, **trend, "source": key, "group": _group(source, row)}
                             for row, trend in zip(rows, trends, strict=True))
        except (ValueError, OSError, EOFError, KeyError, TypeError):
            unavailable.append(key)
    return items, unavailable


def _exclusions():
    try:
        data = json.loads((market.STATE / "stock-library-exclusions.json").read_bytes())
    except FileNotFoundError:
        return set()
    return {(group, code) for group, code in data}


def _library_view(items, unavailable, exclusions):
    visible, excluded_counts = [], {}
    for item in items:
        group, code = item["group"], item["code"]
        if (group, code) in exclusions:
            counts = excluded_counts.setdefault(item["source"], {})
            counts[group] = counts.get(group, 0) + 1
        else:
            visible.append(item)
    return {"items": visible, "unavailable": unavailable, "excludedCounts": excluded_counts}


def catalog():
    """Return the visible stock library and compact charts. Full history is on demand."""
    return _library_view(*_catalog_items(), _exclusions())


def remove(obj):
    """Persist a library exclusion across sources without rewriting market snapshots."""
    picks = obj.get("stocks")
    if set(obj) != {"stocks"} or not isinstance(picks, list) or not 1 <= len(picks) <= 10000:
        raise ValueError("请求格式无效")
    selected = set()
    for pick in picks:
        if not isinstance(pick, dict) or set(pick) != {"source", "code", "group"}:
            raise ValueError("请求格式无效")
        source, code, group = pick["source"], pick["code"], pick["group"]
        if (not isinstance(source, str) or not isinstance(code, str) or not 1 <= len(code) <= 48
                or group not in _LISTING_GROUPS):
            raise ValueError("请求格式无效")
        selected.add((source, group, code))
    items, unavailable = _catalog_items()
    available = {(r["source"], r["group"], r["code"]) for r in items}
    if not selected <= available:
        raise ValueError(_STALE)
    with file_lock:
        exclusions = _exclusions()
        updated = exclusions | {(group, code) for _, group, code in selected}
        if updated != exclusions:
            path = market.STATE / "stock-library-exclusions.json"
            path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
            temp = None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as out:
                    temp = Path(out.name)
                    json.dump(sorted(updated), out, ensure_ascii=False, separators=(",", ":"))
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(temp, path)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
    return _library_view(items, unavailable, updated)


@dataclass
class Series:
    info: dict
    dates: np.ndarray
    values: np.ndarray
    mask: np.ndarray

    def preview(self):
        days = self.dates.astype(str).tolist()
        rows = np.where(np.isfinite(self.values), self.values, None).tolist()
        return {
            **self.info,
            "blocked": [day for day, ok in zip(days, self.mask) if not ok],
            "bars": [[day, *row] for day, row in zip(days, rows)],
        }


def _daily(codes):
    dates, meta, symbols = _daily_index()
    fields = [k for k in market.BASE if k in meta["fields"]]
    arrays = {}
    for field in (*fields, "tradable_mask"):
        path = market.DAILY / (field + ".npy")
        if field == "tradable_mask" and not path.exists():
            continue
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        if data.shape != (len(dates), len(symbols)) or data.dtype.kind not in "fiub":
            raise ValueError("日线字段维度或类型不匹配")
        arrays[field] = data
    for i, code in enumerate(symbols):
        if code not in codes:
            continue
        close = arrays["close"][:, i]
        valid = np.isfinite(close) & (close > 0)
        if not valid.any():
            raise ValueError("标的清单与行情代码不匹配")
        values = np.full((valid.sum(), len(market.BASE)), np.nan)
        for col, field in enumerate(market.BASE):
            if field in arrays:
                values[:, col] = arrays[field][valid, i]
        if "tradable_mask" in arrays:
            mask = arrays["tradable_mask"][valid, i].astype(bool)
        elif "volume" in arrays:
            mask = np.isfinite(values[:, 4]) & (values[:, 4] > 0)
        else:
            mask = np.ones(len(values), dtype=bool)
        info = {"source": "daily", "code": code, "fields": fields, "group": _group(meta, {"code": code})}
        yield Series(info, dates[valid], values, mask)


def _meta(key):
    base = market.csv_path(key)
    with file_lock:
        if not base.with_suffix(".npz").is_file():
            raise FileNotFoundError
        return json.loads(base.with_suffix(".json").read_bytes())


def _read(key, codes=None):
    if key == "daily":
        yield from _daily(codes)
        return
    source = _meta(key)
    if source.get("custom") and codes is not None:
        raise ValueError("请选择个股库中的原始行情")
    for info, raw in _stored(market.csv_path(key).with_suffix(".bars")):
        code = info["code"]
        if codes is not None and code not in codes:
            continue
        bars = json.loads(raw)
        dates = np.asarray([b[0] for b in bars], dtype="datetime64[D]")
        values = np.asarray([b[1:] for b in bars], dtype=float)
        if source.get("custom"):
            blocked = set(info.pop("blocked"))
            mask = np.asarray([b[0] not in blocked for b in bars])
        else:
            fields = [k for k in market.BASE if k in source["fields"]]
            info.update(source=key, fields=fields, group=_group(source, info))
            mask = values[:, 4] > 0 if "volume" in fields else np.ones(len(bars), dtype=bool)
        yield Series(info, dates, values, mask)
        if codes is not None:
            codes.discard(code)
            if not codes:
                return


def detail(source, code):
    if not isinstance(code, str) or not 1 <= len(code) <= 48:
        raise ValueError("标的代码维度或类型无效")
    item = next(_read(source, {code}), None)
    if item is None:
        raise FileNotFoundError
    return item.preview()


def check_revision(key, revision):
    current = _meta(key)
    if not current.get("custom") or current.get("revision") != revision:
        raise ValueError(_STALE)
    return current


def _check_target(key, name, revision):
    if revision is not None:
        check_revision(key, revision)
    elif market.csv_path(key).with_suffix(".json").exists():
        raise ValueError(_STALE)
    for ds in market.datasets(include_drafts=True):
        if ds["id"] != key and ds["name"].casefold() == name.casefold():
            raise ValueError("数据集名称已存在，请换一个名称")


def _selection(add, remove):
    if not isinstance(add, list) or not isinstance(remove, list) or len(add) > 10000 or len(remove) > 10000:
        raise ValueError("请求格式无效")
    if any(not isinstance(c, str) or not c for c in remove) or len(set(remove)) != len(remove):
        raise ValueError("请求格式无效")
    grouped = defaultdict(set)
    seen = set()
    for pick in add:
        if not isinstance(pick, dict) or set(pick) != {"source", "code"}:
            raise ValueError("请求格式无效")
        key, code = pick["source"], pick["code"]
        if key != "daily":
            market.csv_path(key)
        if not isinstance(code, str) or not 1 <= len(code) <= 48 or code in seen:
            raise ValueError("每个代码只能添加一次")
        grouped[key].add(code)
        seen.add(code)
    return grouped, seen


def save(obj, lock_target):
    """Stage the whole snapshot before checking the revision and active jobs at commit."""
    if set(obj) - {"name", "id", "revision", "add", "remove"}:
        raise ValueError("请求格式无效")
    add, remove = obj.get("add", []), obj.get("remove", [])
    grouped, requested = _selection(add, remove)
    revision = obj.get("revision")
    editing = "id" in obj
    if editing:
        key = obj["id"]
        if not isinstance(revision, str) or not revision:
            raise ValueError(_STALE)
        previous = _meta(key)
        name = market.dataset_name(obj.get("name", previous["name"]))
    else:
        if "revision" in obj or remove:
            raise ValueError("请求格式无效")
        key = "csv-" + secrets.token_hex(10)
        name = market.dataset_name(obj.get("name"))
    _check_target(key, name, revision)
    members, days = {}, set()
    removed = set(remove)

    def include(row):
        code = row.info["code"]
        if code in members:
            raise ValueError("每个代码只能添加一次")
        members[code] = row
        days.update(row.dates.view("i8").tolist())
        if len(members) > 10000 or len(days) > 5000 or len(members) * len(days) > _MAX_CELLS:
            raise ValueError(_TOO_LARGE)

    if editing:
        count = 0
        for row in _read(key):
            count += 1
            code = row.info["code"]
            if code in removed:
                removed.remove(code)
            else:
                include(row)
        if removed or count != previous["count"]:
            raise ValueError(_STALE)
    additions = set()
    for source, codes in grouped.items():
        for row in _read(source, codes):
            include(row)
            additions.add((row.info["group"], row.info["code"]))
            requested.discard(row.info["code"])
    if requested:
        raise ValueError("标的清单与行情代码不匹配")

    dates = np.array(sorted(days), dtype="datetime64[D]")
    fields = [k for k in market.BASE if members and all(k in m.info["fields"] for m in members.values())]
    shape = (len(days), len(members))
    panels = {k: np.full(shape, np.nan, dtype=np.float64) for k in fields}
    panels["tradable_mask"] = np.zeros(shape, dtype=bool)
    ordered = [members[code] for code in sorted(members)]
    for col, member in enumerate(ordered):
        index = np.searchsorted(dates, member.dates)
        panels["tradable_mask"][index, col] = member.mask
        for field in fields:
            panels[field][index, col] = member.values[:, market.BASE.index(field)]
    rows = sum(len(m.dates) for m in ordered)
    meta = market.saved_meta(key, name, dates, len(ordered), fields, rows)
    meta.update(custom=True, revision=secrets.token_hex(10))

    def guard():
        def check():
            _check_target(key, name, revision)
            if additions and additions & _exclusions():
                raise ValueError(_STALE)

        return lock_target(key, check)

    return market.store_csv(meta, dates, panels, (m.preview() for m in ordered), guard=guard)
