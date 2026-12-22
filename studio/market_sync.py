"""Explicit daily-data replication. The local receipt contains hashes, never prices."""
import json
import os
import re
import tempfile
from hashlib import sha256
from pathlib import Path
from time import time
from zipfile import BadZipFile

import numpy as np

from . import devices, market

_NAMES = ("dates", "codes", *market.FIELDS, "tradable_mask")
_STALE = "本机行情已变化，请重新同步后再使用远端副本"
_MAX_SYMBOLS = 8191


class MarketTooWide(ValueError):
    """A valid local dataset exceeds the native worker's symbol limit."""


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_dataset(dataset):
    if dataset not in ("daily", "demo"):
        market.csv_path(dataset)  # Validates the ID before it can affect any path.


def slot(node, dataset="daily"):
    # Keep the original daily directory and all previously verified receipts.
    check_dataset(dataset)
    parts = ["studio-daily-v1", node["id"], node["host"], node["port"], devices.node_platform(node)]
    if dataset != "daily":
        parts.append(dataset)
    return _digest(parts)[:32]


def _version(dataset, blocks):
    return _digest(blocks if dataset == "daily" else [dataset, blocks])


def _path(key):
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError("远端行情标识无效")
    return market.STATE / "daily-replicas" / (key + ".json")


def _stamp(dataset="daily"):
    if dataset == "demo":
        return _digest(["demo-fp64-v2", market.DEMO_SEED, market.demo_meta()])
    if dataset == "daily":
        files = [(name, market.DAILY / (name + ".npy")) for name in _NAMES]
    else:
        base = market.csv_path(dataset)
        files = [(dataset + ext, base.with_suffix(ext)) for ext in (".json", ".npz", ".bars")]
    entries = []
    for name, path in files:
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue
        entries.append((name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return _digest(["studio-fp64-v2", entries])


def _daily():
    dates, meta = market.daily_data()
    arrays = {}
    for name in _NAMES[1:]:
        path = market.DAILY / (name + ".npy")
        if path.is_file():
            arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
    return dates, meta, arrays


def _saved(dataset, load):
    # Polling reads only the calendar. A sync also restores original numeric
    # values from legacy archives, without sending instrument metadata.
    base = market.csv_path(dataset)
    with market.file_lock:
        meta = json.loads(base.with_suffix(".json").read_bytes())
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as data:
            dates = data["dates"]
            fields = [name for name in market.BASE if name in data.files]
            derived = ["returns"]
            if "amount" in fields and "volume" in fields:
                derived.append("vwap")
            if (dates.dtype != np.dtype("datetime64[D]") or dates.ndim != 1 or "close" not in fields
                    or not isinstance(meta, dict) or meta.get("id") != dataset
                    or type(meta.get("count")) is not int or not isinstance(meta.get("name"), str)
                    or meta.get("fields") != fields + derived):
                raise ValueError("日线字段维度或类型不匹配")
            expected = market.dataset_meta(
                dataset, meta["name"], dates, meta["count"], meta["fields"],
                min_count=1 if market.single_instrument(meta) else 2,
            )
            if any(meta.get(k) != v for k, v in expected.items()):
                raise ValueError("日线日期维度不匹配")
            arrays = {}
            if load and meta["count"] <= _MAX_SYMBOLS:
                arrays = market.saved_panels(dataset, data, dates, meta["count"], fields)
    return dates, meta, arrays


def _demo(load):
    arrays = {}
    if load:
        import torch

        if not torch.cuda.is_available():
            raise ValueError("模拟行情需要 CUDA 显卡")
        arrays = {name: value.cpu().numpy() for name, value in market.demo(torch.device("cuda")).items()}
    return market.DEMO_DATES, market.demo_meta(), arrays


def require_supported_width(count):
    if count > _MAX_SYMBOLS:
        raise MarketTooWide(
            f"当前股票池有 {count:,} 只标的。远端 FP64 回测要求少于 8,192 只"
            "（最多 8,191 只），请选择更小的股票池或使用本机 GPU。"
        )


def check_backtest_width(dataset):
    try:
        if dataset == "daily":
            meta = market.daily_data()[1]
        elif dataset == "demo":
            meta = market.demo_meta()
        else:
            meta = market.saved_dataset(market.csv_path(dataset), signals=True)
        count = meta["count"]
    except (OSError, ValueError, KeyError, TypeError):
        # Missing or invalid data keeps the existing validation path.
        return
    if type(count) is int:
        require_supported_width(count)


def _source(dataset="daily", *, load=True):
    stamp = _stamp(dataset)
    if dataset == "daily":
        dates, meta, arrays = _daily()
    elif dataset == "demo":
        dates, meta, arrays = _demo(load)
    else:
        try:
            dates, meta, arrays = _saved(dataset, load)
        except (BadZipFile, EOFError, KeyError, TypeError):
            raise ValueError("本机没有可同步的日线行情，请检查数据目录和各字段维度") from None
    if dates.ndim != 1:
        raise ValueError("日线日期维度不匹配")
    n, t = meta["count"], meta["days"]
    require_supported_width(n)
    for name, a in arrays.items():
        if name == "codes":
            if a.shape != (n,) or a.dtype.kind not in "USiu" or a.itemsize > 1024:
                raise ValueError("标的代码维度或类型无效")
        elif a.shape != (t, n) or a.dtype.kind not in "fiub":
            raise ValueError("日线字段维度或类型不匹配")
    arrays["dates"] = dates.view("<i8")
    if stamp != _stamp(dataset):
        raise ValueError(_STALE)
    # Numeric inputs use exactly the same float64 and bool layout as load_market.
    layout = {name: (t, n * 8) for name in meta["fields"]}
    layout.update(dates=(t, 8), fwd=(t - 1, n * 8), mask=(t, n))
    if "codes" in arrays:
        layout["codes"] = n, arrays["codes"].itemsize
    size = sum(height * step for height, step in layout.values())
    return meta | {"stamp": stamp, "size": size}, arrays, layout


def source_info(dataset="daily"):
    return _source(dataset, load=False)[0]


def _forward(arrays, start, stop):
    close = arrays["close"][start:stop + 1].astype("<f8", copy=False)
    with np.errstate(all="ignore"):
        forward = close[1:] / close[:-1] - np.float64(1)
        forward[~np.isfinite(forward) | (close[:-1] <= 0)] = np.nan
    return forward


def _rows(arrays, name, start, stop):
    if name in ("dates", "codes"):
        return arrays[name][start:stop]
    if name in arrays:
        return arrays[name][start:stop].astype("<f8", copy=False)
    if name == "mask":
        close = arrays["close"][start:stop].astype("<f8", copy=False)
        mask = np.isfinite(close) & (close > 0)
        if "tradable_mask" in arrays:
            mask &= arrays["tradable_mask"][start:stop].astype(bool, copy=False)
        elif "volume" in arrays:
            volume = arrays["volume"][start:stop].astype("<f8", copy=False)
            mask &= np.isfinite(volume) & (volume > 0)
        return mask
    if name == "fwd":
        return _forward(arrays, start, stop)
    if name == "returns":
        if start:
            return _forward(arrays, start - 1, stop - 1)
        result = np.full((stop, arrays["close"].shape[1]), np.nan, dtype="<f8")
        result[1:] = _forward(arrays, 0, stop - 1)
        return result
    if name == "vwap":
        volume = arrays["volume"][start:stop].astype("<f8", copy=False)
        amount = arrays["amount"][start:stop].astype("<f8", copy=False)
        with np.errstate(all="ignore"):
            return np.where(volume > 0, amount / volume, np.float64(np.nan))
    raise ValueError("未知的行情字段")


def receipt(key):
    try:
        obj = json.loads(_path(key).read_bytes())
        dataset = obj.get("dataset", "daily") if isinstance(obj, dict) else None
        check_dataset(dataset)
        if (not isinstance(obj["blocks"], dict) or _version(dataset, obj["blocks"]) != obj["version"]
                or not isinstance(obj["derived"], bool) or not isinstance(obj["stamp"], str)
                or type(obj["size"]) is not int or obj["size"] < 1
                or type(obj["checked"]) is not int or not 0 < obj["checked"] < 253402300800):
            raise ValueError
        return obj
    except FileNotFoundError:
        return None
    except (ValueError, TypeError, KeyError, UnicodeError):
        raise ValueError("本机同步记录损坏，请重新同步") from None


def _publish(key, record):
    path = _path(key)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as out:
            tmp = Path(out.name)
            json.dump(record, out, separators=(",", ":"))
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def transfer(worker, key, action, stamp, progress=None, *, dataset="daily"):
    """Caller already validated endpoint, physical device and the user's confirmation."""
    from sandevistan._remote_market import Snapshot, block_rows, clear

    check_dataset(dataset)
    path = _path(key)
    if action == "clear":
        # Remove the receipt under the remote writer lock, before deleting
        # any block. An interrupted clear must never leave a usable receipt.
        clear(worker, key, lambda: path.unlink(missing_ok=True))
        return {"size": 0, "uploaded": 0}
    if action not in ("verify", "sync"):
        raise ValueError("无效的行情操作")
    info, arrays, layout = _source(dataset)
    if stamp != info["stamp"]:
        raise ValueError(_STALE)
    try:
        previous = receipt(key) or {}
    except ValueError:
        previous = {}
    reader = Snapshot(worker, key, verify=action == "verify")
    blocks = {}
    processed = 0
    for name, (count, step) in layout.items():
        height = block_rows(step)
        old = previous.get("blocks", {}).get(name, [])
        blocks[name] = []
        for i, first in enumerate(range(0, count, height)):
            raw = np.ascontiguousarray(_rows(arrays, name, first, min(count, first + height)))
            item = reader.add(raw, step, old[i] if i < len(old) else None)
            blocks[name].append(item)
            processed += item["size"]
        uploaded = reader.flush()
        if progress:
            progress(processed, uploaded)
    if processed != info["size"]:
        raise ValueError("实际行情大小不匹配")
    try:
        reader.verify()
    except ValueError:
        # Preserve row hashes for a subsequent repair but block new jobs.
        if previous.get("stamp") == stamp:
            _publish(key, previous | {"stamp": ""})
        raise
    if _stamp(dataset) != stamp:
        raise ValueError(_STALE)
    result = {"size": processed, "version": _version(dataset, blocks), "checked": int(time())}
    _publish(key, result | {"dataset": dataset, "blocks": blocks, "stamp": stamp, "derived": "returns" not in arrays})
    if action == "sync":
        # Keep the previous version intact until every new block is verified
        # on disk and the controller has atomically published its new receipt.
        reader.commit()
    return result | {"uploaded": uploaded}


def confirmed(key, dataset, version):
    saved = receipt(key)
    if (not saved or saved.get("dataset", "daily") != dataset or version != saved["version"]
            or saved["stamp"] != _stamp(dataset)):
        raise ValueError("远端行情版本已变化，请重新同步后再回测")
    return saved


def attach(worker, package, dataset="daily"):
    from sandevistan._remote_market import DailyReader

    key = package["marketSlot"]
    saved = confirmed(key, dataset, package["marketVersion"])
    worker.daily = DailyReader(worker, key, saved["blocks"], saved["version"], derived_returns=saved["derived"])
