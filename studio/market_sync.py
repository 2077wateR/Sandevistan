"""Explicit daily-data replication. The local receipt contains hashes, never prices."""
import json
import os
import re
import tempfile
from hashlib import sha256
from pathlib import Path
from time import time

import numpy as np

from . import devices, market

_NAMES = ("dates", "codes", *market.FIELDS, "tradable_mask")
_STALE = "本机行情已变化，请重新同步后再使用远端副本"


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def slot(node):
    # Stable across renames. No host, user name or client path reaches the filesystem.
    return _digest(["studio-daily-v1", node["id"], node["host"], node["port"],
                    devices.node_platform(node)])[:32]


def _path(key):
    if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
        raise ValueError("远端行情标识无效")
    return market.STATE / "daily-replicas" / (key + ".json")


def _stamp():
    entries = []
    for name in _NAMES:
        try:
            stat = (market.DAILY / (name + ".npy")).stat()
        except FileNotFoundError:
            continue
        entries.append((name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return _digest(entries)


def _source():
    stamp = _stamp()
    dates, meta = market.daily_data()
    if dates.ndim != 1:
        raise ValueError("日线日期维度不匹配")
    n, t = meta["count"], meta["days"]
    arrays = {"dates": dates.view("<i8")}
    if n > 8192:
        raise ValueError("轻量运行包最多支持 8192 个标的")
    for name in _NAMES[1:]:
        path = market.DAILY / (name + ".npy")
        if not path.is_file():
            continue
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if name == "codes":
            if a.shape != (n,) or a.dtype.kind not in "USiu" or a.itemsize > 1024:
                raise ValueError("标的代码维度或类型无效")
        elif a.shape != (t, n) or a.dtype.kind not in "fiub":
            raise ValueError("日线字段维度或类型不匹配")
        arrays[name] = a
    if stamp != _stamp():
        raise ValueError(_STALE)
    # Numeric inputs use exactly the same float32 and bool layout as load_market.
    layout = {name: (t, n * 4) for name in meta["fields"]}
    layout.update(dates=(t, 8), fwd=(t - 1, n * 4), mask=(t, n))
    if "codes" in arrays:
        layout["codes"] = n, arrays["codes"].itemsize
    size = sum(height * step for height, step in layout.values())
    return meta | {"stamp": stamp, "size": size}, arrays, layout


def source_info():
    return _source()[0]


def _forward(arrays, start, stop):
    close = arrays["close"][start:stop + 1].astype("<f4", copy=False)
    with np.errstate(all="ignore"):
        forward = close[1:] / close[:-1] - np.float32(1)
        forward[~np.isfinite(forward) | (close[:-1] <= 0)] = np.nan
    return forward


def _rows(arrays, name, start, stop):
    if name in ("dates", "codes"):
        return arrays[name][start:stop]
    if name in arrays:
        return arrays[name][start:stop].astype("<f4", copy=False)
    if name == "mask":
        close = arrays["close"][start:stop].astype("<f4", copy=False)
        mask = np.isfinite(close) & (close > 0)
        if "tradable_mask" in arrays:
            mask &= arrays["tradable_mask"][start:stop].astype(bool, copy=False)
        elif "volume" in arrays:
            volume = arrays["volume"][start:stop].astype("<f4", copy=False)
            mask &= np.isfinite(volume) & (volume > 0)
        return mask
    if name == "fwd":
        return _forward(arrays, start, stop)
    if name == "returns":
        if start:
            return _forward(arrays, start - 1, stop - 1)
        result = np.full((stop, arrays["close"].shape[1]), np.nan, dtype="<f4")
        result[1:] = _forward(arrays, 0, stop - 1)
        return result
    if name == "vwap":
        volume = arrays["volume"][start:stop].astype("<f4", copy=False)
        amount = arrays["amount"][start:stop].astype("<f4", copy=False)
        with np.errstate(all="ignore"):
            return np.where(volume > 0, amount / volume, np.float32(np.nan))
    raise ValueError("未知的行情字段")


def receipt(key):
    try:
        obj = json.loads(_path(key).read_bytes())
        if (not isinstance(obj["blocks"], dict) or _digest(obj["blocks"]) != obj["version"]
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


def transfer(worker, key, action, stamp, progress=None):
    """Caller already validated endpoint, physical device and the user's confirmation."""
    from sandevistan._remote_market import Snapshot, block_rows, clear

    path = _path(key)
    if action == "clear":
        # Remove the receipt under the remote writer lock, before deleting
        # any block. An interrupted clear must never leave a usable receipt.
        clear(worker, key, lambda: path.unlink(missing_ok=True))
        return {"size": 0, "uploaded": 0}
    if action not in ("verify", "sync"):
        raise ValueError("无效的行情操作")
    info, arrays, layout = _source()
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
    if _stamp() != stamp:
        raise ValueError(_STALE)
    result = {"size": processed, "version": _digest(blocks), "checked": int(time())}
    _publish(key, result | {"blocks": blocks, "stamp": stamp, "derived": "returns" not in arrays})
    if action == "sync":
        # Keep the previous version intact until every new block is verified
        # on disk and the controller has atomically published its new receipt.
        reader.commit()
    return result | {"uploaded": uploaded}


def attach(worker, package):
    from sandevistan._remote_market import DailyReader

    key = package["marketSlot"]
    saved = receipt(key)
    if not saved or saved["stamp"] != _stamp() or package["marketVersion"] != saved["version"]:
        raise ValueError(_STALE)
    worker.daily = DailyReader(worker, key, saved["blocks"], saved["version"], derived_returns=saved["derived"])
