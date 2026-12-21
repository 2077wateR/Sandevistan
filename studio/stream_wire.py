"""Versioned curve frames on the controller's private worker pipes only."""

import json

import numpy as np

from .stream_store import CURVES

# Older workers ignore the opt-in and keep emitting ordinary JSON lines.
FORMAT_ENV = "SDV_STUDIO_CURVE_PIPE"
FORMAT = "f64le-v1"
_DTYPE = np.dtype("<f8")
_MAX_BYTES = 64 << 20


def _size(batch, days):
    if not isinstance(batch, list) or not 1 <= len(batch) <= 32 or days < 2:
        raise ValueError("显卡返回的批次无效")
    size = len(batch) * len(CURVES) * days * _DTYPE.itemsize
    if size > _MAX_BYTES:
        raise ValueError("显卡返回的逐日结果过大")
    return size


def write_batch(pipe, batch):
    """One JSON metadata line followed by row-major curves. NaN represents a missing point."""
    days = len(batch[0]["curves"]["gain"])
    size = _size(batch, days)
    values = np.asarray([[r["curves"][key] for key in CURVES] for r in batch], dtype=_DTYPE)
    if values.shape != (len(batch), len(CURVES), days):
        raise ValueError("显卡返回的逐日结果无效")
    # Match the JSON worker's conversion of non-finite values to null.
    values[~np.isfinite(values)] = np.nan
    rows = [{k: v for k, v in r.items() if k != "curves"} for r in batch]
    header = {"batch": rows, "curveFormat": FORMAT, "curveBytes": size}
    line = json.dumps(header, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    pipe.write(line.encode("utf-8") + b"\n")
    pipe.write(memoryview(values).cast("B"))
    pipe.flush()


def read_batch(pipe, event, days):
    """Check the registered calendar before reading or allocating the binary payload."""
    if (event.keys() != {"batch", "curveFormat", "curveBytes"} or event["curveFormat"] != FORMAT
            or type(event["curveBytes"]) is not int):
        raise ValueError("显卡返回的曲线格式无效")
    rows = event["batch"]
    size = _size(rows, days)
    if event["curveBytes"] != size or any(not isinstance(r, dict) or "curves" in r for r in rows):
        raise ValueError("显卡返回的曲线长度或内容无效")
    raw = pipe.read(size)
    if len(raw) != size:
        raise ValueError("显卡返回的逐日结果不完整")
    values = np.frombuffer(raw, dtype=_DTYPE).reshape(len(rows), len(CURVES), days)
    if np.isinf(values).any():
        raise ValueError("显卡返回的逐日结果无效")
    for row, curves in zip(rows, values, strict=True):
        row["curves"] = dict(zip(CURVES, curves, strict=True))
    return {"batch": rows}
