"""On-demand GPU replay for a single verified window, persisted with its report."""

import json
import os
import subprocess
import sys
import threading
import zlib
from contextlib import closing

import numpy as np

from . import engine, market, parallel, stream_store
from .jobs import run_path

_REPLAY = threading.Lock()
_FP64_RECORDS = b"SDVTRD02"
_LEGACY_RECORD = np.dtype([
    ("asset", "<i4"), ("begin", "<i4"), ("end", "<i4"), ("reason", "u1"),
    ("buy", "<f4"), ("mark", "<f4"), ("net", "<f8"),
])
_RECORD = np.dtype(_LEGACY_RECORD.descr[:4] + [("buy", "<f8"), ("mark", "<f8"), ("net", "<f8")])
_MISMATCH = "成交明细与原回测不一致，请核对行情和工作台版本"
_MISSING = "原行情已变化或不可用，无法生成这组成交明细"
_REASONS = ("open", "buy", "sell", "stop_loss", "take_profit", "max_hold_days")


def _identity(db, window, index):
    meta = stream_store._info(db)
    if meta["config"]["mode"] != "signals":
        raise ValueError("只有条件交易报告包含成交明细")
    stream_store._index(index, meta["count"])
    stream_store._index(window, len(market.requested_ranges(meta["config"])))
    return meta


def _pack(result, data, start, fee):
    """Pair actual fills on CUDA in asset order. Append one mark per open lot."""
    import torch

    actions = result.events[0]
    days = len(actions)
    prices = torch.cat((data.close[start:], data.terminal))
    by_asset = actions.T.contiguous()
    entries = (by_asset == 1).nonzero()
    exits = by_asset >= 2
    outstanding = (by_asset == 1).sum(1) - exits.sum(1)
    ends = torch.cat((exits, outstanding[:, None] == 1), dim=1).nonzero()
    if len(entries) != len(ends) or not torch.equal(entries[:, 0], ends[:, 0]):
        raise ValueError(_MISMATCH)
    asset, begin = entries.unbind(1)
    end = ends[:, 1]
    # Stable order within a day is the original market column order.
    order = torch.argsort(begin, descending=True, stable=True)
    asset, begin, end = asset[order], begin[order], end[order]
    closed = end < days
    valid = prices.isfinite() & (prices > 0)
    last = torch.where(valid, torch.arange(days + 1, device=prices.device)[:, None], 0).amax(0)
    entry = prices[begin, asset]
    mark = prices[torch.where(closed, end, last[asset]), asset]
    reason = torch.where(closed, actions[end.clamp_max(days - 1), asset], 0)
    amount = mark.double()
    net = torch.where(closed, amount * (1 - fee), amount) / (entry.double() * (1 + fee)) - 1
    if not net.isfinite().all() or not (end > begin).all():
        raise ValueError(_MISMATCH)
    records = np.empty(len(entries), dtype=_RECORD)
    for name, col in zip(_RECORD.names, (asset, begin, end, reason, entry, mark, net), strict=True):
        records[name] = col.cpu().numpy()
    return _FP64_RECORDS + zlib.compress(records.tobytes(), level=1)


def _verify(row, expected):
    if row["params"] != expected["params"]:
        raise ValueError(_MISMATCH)
    for name in ("gain", "draw", "daily", "turnover"):
        if not np.allclose(row["curves"][name], expected["curves"][name], rtol=1e-10, atol=1e-12):
            raise ValueError(_MISMATCH)
    for name in stream_store.TRADE_FIELDS:
        a, b = row["metrics"][name], expected["metrics"][name]
        if a != b and (None in (a, b) or not np.isclose(a, b, rtol=1e-10, atol=1e-12)):
            raise ValueError(_MISMATCH)


def _generate(path, window, index):
    import torch

    with stream_store.reader(path) as db:
        meta = _identity(db, window, index)
        expected = stream_store.detail(db, window, index)
        fingerprint = db.execute("SELECT fingerprint FROM windows WHERE w=?", (window,)).fetchone()[0]
    config = meta["config"]
    cfg = config | market.requested_ranges(config)[window] | {"extraRanges": []}
    formula = engine.validate(cfg, stream=True)
    ordinals = [d["ordinal"] for d in meta.get("devices", []) if d["node"] is None]
    ordinal = next((i for i in (*ordinals, *range(torch.cuda.device_count()))
                    if i < torch.cuda.device_count() and engine.supports_cuda(torch.cuda.get_device_capability(i))), None)
    if ordinal is None:
        raise ValueError("首次生成成交明细需要本机 CUDA 显卡")
    device = torch.device("cuda", ordinal)
    with torch.no_grad(), torch.cuda.device(device):
        try:
            source = next(market.load_market(cfg, formula, device))
        except (OSError, ValueError, KeyError):
            raise ValueError(_MISSING) from None
        if parallel.fingerprint(source) != fingerprint:
            raise ValueError(_MISSING)
        captured = []

        def capture(result, data):
            captured.append(_pack(result, data, source["offset"], cfg["feeBps"] / 10000))

        result = engine._evaluate_window(
            cfg, formula, source, device, None, lambda *_: None, None, (engine.batches(formula, [index]),),
            lambda *_: None, capture=capture,
        )
        _verify(result["rows"][0], expected)
    with closing(stream_store._open(path)) as db, db:
        # Do not publish on a stale file after deletion/replacement.
        if _identity(db, window, index)["id"] != meta["id"]:
            raise ValueError(_MISMATCH)
        db.execute("INSERT OR IGNORE INTO trades VALUES(?,?,?,?)",
                   (window, index, json.dumps(source["codes"]), captured[0]))


def generate(scheduler, identifier, window, index):
    """Keep CUDA out of the web process. Never contact a remote host for a report read."""
    with scheduler.lock:
        if scheduler.active or scheduler.replaying or scheduler._closed:
            raise ValueError("请等当前任务结束后再生成成交明细")
        scheduler._take_idle()
        scheduler.replaying = identifier
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "studio.trades", identifier, str(window), str(index)],
            cwd=market.ROOT, env={**os.environ, "SDV_STUDIO_HOME": str(market.STATE),
                                  "SDV_STUDIO_DAILY": str(market.DAILY)},
            capture_output=True, timeout=180, check=False,
        )
        if proc.returncode:
            message = proc.stdout.decode("utf-8", errors="replace").strip()
            if proc.returncode == 2 and message:
                raise ValueError(message[:300])
            raise ValueError("生成成交明细失败，请检查本机 CUDA 环境")
    except subprocess.TimeoutExpired:
        raise ValueError("生成成交明细超时，请重试") from None
    finally:
        with scheduler.lock:
            scheduler.replaying = None


def _read(db, window, index):
    row = db.execute(
        "SELECT codes,records,calendar FROM trades JOIN windows USING(w) WHERE w=? AND i=?", (window, index),
    ).fetchone()
    if row is None:
        return None
    dates = json.loads(row[2])
    blob = row[1]
    dtype = _RECORD if blob.startswith(_FP64_RECORDS) else _LEGACY_RECORD
    records = np.frombuffer(zlib.decompress(blob.removeprefix(_FP64_RECORDS)), dtype)
    return json.loads(row[0]), [dates["baseDate"], *dates["dates"]], records


def _rows(codes, dates, records):
    for asset, start, end, reason, buy, mark, net in records:
        yield {
            "code": codes[asset], "entryDate": dates[start], "exitDate": dates[end] if reason else None,
            "entryPrice": float(buy), "markPrice": float(mark), "days": int(end - start),
            "reason": _REASONS[reason], "net": float(net),
        }


def page(scheduler, query):
    identifier, window, index = query["id"], query["window"], query["index"]
    path = run_path(identifier).with_suffix(".sqlite")
    offset, limit = query.get("offset", 0), query.get("limit", 20)
    status, search = query.get("status", "all"), query.get("search", "")
    if (type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 64
            or status not in ("all", "closed", "open") or not isinstance(search, str) or len(search) > 64):
        raise ValueError("成交明细筛选或分页参数无效")
    with stream_store.reader(path) as db:
        _identity(db, window, index)
        loaded = _read(db, window, index)
        if loaded is None:
            stream_store.detail(db, window, index)
    if loaded is None:
        # A filter change can abort the browser request while CUDA is still replaying.
        # Recheck the cache after waiting, without holding a database or scheduler lock.
        with _REPLAY:
            with stream_store.reader(path) as db:
                loaded = _read(db, window, index)
            if loaded is None:
                generate(scheduler, identifier, window, index)
                with stream_store.reader(path) as db:
                    loaded = _read(db, window, index)
        if loaded is None:
            raise ValueError(_MISMATCH)
    codes, dates, rows = loaded
    if status != "all":
        rows = rows[(rows["reason"] == 0) == (status == "open")]
    term = search.strip().casefold()
    if term:
        matching = np.array([term in c.casefold() for c in codes], dtype=bool)
        rows = rows[matching[rows["asset"]]]
    offset = min(offset, max(0, len(rows) - 1) // limit * limit)
    return {"rows": list(_rows(codes, dates, rows[offset:offset + limit])), "count": len(rows),
            "offset": offset, "asOf": dates[-1]}


def export_rows(db, window, index):
    _identity(db, window, index)
    loaded = _read(db, window, index)
    if loaded is None:
        raise ValueError("请先查看该组合的成交明细")
    yield ["combination", "window", "code", "entry_date", "exit_date", "entry_price", "exit_or_mark",
           "held_days", "reason", "net_return", "as_of"]
    for row in _rows(*loaded):
        code = row["code"]
        if code.lstrip().startswith(("=", "+", "-", "@")):
            code = "'" + code
        yield [index + 1, window + 1, code, row["entryDate"], row["exitDate"], row["entryPrice"],
               row["markPrice"], row["days"], row["reason"], row["net"], loaded[1][-1]]


if __name__ == "__main__":
    try:
        _generate(run_path(sys.argv[1]).with_suffix(".sqlite"), int(sys.argv[2]), int(sys.argv[3]))
    except (ValueError, FileNotFoundError) as exc:
        sys.stdout.buffer.write(str(exc).encode("utf-8"))
        sys.exit(2)
