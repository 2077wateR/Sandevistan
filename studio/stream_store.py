"""One local, restartable SQLite report per grid. Never join curves into a ranking query."""

import json
import math
import re
import sqlite3
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from itertools import chain

import numpy as np

from . import parallel, risk_free
from .market import requested_ranges

CURVES = ("gain", "draw", "daily", "turnover", "ic", "rankIc")
FIELDS = (
    "total", "annual_return", "sharpe", "max_drawdown", "win_rate", "annual_vol", "calmar",
    "avg_turnover", "ic_mean", "icir", "ic_std", "ic_win_rate", "valid_days", "rank_ic_mean",
    "rank_icir", "rank_ic_std", "rank_ic_win_rate", "rank_valid_days",
)
PAGE_SIZE = 64
TRADE_FIELDS = ("trade_count", "trade_win_rate", "payoff_ratio", "avg_hold_days", "open_positions")
# Keep the path literal identical to the expression index. Never interpolate a
# user-provided JSON path. Other metrics still use the parameterized fallback.
_SORT_COLUMNS = {
    "id": "i", "total": "total", "sharpe": "sharpe", "ic_mean": "ic",
    "max_drawdown": "json_extract(metrics,'$.max_drawdown')",
    "rank_ic_mean": "json_extract(metrics,'$.rank_ic_mean')",
}
_EXTRA_SORTS = ("total", "max_drawdown", "rank_ic_mean")
SCHEMA = """
CREATE TABLE report (id INTEGER PRIMARY KEY CHECK(id=1), info TEXT NOT NULL);
CREATE TABLE windows (
    w INTEGER PRIMARY KEY, fingerprint TEXT NOT NULL, calendar TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE ranking (
    w INTEGER NOT NULL, i INTEGER NOT NULL, params TEXT NOT NULL, metrics TEXT NOT NULL,
    sharpe REAL, ic REAL, total REAL, preview TEXT NOT NULL, PRIMARY KEY(w,i)
) WITHOUT ROWID;
CREATE INDEX by_sharpe ON ranking(w,sharpe DESC,i);
CREATE INDEX by_ic ON ranking(w,ic DESC,i);
CREATE TABLE details (w INTEGER NOT NULL, i INTEGER NOT NULL, periods TEXT NOT NULL,
    curves BLOB NOT NULL, PRIMARY KEY(w,i)) WITHOUT ROWID;
CREATE TABLE trades (w INTEGER NOT NULL, i INTEGER NOT NULL, codes TEXT NOT NULL,
    records BLOB NOT NULL, PRIMARY KEY(w,i)) WITHOUT ROWID;
PRAGMA user_version=1;
"""


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _index(value, stop):
    if type(value) is not int or not 0 <= value < stop:
        raise ValueError("回测结果索引无效")
    return value


def _open(path, *, create=False):
    if not create and not path.is_file():
        raise FileNotFoundError
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True, timeout=10, check_same_thread=False)
    try:
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-4096")
        if not create and db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("无法读取此版本的回测记录")
        return db
    except Exception:
        db.close()
        raise


@contextmanager
def reader(path):
    """Use a single snapshot for counts, positions and results even while more rows arrive."""
    with closing(_open(path)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        yield db


def _info(db):
    record = db.execute("SELECT info FROM report WHERE id=1").fetchone()
    if not record:
        raise ValueError("断点记录不完整")
    return json.loads(record[0])


def _counts(db, info):
    counts = [0] * len(requested_ranges(info["config"]))
    for w, n in db.execute("SELECT w,done FROM windows"):
        counts[w] = n
    return counts


def summary(db):
    info = _info(db)
    counts = _counts(db, info)
    best = db.execute("SELECT i,params,metrics FROM ranking WHERE w=0 ORDER BY sharpe DESC,i LIMIT 1").fetchone()
    return info | {
        "counts": counts, "done": sum(counts), "total": info["count"] * len(counts),
        "bestId": best[0] if best else None,
        "params": json.loads(best[1]) if best else {},
        "best": json.loads(best[2]) if best else dict.fromkeys(FIELDS),
    }


def _pack(row):
    if "curves" not in row:
        return b""
    # Preserve input float64 values and missing points. Never downsample stored curves.
    values = np.asarray([row["curves"][name] for name in CURVES], dtype="<f8")
    if np.isinf(values).any():
        raise ValueError("显卡返回的逐日结果无效")
    return zlib.compress(values, level=1)


def _pack_block(rows):
    return [_pack(row) for row in rows]


def _unpack(blob, days):
    values = np.frombuffer(zlib.decompress(blob), dtype="<f8").reshape(len(CURVES), days)
    return {k: [v if math.isfinite(v) else None for v in vs] for k, vs in zip(CURVES, values.tolist())}


def _preview(row):
    if "curves" not in row:
        return row["preview"]
    gains = row["curves"]["gain"]
    sampled = [gains[i * (len(gains) - 1) // 31] for i in range(32)] if len(gains) > 32 else gains
    if isinstance(gains, np.ndarray):
        return [float(v) if math.isfinite(v) else None for v in sampled]
    return sampled


class Store:
    """The controller serializes all mutations. Incomplete databases are checkpoints by default."""

    def __init__(self, path, identifier, cfg, combos, *, resume):
        self.path = path
        self._compressors = None
        self.cfg = cfg
        self.combos = combos
        self.windows = requested_ranges(cfg)
        self.parts = {}
        if not resume:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(mode=0o600, exist_ok=False)
        db = None
        try:
            self.db = db = _open(path, create=not resume)
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            # A large sweep repeatedly touches the same ranking index pages.
            # Checkpoint at ~16 MiB so SQLite can coalesce more page writes.
            # Every batch still commits and syncs its own WAL transaction.
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            db.execute(f"PRAGMA wal_autocheckpoint={(16 << 20) // page_size}")
            if not resume:
                # Publish the schema, indexes and initial checkpoint in one
                # durable transaction. Each data batch still commits separately.
                db.executescript("BEGIN;\n" + SCHEMA)
                info = {
                    "id": identifier, "stream": True, "state": "paused", "config": cfg,
                    "time": datetime.now(timezone.utc).isoformat(), "count": len(combos),
                    "node": None, "device": "CUDA", "ordinal": -1, "seconds": 0,
                    "source": {"id": cfg["dataset"], "name": cfg["dataset"]},
                    "useTreasuryRiskFree": True,
                    "riskFreeCurve": risk_free.configured_curve(cfg),
                }
                db.execute("INSERT INTO report VALUES(1,?)", (_json(info),))
            self.info = _info(db)
            if (
                self.info["config"] != cfg or self.info["id"] != identifier
                or self.info["count"] != len(combos) or self.info["state"] != "paused"
            ):
                raise ValueError("断点与当前策略不一致，请恢复原配置")
            self.counts = _counts(db, self.info)
            if resume:
                for w, n in enumerate(self.counts):
                    for table in ("ranking", "details"):
                        if db.execute(f"SELECT COUNT(*) FROM {table} WHERE w=?", (w,)).fetchone()[0] != n:
                            raise ValueError("断点记录不完整")
            # Existing reports remain readable. Only upgrade a checkpoint when
            # explicitly resumed, never when it is opened for viewing.
            if resume:
                db.execute("BEGIN")
            with db:
                for key in _EXTRA_SORTS:
                    db.execute(f"CREATE INDEX IF NOT EXISTS by_{key} ON ranking(w,{_SORT_COLUMNS[key]} DESC,i)")
        except Exception:
            if db is not None:
                db.close()
            if not resume:
                path.unlink(missing_ok=True)
            raise

    def close(self):
        if self._compressors is not None:
            self._compressors.shutdown(wait=True)
        self.db.close()

    def _save_info(self):
        self.db.execute("UPDATE report SET info=? WHERE id=1", (_json(self.info),))

    def register(self, w, event):
        _index(w, len(self.windows))
        fingerprint, source = event["fingerprint"], event["source"]
        part = {k: event[k] for k in ("baseDate", "dates", "benchmark")}
        parallel.check_part(dict(part, rows=[]), [], self.combos, self.windows[w],
                            use_benchmark=self.cfg.get("useBenchmark", True))
        benchmark = part["benchmark"]
        if not (
            source["id"] == self.cfg["dataset"] and type(source["count"]) is int
            and source["count"] >= (1 if self.cfg["mode"] == "signals" else 2)
            and isinstance(fingerprint, str) and re.fullmatch("[a-f0-9]{64}", fingerprint)
            and all(type(v) in (int, float) and math.isfinite(v)
                    for values in (benchmark or {}).values() for v in values)
        ):
            raise ValueError("显卡返回的行情信息无效")
        previous = self.db.execute("SELECT fingerprint,calendar FROM windows WHERE w=?", (w,)).fetchone()
        if previous:
            old = json.loads(previous[1])
            if (
                fingerprint != previous[0] or old["dates"] != part["dates"] or old["baseDate"] != part["baseDate"]
                or (old["benchmark"] is None) != (benchmark is None)
                or any(not np.allclose(series, old["benchmark"][key], rtol=1e-5, atol=1e-7)
                       for key, series in (benchmark or {}).items())
            ):
                raise ValueError("各显卡或断点使用的行情不一致，请核对数据集")
            if "riskFree" in old:
                part["riskFree"] = old["riskFree"]
        if "count" in self.info["source"] and self.info["source"]["count"] != source["count"]:
            raise ValueError("各显卡或断点使用的行情不一致，请核对数据集")
        if not previous:
            if self.info.get("useTreasuryRiskFree"):
                # Checkpoints created before the removal retain their original selection.
                legacy = "riskFreeCurve" not in self.info
                selection = (
                    self.cfg.get("riskFreeCurve", self.info.get("defaultRiskFreeCurve", "auto"))
                    if legacy else self.info["riskFreeCurve"]
                )
                part["riskFree"] = risk_free.select_basis(
                    {"riskFreeCurve": selection}, source, part["baseDate"], part["dates"][-1], legacy_auto=legacy,
                )
            with self.db:
                self.db.execute("INSERT INTO windows(w,fingerprint,calendar) VALUES(?,?,?)",
                                (w, fingerprint, _json(part)))
                if "count" not in self.info["source"]:
                    self.info["source"] = source
                    self._save_info()
        self.parts[w] = part

    def missing(self, w, indices):
        """Keyset scan of existing IDs. No retained read transaction pins the WAL during a run."""
        if not self.counts[w]:
            yield from indices
            return
        start, stop = indices.start, indices.stop
        with reader(self.path) as db:
            # Reopen a short snapshot at each page. New work is always behind this cursor.
            db.commit()
            while start < stop:
                page = db.execute(
                    "SELECT i FROM ranking WHERE w=? AND i>=? AND i<? ORDER BY i LIMIT 1024",
                    (w, start, stop),
                ).fetchall()
                for (saved,) in page:
                    yield from range(start, saved)
                    start = saved + 1
                if len(page) < 1024:
                    yield from range(start, stop)
                    return

    def append(self, w, rows):
        self.commit([self.prepare(w, rows)])

    def prepare(self, w, rows, *, allow_summary=False):
        part = self.parts.get(w)
        if part is None or not 1 <= len(rows) <= 32:
            raise ValueError("显卡返回的批次无效")
        ids = [row["id"] for row in rows]
        parallel.check_part(dict(part, rows=rows), ids, self.combos, self.windows[w],
                            use_benchmark=self.cfg.get("useBenchmark", True), allow_summary=allow_summary)
        # zlib releases the GIL. Use at most four tasks per batch to avoid
        # dispatching one future for each result.
        if all("curves" not in row for row in rows):
            packed = (b"" for _ in rows)
        elif len(rows) >= 4 and len(rows) * len(part["dates"]) >= 2048:
            if self._compressors is None:
                self._compressors = ThreadPoolExecutor(max_workers=4, thread_name_prefix="studio-compress")
            size = (len(rows) + 3) // 4
            blocks = (rows[i : i + size] for i in range(0, len(rows), size))
            packed = chain.from_iterable(self._compressors.map(_pack_block, blocks))
        else:
            packed = map(_pack, rows)
        records, periods = [], []
        adjustment = risk_free.annualized_daily_rate(part.get("riskFree", {}).get("annualRate", 0.0))
        for row in rows:
            metrics, i = row["metrics"], row["id"]
            if self.cfg["mode"] == "signals" and not metrics.keys() >= set(TRADE_FIELDS):
                raise ValueError("缺少交易指标，请更新计算节点的工作台版本")
            if (not metrics.keys() >= set(FIELDS)
                    or any(v is not None and (type(v) not in (int, float) or not math.isfinite(v))
                           for v in metrics.values())
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in row.get("periods", {}).values())):
                raise ValueError("显卡返回的组合指标无效")
            risk_free.adjust_sharpe(metrics, adjustment)
            records.append((w, i, _json(row["params"]), _json(metrics), metrics["sharpe"],
                            metrics["ic_mean"], metrics["total"], _json(_preview(row))))
            periods.append(_json(row.get("periods", {})))
        details = [(w, i, period, blob) for i, period, blob in zip(ids, periods, packed, strict=True)]
        return w, records, details

    def commit(self, batches):
        counts = Counter()
        for w, records, _ in batches:
            counts[w] += len(records)
        # Publish full curves, ranking and the checkpoint atomically, even on disk-full or process death.
        with self.db:
            self.db.executemany("INSERT INTO ranking VALUES(?,?,?,?,?,?,?,?)",
                                chain.from_iterable(records for _, records, _ in batches))
            self.db.executemany("INSERT INTO details VALUES(?,?,?,?)",
                                chain.from_iterable(details for _, _, details in batches))
            self.db.executemany("UPDATE windows SET done=done+? WHERE w=?",
                                ((count, w) for w, count in counts.items()))
        for w, count in counts.items():
            self.counts[w] += count

    def finish(self, stats, elapsed, complete):
        if complete and self.counts != [len(self.combos)] * len(self.windows):
            raise ValueError("部分显卡未返回结果")
        self.info.pop("scheduling", None)
        self.info.update(stats)
        self.info.update(seconds=round(self.info["seconds"] + elapsed, 3),
                         time=datetime.now(timezone.utc).isoformat(), state="done" if complete else "paused")
        with self.db:
            self._save_info()


def _brief(record):
    i, params, metrics, preview = record
    return {"id": i, "params": json.loads(params), "metrics": json.loads(metrics), "preview": json.loads(preview)}


class DeferredCurve(ValueError):
    """Only ranking data and the preview have been persisted for this combination."""


def _detail(record, days):
    i, params, metrics, periods, curves = record
    if not curves:
        raise DeferredCurve("该组合的完整曲线需要回放")
    return {"id": i, "params": json.loads(params), "metrics": json.loads(metrics),
            "periods": json.loads(periods), "curves": _unpack(curves, days)}


def detail(db, window, index):
    meta = _info(db)
    _index(window, len(requested_ranges(meta["config"])))
    _index(index, meta["count"])
    row = db.execute(
        "SELECT i,params,metrics,periods,curves FROM ranking JOIN details USING(w,i) WHERE w=? AND i=?",
        (window, index),
    ).fetchone()
    if not row:
        raise ValueError("该组合在此时段尚未完成")
    part = json.loads(db.execute("SELECT calendar FROM windows WHERE w=?", (window,)).fetchone()[0])
    return _detail(row, len(part["dates"]))


def report(db, *, compact=True):
    meta = summary(db)
    calendars = {w: json.loads(data) for w, data in db.execute("SELECT w,calendar FROM windows")}
    # Keep the old whole-report API available only inside its original memory budget.
    full = (
        not compact and meta["state"] == "done" and meta["count"] <= 256
        and sum(len(p["dates"]) for p in calendars.values()) * meta["count"] <= 160_000
    )
    paged = not full and (meta["total"] > 256 or meta["state"] != "done")
    empty_benchmark = {"daily": [], "gain": [], "draw": []} if meta["config"].get("useBenchmark", True) else None
    parts = []
    for w, dates in enumerate(requested_ranges(meta["config"])):
        part = calendars.get(w, {"dates": [], "baseDate": "", "benchmark": empty_benchmark})
        if full:
            rows = [_detail(r, len(part["dates"])) for r in db.execute(
                "SELECT i,params,metrics,periods,curves FROM ranking JOIN details USING(w,i) WHERE w=? ORDER BY i", (w,)
            )]
        elif paged:
            rows = []
        else:
            rows = [_brief(r) for r in db.execute("SELECT i,params,metrics,preview FROM ranking WHERE w=? ORDER BY i", (w,))]
        parts.append({**(dates if w else {}), **part, "rows": rows})
    return {**meta, **parts[0], "paged": paged, **({"extraResults": parts[1:]} if len(parts) > 1 else {})}


def page(db, query):
    """Filter and rank the whole committed set, then read at most one page of summaries."""
    meta = _info(db)
    w = _index(query.get("window", 0), len(requested_ranges(meta["config"])))
    offset = _index(query.get("offset", 0), meta["count"] + 1)
    size = _index(query.get("limit", 10), PAGE_SIZE + 1)
    direction = query.get("direction", "descending")
    sort = query.get("field", "sharpe")
    if not size or direction not in ("ascending", "descending") or not isinstance(sort, str):
        raise ValueError("分页或排序参数无效")
    # No caller-provided identifiers in SQL. Formula parameter names have a restricted grammar.
    params = [w]
    where = "w=?"
    for name, clause in (("profit", "total>0"), ("ic", "ic>0")):
        if type(query.get(name, False)) is not bool:
            raise ValueError("筛选条件无效")
        if query.get(name):
            where += " AND " + clause
    if query.get("sharpe") is not None:
        cutoff = query["sharpe"]
        if type(cutoff) not in (float, int) or not math.isfinite(cutoff):
            raise ValueError("筛选条件无效")
        params.append(float(cutoff))
        where += " AND sharpe>=?"
    if where == "w=?":
        count = _counts(db, meta)[w]
    else:
        count = db.execute("SELECT COUNT(*) FROM ranking WHERE " + where, params).fetchone()[0]
    if sort in _SORT_COLUMNS:
        col = _SORT_COLUMNS[sort]
    elif sort in FIELDS or (meta["config"]["mode"] == "signals" and sort in TRADE_FIELDS):
        col = "json_extract(metrics,?)"
        params.append("$." + sort)
    elif sort.startswith("p:") and sort[2:] in {a["name"] for a in meta["config"]["axes"]}:
        col = "json_extract(params,?)"
        params.append("$." + sort[2:])
    else:
        raise ValueError("分页或排序参数无效")
    order = col + (" DESC" if direction == "descending" else " ASC") + " NULLS LAST,i"
    offset = min(offset, (max(count - 1, 0) // size) * size)
    # Rank only IDs so an unindexed sort never carries the payloads in its temporary index.
    result = db.execute(
        f"SELECT i FROM ranking WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
        (*params, size, offset),
    )
    keys = [row[0] for row in result]
    rows = [_brief(db.execute("SELECT i,params,metrics,preview FROM ranking WHERE w=? AND i=?", (w, i)).fetchone())
            for i in keys]
    return {"rows": rows, "count": count, "offset": offset}


def selection(db, query):
    """Bounded slices for the heatmap and multi-window comparison, with absent rows left absent."""
    meta = _info(db)
    windows = len(requested_ranges(meta["config"]))
    ids = query.get("ids")
    requested = range(windows) if "window" not in query else [_index(query["window"], windows)]
    if not isinstance(ids, list) or not ids or len(ids) * len(requested) > 512:
        raise ValueError("回测结果索引无效")
    for i in ids:
        _index(i, meta["count"])
    sql = "SELECT i,params,metrics,preview FROM ranking WHERE w=? AND i IN (" + ",".join("?" * len(ids)) + ") ORDER BY i"
    return [[_brief(row) for row in db.execute(sql, (w, *ids))] for w in requested]


_CSV_LABELS = {
    "zh-CN": ("组合", "时段", "开始日期", "结束日期", "实际建仓日", "最后结算日", "结算日数", "主时段", "时段 "),
    "en-US": ("Set", "Period", "Start date", "End date", "First position date", "Last settlement date",
              "Settlement days", "Main period", "Period "),
    "ja-JP": ("組", "期間", "開始日", "終了日", "実際の建玉日", "最終決済日", "決済日数", "メイン期間", "期間 "),
    "ko-KR": ("조합", "기간", "시작일", "종료일", "실제 진입일", "마지막 결제일", "결제일 수", "기본 기간", "기간 "),
}


def export_rows(db, window, view, locale):
    """Stream the unfiltered grid to the download without retaining a large CSV or loading curves."""
    meta = _info(db)
    windows = requested_ranges(meta["config"])
    if view not in ("grid", "ic", "ranges", "heat") or (view != "grid" and meta["state"] != "done"):
        raise ValueError("请在回测完成后导出全量网格")
    _index(window, len(windows))
    if view == "grid" and not db.execute("SELECT 1 FROM ranking WHERE w=? LIMIT 1", (window,)).fetchone():
        raise ValueError("此时段暂无已保存结果")
    labels = _CSV_LABELS.get(locale, _CSV_LABELS["zh-CN"])
    axes = [a["name"] for a in meta["config"]["axes"]]
    fields = [f for f in FIELDS if view != "ic" or "ic" in f or "days" in f]
    if meta["config"]["mode"] == "signals":
        fields = [*FIELDS[:8], *TRADE_FIELDS]
    multi = view == "ranges"
    yield [*(labels[1:7] if multi else ()), labels[0], *("param__" + k for k in axes), *fields]
    for w in range(len(windows)) if multi else [window]:
        prefix = []
        if multi:
            part = json.loads(db.execute("SELECT calendar FROM windows WHERE w=?", (w,)).fetchone()[0])
            prefix = [labels[8] + str(w + 1) if w else labels[7], windows[w]["start"], windows[w]["end"],
                      part["baseDate"], part["dates"][-1], len(part["dates"])]
        for i, params, metrics in db.execute("SELECT i,params,metrics FROM ranking WHERE w=? ORDER BY i", (w,)):
            values = json.loads(params)
            scores = json.loads(metrics)
            yield [*prefix, i + 1, *(values[k] for k in axes), *(scores[k] for k in fields)]
