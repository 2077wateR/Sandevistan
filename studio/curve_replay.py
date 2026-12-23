"""Persist full curves on demand for a compact native result."""

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from threading import Lock

from . import engine, market, parallel, risk_free, stream_store

MARKET_SUFFIXES = (".source.npz", ".source.json", ".source.bars")
_REPLAY = Lock()
_MISMATCH = "回放曲线与原回测不一致，请核对工作台版本"


def enabled(cfg):
    return (os.environ.get("SDV_STUDIO_NATIVE_SUMMARY") != "0"
            and engine.validate(cfg, stream=True).period_slots is not None)


def retain_market(path, dataset, *, resume):
    """Pin the imported files for replay, even if the library entry is later removed."""
    if resume:
        return all(path.with_suffix(ext).is_file() for ext in MARKET_SUFFIXES[:2])
    base = market.csv_path(dataset)
    linked = []
    try:
        for suffix in MARKET_SUFFIXES:
            source = base.with_suffix(Path(suffix).suffix)
            dest = path.with_suffix(suffix)
            if suffix == MARKET_SUFFIXES[-1] and not source.is_file():
                continue
            # A hard link changes the original inode's ctime, which is
            # part of Studio's verified market-replica stamp.
            with source.open("rb") as original, os.fdopen(os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as saved:
                linked.append(dest)
                shutil.copyfileobj(original, saved, length=1 << 20)
                saved.flush()
                os.fsync(saved.fileno())
    except OSError:
        for item in linked:
            item.unlink(missing_ok=True)
        return False
    return True


def _same_metric(left, right):
    if left is None or right is None:
        return left is right
    return struct.pack("<d", left) == struct.pack("<d", right)


def _generate(path, window, index):
    import torch

    with stream_store.reader(path) as db:
        info = stream_store._info(db)
        source = db.execute("SELECT fingerprint,calendar FROM windows WHERE w=?", (window,)).fetchone()
        row = db.execute("SELECT params,metrics,preview,curves FROM ranking JOIN details USING(w,i) "
                         "WHERE w=? AND i=?", (window, index)).fetchone()
    if row is None or source is None:
        raise ValueError("该组合在此时段尚未完成")
    if row[3]:
        return
    params, metrics, preview = map(json.loads, row[:3])
    fingerprint, calendar = source[0], json.loads(source[1])
    cfg = info["config"]
    cfg = cfg | market.requested_ranges(cfg)[window] | {"extraRanges": []}
    ordinals = [d["ordinal"] for d in info.get("devices", []) if d["node"] is None]
    ordinal = next((i for i in (*ordinals, *range(torch.cuda.device_count()))
                    if 0 <= i < torch.cuda.device_count() and engine.supports_cuda(torch.cuda.get_device_capability(i))), None)
    if ordinal is None:
        raise ValueError("首次生成完整曲线需要本机 CUDA 显卡")
    pending = [[index]]
    captured = []

    def emit(**value):
        if "window" in value and value["fingerprint"] != fingerprint:
            raise ValueError("留存行情与原回测不一致，无法回放该曲线")
        captured.extend(value.get("batch", []))

    result = engine.evaluate(cfg, ordinal, shard=[0, 1], pull=lambda _: pending.pop() if pending else [],
                             emit=emit, binary_curves=True)
    if result["completed"] != 1 or len(captured) != 1 or captured[0]["params"] != params:
        raise ValueError(_MISMATCH)
    generated = captured[0]
    adjustment = risk_free.annualized_daily_rate(calendar.get("riskFree", {}).get("annualRate", 0.0))
    risk_free.adjust_sharpe(generated["metrics"], adjustment)
    replay_preview = stream_store._preview(generated)
    if (not all(_same_metric(generated["metrics"][key], metrics[key]) for key in stream_store.FIELDS)
            or len(preview) != len(replay_preview)
            or not all(_same_metric(a, b) for a, b in zip(preview, replay_preview, strict=True))):
        raise ValueError(_MISMATCH)
    formula = engine.validate(cfg, stream=True)
    parallel.check_part(calendar | {"rows": [generated]}, [index], formula.combos,
                        market.requested_ranges(cfg)[0], use_benchmark=cfg.get("useBenchmark", True))
    with closing(stream_store._open(path)) as db, db:
        if stream_store._info(db)["id"] != info["id"]:
            raise ValueError(_MISMATCH)
        db.execute("UPDATE details SET periods=?,curves=? WHERE w=? AND i=? AND length(curves)=0",
                   (stream_store._json(generated["periods"]), stream_store._pack(generated), window, index))


def _replay(scheduler, path, dataset, window, index):
    identifier = path.stem
    with scheduler.lock:
        if scheduler.active or scheduler.replaying or scheduler._closed:
            raise ValueError("请等当前任务结束后再生成完整曲线")
        scheduler._take_idle()
        scheduler.replaying = identifier
    try:
        with tempfile.TemporaryDirectory(prefix=".curve-", dir=path.parent) as folder:
            datasets = Path(folder) / "datasets"
            datasets.mkdir()
            for suffix in MARKET_SUFFIXES:
                source = path.with_suffix(suffix)
                if not source.is_file() and suffix == MARKET_SUFFIXES[-1]:
                    continue
                os.link(source, datasets / f"{dataset}{Path(suffix).suffix}")
            proc = subprocess.run([sys.executable, "-m", "studio.curve_replay", str(path), str(window), str(index)],
                                  cwd=market.ROOT, env={**os.environ, "SDV_STUDIO_HOME": folder},
                                  capture_output=True, timeout=180, check=False)
            if proc.returncode:
                message = proc.stdout.decode("utf-8", errors="replace").strip()
                if proc.returncode == 2 and message:
                    raise ValueError(message[:300])
                raise ValueError("生成曲线失败，请检查本机 CUDA 环境")
    except subprocess.TimeoutExpired:
        raise ValueError("生成曲线超时，请重试") from None
    finally:
        with scheduler.lock:
            scheduler.replaying = None


def detail(scheduler, query):
    from .jobs import run_path

    path = run_path(query["id"]).with_suffix(".sqlite")
    window, index = query["window"], query["index"]
    with stream_store.reader(path) as db:
        try:
            return stream_store.detail(db, window, index)
        except stream_store.DeferredCurve:
            pass
    # Recheck after a concurrent request has finished generating its detail.
    with _REPLAY:
        with stream_store.reader(path) as db:
            try:
                return stream_store.detail(db, window, index)
            except stream_store.DeferredCurve:
                dataset = stream_store._info(db)["config"]["dataset"]
        _replay(scheduler, path, dataset, window, index)
        with stream_store.reader(path) as db:
            return stream_store.detail(db, window, index)


if __name__ == "__main__":
    try:
        _generate(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
    except (ValueError, FileNotFoundError) as exc:
        sys.stdout.buffer.write(str(exc).encode("utf-8"))
        sys.exit(2)
