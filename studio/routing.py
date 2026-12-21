"""Plan confirmed local/packaged GPU jobs without an extra SSH connection.

Costs are hints only. A predicted cache hit never skips content validation.
Keep this module independent of torch so the web process stays lightweight.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

from . import devices, market

_HISTORY = "gpu-rates-v1.json"
_MAX_AGE = 7 * 86400
# Conservative cold estimates in bytes/s and panel cells/s. A device's
# observed work includes local reductions and downloading daily curves.
_LINK = 12_500_000
_RATE = 250_000_000


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _key(target, cfg):
    node, request = target
    gpu = request.get("package", request)
    # A short demo and a full-market rank IC have very different throughput.
    # Different parameter values can still share the same timing samples.
    return _digest(
        [
            node and node["host"],
            node and node["port"],
            *(["windows"] if node and devices.node_platform(node) == "windows" else []),
            gpu["uuid"],
            gpu["ordinal"],
            cfg["dataset"],
            cfg["code"],
            cfg["mode"],
            cfg["lag"],
        ]
    )


def _load(directory):
    try:
        path = Path(directory) / _HISTORY
        if path.stat().st_size > 256 * 1024:
            return {}
        data = json.loads(path.read_bytes())
        now = time.time()
        return {
            key: row
            for key, row in data.items()
            if isinstance(row, dict)
            and type(row.get("updated")) is int
            and 0 <= now - row["updated"] < _MAX_AGE
        }
    except (AttributeError, OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError):
        return {}


def _value(row, key, default):
    value = row.get(key)
    if type(value) not in (int, float) or not 0 < value < 1e14:
        return default
    return value


def _smooth(row, key, value):
    row[key] = round(0.6 * value + 0.4 * _value(row, key, value), 6)


def _workload(cfg):
    # This signature is solely a prediction of reuse. No panel, endpoint,
    # password, source code, or user-facing name goes into the timing file.
    return _digest(
        {k: cfg.get(k) for k in ("dataset", "code", "axes", "mode", "lag", "start", "end", "extraRanges")}
    )


def _windows(cfg, formula):
    if cfg["dataset"] == "daily":
        dates, meta = market.daily_data()
        columns = meta["count"]
    else:
        dates, columns = market.DEMO_DATES, 160
    return [
        ((end - begin) * columns, end - start)
        for begin, start, end in market.plan_ranges(cfg, formula, dates)
    ]


def _assign(costs, windows, width):
    """Earliest predicted finish, with one upload per active node and window."""
    allocation = [[0] * len(costs) for _ in windows]
    elapsed = [0.0] * len(costs)
    for j in sorted(range(len(windows)), key=lambda j: -windows[j][0]):
        counts = allocation[j]
        increments = [per_task[j] for _, _, per_task in costs]
        finishes = [
            elapsed[i] + (startup if elapsed[i] == 0 else 0) + first[j] + increments[i]
            for i, (startup, first, _) in enumerate(costs)
        ]
        # For a large grid, find the common finish time in the arithmetic
        # progressions of per-card completion times. Only the tied tail needs
        # individual assignments. This estimate does not dispatch GPU work.
        if len(costs) == 1:
            counts[0] = width
            elapsed[0] = finishes[0] + (width - 1) * increments[0]
            continue
        if width > 1024:
            low = min(finishes)
            high = min(t + (width - 1) * dt for t, dt in zip(finishes, increments))
            for _ in range(56):
                mid = (low + high) * .5
                if mid == high or mid == low:
                    break
                before = [max(0, math.ceil((mid - t) / dt)) for t, dt in zip(finishes, increments)]
                if sum(before) >= width:
                    high = mid
                else:
                    low = mid
                    counts[:] = before
            for i, assigned in enumerate(counts):
                if assigned:
                    elapsed[i] = finishes[i] + (assigned - 1) * increments[i]
                    finishes[i] += assigned * increments[i]
        for _ in range(width - sum(counts)):
            rank = min(range(len(costs)), key=finishes.__getitem__)
            elapsed[rank] = finishes[rank]
            finishes[rank] += increments[rank]
            counts[rank] += 1
    return allocation, max(elapsed)


def schedule(directory, cfg, formula, targets, policy):
    """Only estimate remote admission when the controller has the data locally.

    Streaming jobs measure every confirmed device on real work. Only older
    non-streaming clients use historical estimates to decide admission.
    """
    if policy == "manual":
        return targets, None
    if policy not in ("auto", "guided") or len(targets) < 2:
        raise ValueError("智能调度需要多张显卡和有效的调度方式")
    remote = sum(node is not None for node, _ in targets)
    if formula.stream:
        return targets, {
            "mode": policy, "live": True, "dispatch": "guided",
            "selected": len(targets), "used": len(targets), "remote": remote, "measured": 0,
            "reason": "按实测速度分配，收尾时减少慢卡任务" if policy == "auto" else "全部显卡持续领取任务",
        }
    if (
        policy == "auto" and 0 < remote < len(targets)
        and all(node is None or "package" in req for node, req in targets)
    ):
        return choose(directory, cfg, formula, targets)
    return targets, {
        "mode": policy,
        "dispatch": "guided",
        "selected": len(targets),
        "used": len(targets),
        "remote": remote,
        "measured": 0,
        "reason": "按显卡实际处理速度分批执行",
    }


def choose(directory, cfg, formula, targets):
    locals_ = [i for i, (node, _) in enumerate(targets) if node is None]
    if (
        not locals_
        or len(locals_) == len(targets)
        or any(node and "package" not in req for node, req in targets)
    ):
        raise ValueError("智能调度需要同时选择本机和自动准备的远端显卡")
    records = _load(directory)
    windows = _windows(cfg, formula)
    signature = _workload(cfg)
    width = len(formula.combos)
    distinct = math.prod(len(formula.params[name]) for name in formula.static)
    groups = distinct * math.ceil(width / distinct / 32)
    # Rough cold payload per program. Some expressions precompute factors
    # locally. Returning IC, rank IC and two portfolio series uses 24 B/day.
    stride = 5 + 4 * max(1, len(formula.fields))
    costs, measured = [], 0
    for target in targets:
        node, req = target
        row = records.get(_key(target, cfg), {})
        rate = _value(row, "rate", _RATE)
        measured += int(bool(row))
        initial = 0.0
        first, unit = [], []
        for cells, days in windows:
            first.append(0.0)
            unit.append(max(0.0004, cells / rate))
            if not node:
                continue
            # The Windows launcher starts PowerShell before the CUDA process.
            initial = _value(row, "connect", 1.0 if devices.node_platform(node) == "windows" else 0.40)
            link = _value(row, "bandwidth", _LINK)
            cache = req["package"].get("cache")
            warm = cache and row.get("warm") == signature
            # A repeat usually needs only the manifest and launch arguments.
            # Budget CPU hashing and worker validation even for exact hits.
            payload = cells * stride + (3_700_000 if cells > 2_000_000 else 550_000)
            first[-1] = (4096 if warm else payload) / link
            if cache:
                verify_rate = _value(row, "verify", 650_000_000)
                first[-1] += payload / verify_rate
                unit[-1] += payload * (groups - 1) / width / verify_rate
                if not warm:
                    unit[-1] += cells * 4 * (distinct - 1) / width / link
            else:
                unit[-1] += payload * (groups - 1) / width / link
            if "rate" not in row:
                unit[-1] += days * 24 / link + 0.012 * groups / width
        if node and not req["package"].get("cache") and row.get("probeWorkload") == signature:
            # A worker that only finished its probe has no steady-state rate.
            # Its observed latency already includes connection and upload.
            # Apply it once, as a floor on the first predicted completion.
            earliest = min(f + u for f, u in zip(first, unit))
            initial = max(initial, _value(row, "probeSeconds", 0) - earliest)
        costs.append((initial, first, unit))
    local_plan, local_time = _assign([costs[i] for i in locals_], windows, width)
    plan, predicted = _assign(costs, windows, width)
    # The predicted split is only used to select GPUs. Once admitted, workers
    # pull real batches as they finish rather than running that split.
    if local_time - predicted < max(0.25, 0.1 * local_time):
        active = [index for i, index in enumerate(locals_) if any(row[i] for row in local_plan)]
        predicted = local_time
    else:
        active = [i for i in range(len(targets)) if any(row[i] for row in plan)]
    chosen = []
    for rank, index in enumerate(active):
        node, old = targets[index]
        req = {k: v for k, v in old.items() if k != "shard"}
        if len(active) > 1:
            req["shard"] = [rank, len(active)]
        chosen.append((node, req))
    remote = sum(node is not None for node, _ in chosen)
    return chosen, {
        "mode": "auto",
        "dispatch": "guided" if len(active) > 1 else "single",
        "selected": len(targets),
        "used": len(active),
        "remote": remote,
        "measured": measured,
        "localSeconds": round(local_time, 4),
        "predictedSeconds": round(predicted, 4),
        "reason": f"预计并行更快，启用 {remote} 张远端显卡"
        if remote
        else "预计远端传输和启动开销较高，仅用本机",
    }


def observe(directory, targets, result):
    """Update EWMA estimates only after full job and merge validation."""
    cfg = result["config"]
    if cfg["dataset"] not in ("daily", "demo") or any(n and "package" not in r for n, r in targets):
        return
    lanes = result.get("devices", [result])
    # The historical model estimates a cold launch. Live scheduling already
    # measured this group, including hits, without extrapolating to other jobs.
    if len(lanes) != len(targets) or any(lane.get("reuse", {}).get("workerReused") for lane in lanes):
        return
    records = _load(directory)
    for lane, target in zip(lanes, targets):
        if lane.get("reclaimed"):
            continue
        node, _ = target
        duration = _value(lane, "workSeconds", None)
        cells = _value(lane, "workCells", None)
        if not node and (duration is None or cells is None):
            continue
        item = records.setdefault(_key(target, cfg), {})
        item["updated"] = int(time.time())

        if duration is not None and cells is not None:
            _smooth(item, "rate", min(50e9, max(10_000.0, cells / duration)))
        if not node:
            continue
        transfer = lane.get("transfer", {})
        if (
            result.get("scheduling", {}).get("dispatch") == "guided"
            and lane.get("workCells") == 0 and not transfer.get("cacheRequested")
            and _value(lane, "seconds", None) is not None
        ):
            item.update(probeWorkload=_workload(cfg), probeSeconds=lane["seconds"])
        else:
            item.pop("probeWorkload", None)
            item.pop("probeSeconds", None)
        upload = transfer.get("panelUploaded", 0) + transfer.get("kernelUploaded", 0)
        _smooth(item, "connect", _value(transfer, "connectSeconds", 0.4))
        if upload >= 256 * 1024 and transfer.get("uploadSeconds", 0) > 0:
            _smooth(item, "bandwidth", min(5e9, max(10_000.0, upload / transfer["uploadSeconds"])))
        if transfer.get("cacheEnabled") and not transfer.get("unsaved"):
            item["warm"] = _workload(cfg)
            size = transfer.get("panelBytes", 0) + transfer.get("kernelBytes", 0)
            if not upload and size >= 256 * 1024 and transfer.get("syncSeconds", 0) > 0:
                _smooth(item, "verify", min(20e9, max(10_000.0, size / transfer["syncSeconds"])))
    if not records:
        return
    directory = Path(directory)
    directory.mkdir(mode=0o700, exist_ok=True, parents=True)
    keep = sorted(records.items(), key=lambda pair: pair[1]["updated"], reverse=True)[:128]
    path = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False, mode="w", encoding="utf-8") as tmp:
            path = Path(tmp.name)
            json.dump(dict(keep), tmp, allow_nan=False)
        os.replace(path, directory / _HISTORY)
    finally:
        if path is not None:
            path.unlink(missing_ok=True)
