"""Studio's local RD-Agent plugin. One shared scheduler, durable research notebooks."""

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import uuid
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from threading import Thread, Timer

from ... import ai_settings, devices, jobs, market, market_check
from . import research, runtime

logger = logging.getLogger(__name__)


def _path(identifier):
    if not isinstance(identifier, str) or not re.fullmatch("[0-9a-f]{32}", identifier):
        raise ValueError("挖掘记录编号无效")
    return market.STATE / "mining" / (identifier + ".json")


def _save(job, record):
    path = _path(job["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    record.update({key: job[key] for key in ("state", "message", "calls")})
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(jobs.encode(record))
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    job["revision"] += 1


def detail(scheduler, identifier):
    record = json.loads(_path(identifier).read_bytes())
    if record["state"] == "running":
        active = scheduler.status()
        if not active or active["id"] != identifier:
            record.update(state="error", message="服务已重启，挖掘已中断")
        else:
            record.update({k: active[k] for k in ("state", "calls", "message")})
    return record


def index(scheduler):
    history = []
    for path in (market.STATE / "mining").glob("*.json"):
        try:
            record = detail(scheduler, path.stem)
            history.append(
                {
                    **{k: record[k] for k in ("id", "time", "state", "model")},
                    "goal": record["spec"]["goal"][:100],
                }
            )
        except (ValueError, OSError, KeyError, TypeError):
            continue
    active = scheduler.status()
    return {
        "runtime": runtime.status(),
        "history": sorted(history, key=lambda r: r["time"], reverse=True),
        "active": active if active and active.get("kind") == "mining" else None,
    }


def remove(scheduler, identifier):
    with scheduler.lock:
        if scheduler.active == identifier:
            raise ValueError("请先停止正在运行的挖掘任务")
        _path(identifier).unlink()
    return index(scheduler)


def submit(scheduler, payload):
    spec = research.plan({k: v for k, v in payload.items() if k != "devices"})
    profile = ai_settings.active({"version": payload.get("version")})
    if profile.key and any(
        profile.key in item
        for item in (
            spec["goal"],
            profile.model,
            spec.get("baseline", {}).get("code", ""),
            *(a["name"] for a in spec.get("baseline", {}).get("axes", [])),
        )
    ):
        raise ValueError("请从研究目标和模型名称中移除 API 密钥")
    if not runtime.ready():
        raise ValueError("请先安装 RD-Agent 插件")
    primary = {key: payload.get(key) for key in ("ordinal", "uuid")}
    extras = payload.get("devices", [])
    if "devices" in payload and (not isinstance(extras, list) or not extras):
        raise ValueError("请选择有效的显卡")
    targets = jobs._targets(
        {"devices": [primary, *extras]},
        spec["settings"],
        max(spec["batch"], spec["keep"]),
        1,
        mining=True,
    )
    device = {k: targets[0][1][k] for k in primary}
    if any(node for node, _ in targets) and spec["count"] > 8192:
        raise ValueError("轻量运行包最多支持 8192 个标的，请改用已有项目")
    market_check.require_ready(spec["settings"]["dataset"], targets, research=True)
    lanes = []
    labels = []
    for node, target in targets:
        gpu = target.get("package", target)
        labels.append({"node": node["name"] if node else None, "ordinal": gpu["ordinal"]})
        if len(labels) > 1:
            lanes.append(
                (
                    node,
                    {k: v for k, v in target.items() if k not in {"config", "shard"}},
                )
            )
    job = {
        "id": uuid.uuid4().hex,
        "kind": "mining",
        "dataset": spec["settings"]["dataset"],
        "name": "RD-Agent",
        "state": "running",
        "message": "正在启动 RD-Agent",
        "done": 0,
        "calls": 0,
        "total": spec["rounds"] * spec["batch"] + spec["keep"],
        "revision": 0,
    }
    record = {
        "id": job["id"],
        "time": datetime.now(timezone.utc).isoformat(),
        "spec": spec,
        "model": profile.model,
        "version": runtime.VERSION,
        "ordinal": device["ordinal"],
        "devices": labels,
        "assignments": [],
        "steps": [],
        "shortlist": [],
        "decisions": [],
    }
    snapshot = {"model": profile.model, "source": profile.source, "version": profile.version}
    request = {"spec": spec, "profile": snapshot, **device}
    thread = Thread(target=_run, args=(scheduler, job, record, request, lanes), daemon=True)
    return scheduler.start(job, thread)


def _event(job, record, event):
    """Called under the scheduler lock so cancellation cannot write a later report."""
    if "error" in event:
        raise ValueError(event["error"])
    if "done" in event:
        if not job["done"] <= event["done"] <= job["total"]:
            raise ValueError("RD-Agent 研究流程与任务不匹配")
        job.update({k: event[k] for k in ("done", "calls", "message")})
    if "assignment" in event:
        record["assignments"].append(event["assignment"])
        _save(job, record)
        return
    if "step" in event:
        record["steps"].append(event["step"])
    elif "shortlist" in event:
        record.update(shortlist=event["shortlist"], decisions=event["decisions"])
    elif "finalist" in event:
        finalist = event["finalist"]
        if finalist not in record["shortlist"]:
            raise ValueError("RD-Agent 研究流程与任务不匹配")
        row = next(r for step in record["steps"] for r in step["rows"] if r["id"] == finalist)
        if "validationError" in event:
            row.update(validationError=event["validationError"], passed=False)
        else:
            spec = record["spec"]
            cfg = research.config(spec, row, holdout=True)
            cfg["extraRanges"] = spec["windows"][:2]
            jobs.check_result(event["result"], cfg, [{}])
            run_id = uuid.uuid4().hex
            # A positive score is a descriptive screen, not a significance test.
            passed = (
                row["score"] > 0
                and event["test"][spec["objective"]] > 0
                and research.within_limit(spec, [event["test"]])
            )
            event["result"]["mining"] = {
                "studyId": job["id"],
                "engine": spec.get("engine", "rdagent"),
                "factor": finalist,
                "objective": spec["objective"],
                "rank": record["shortlist"].index(finalist) + 1,
                "passed": passed,
            }
            jobs.persist(event["result"], run_id)
            row.update(test=event["test"], runId=run_id, passed=passed)
    else:
        return
    _save(job, record)


def _execute(scheduler, job, record, request):
    with scheduler.lock:
        if job["state"] != "running":
            return
        _save(job, record)
        proc = subprocess.Popen(
            [sys.executable, "-m", "studio.plugins.rdagent.worker"],
            cwd=market.ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=os.name == "posix",
            env={**os.environ, "SDV_STUDIO_HOME": str(market.STATE)},
        )
        scheduler._processes[0] = proc
    complete = False
    with proc:
        try:
            proc.stdin.write(jobs.encode(request))
            proc.stdin.close()
            for line in proc.stdout:
                if not line.startswith(b"{"):
                    continue
                event = json.loads(line)
                with scheduler.lock:
                    if job["state"] != "running":
                        return
                    _event(job, record, event)
                    complete = complete or event.get("complete", False)
        except Exception:
            jobs._terminate(proc)
            raise
    if proc.returncode or not complete:
        raise ValueError("挖掘进程提前结束，请检查插件、显存和显卡驱动")


def _run(scheduler, job, record, request, lanes):
    timer = Timer(1800, scheduler.cancel, args=(job["id"], True))
    timer.daemon = True
    try:
        timer.start()
        with (
            ExitStack() as stack,
            tempfile.TemporaryDirectory(prefix="sdv-rd-") as work,
        ):
            request["lanes"] = []
            for node, lane in lanes:
                # Pass only the per-SSH launcher and one-shot channel identifiers.
                opts = stack.enter_context(devices.ssh_options(node))
                askpass = {
                    k: v
                    for k, v in opts.get("env", {}).items()
                    if k
                    in {
                        "SSH_ASKPASS",
                        "SSH_ASKPASS_REQUIRE",
                        "SDV_ASKPASS_PYTHON",
                        "SDV_ASKPASS_SCRIPT",
                        "SDV_ASKPASS_CHANNEL",
                    }
                }
                request["lanes"].append(dict(lane, askpass=askpass))
            _execute(scheduler, job, record, {**request, "workspace": work})
        with scheduler.lock:
            if job["state"] == "running":
                job.update(state="done", done=job["total"], message="因子挖掘完成")
    except Exception as exc:  # noqa: BLE001 - always release the scheduler on plugin failure
        scheduler._fail(
            job,
            exc if isinstance(exc, ValueError) else ValueError("无法完成挖掘，请检查本机存储和插件环境"),
        )
    finally:
        timer.cancel()
        with scheduler.lock:
            try:
                _save(job, record)
            except OSError:
                job.update(state="error", message="挖掘记录保存失败，请检查本机存储空间")
                logger.warning("Cannot save research history for %s", job["id"])
            finally:
                scheduler._processes.clear()
                scheduler.active = None
