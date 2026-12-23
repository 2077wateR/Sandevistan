"""One cancellable backtest at a time, on one or more explicitly selected GPUs."""

import gzip
import json
import logging
import os
import re
import signal
import sqlite3
import subprocess
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext, suppress
from copy import deepcopy
from datetime import datetime, timezone
from threading import Condition, Lock, Thread, Timer

from . import gpu_history, market_check, parallel, risk_free, routing, stream_store, stream_wire
from .devices import (
    MISSING_PASSWORD,
    auto_prepare,
    check_platform,
    check_profile,
    cuda_runtime,
    local_devices,
    profile,
    ssh_options,
    worker_command,
)
from .engine import custom_selection, strategy_config, validate
from .market import REPLICA_REQUIRED, ROOT, STATE, requested_ranges
from .records import file_lock, remove_records
from .streaming import Pipeline

logger = logging.getLogger(__name__)
_WORKER_IDLE_SECONDS = 120


def encode(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def run_path(identifier):
    if not isinstance(identifier, str) or not re.fullmatch("[0-9a-f]{32}", identifier):
        raise ValueError("回测编号无效")
    return STATE / "runs" / identifier


def history():
    reports = []
    with file_lock:
        for path in (STATE / "runs").glob("*.sqlite"):
            try:
                with stream_store.reader(path) as db:
                    reports.append(stream_store.summary(db))
            except (FileNotFoundError, ValueError, sqlite3.Error):
                logger.warning("Skipping unreadable streaming report %s", path.name)
        for path in (STATE / "runs").glob("*.json"):
            try:
                if path.with_suffix(".gz").exists():
                    reports.append(json.loads(path.read_bytes()))
            except FileNotFoundError:
                continue  # Deleted from another tab while listing.
            except (UnicodeError, json.JSONDecodeError):
                logger.warning("Skipping unreadable report index %s", path.name)
    return sorted(reports, key=lambda r: r["time"], reverse=True)


def remove_run(identifier):
    remove_runs([identifier])


def remove_runs(identifiers):
    if not isinstance(identifiers, list) or not identifiers:
        raise ValueError("请求格式无效")
    from .curve_replay import MARKET_SUFFIXES

    remove_records([run_path(key) for key in identifiers], ".gz", optional=(gpu_history.SUFFIX, *MARKET_SUFFIXES),
                   standalone=".sqlite")


def check_result(result, cfg, combos):
    """Reject partial reports, including responses from older single-window workers."""
    windows = requested_ranges(cfg)
    parts = [result, *result.get("extraResults", [])]
    use_benchmark = cfg.get("useBenchmark", True)
    if result["config"] != cfg or len(parts) != len(windows):
        raise ValueError("返回的时段或配置与请求不匹配，请确认工作台版本一致")
    for i, (part, window) in enumerate(zip(parts, windows)):
        if i and (part["start"], part["end"]) != (window["start"], window["end"]):
            raise ValueError("返回的时段与请求不匹配")
        if len(part["rows"]) != len(combos):
            raise ValueError("返回的参数组合与请求不匹配")
        if len(parts) == 1:
            if not use_benchmark and part.get("benchmark", {}) is not None:
                raise ValueError("返回的基准与配置不匹配，请确认工作台版本一致")
            continue
        if any(row["id"] != j or row["params"] != combos[j] for j, row in enumerate(part["rows"])):
            raise ValueError("返回的参数组合与请求不匹配")
        dates = part["dates"]
        if not (
            len(dates) >= 2
            and window["start"] <= part["baseDate"] < dates[0] < dates[-1] <= window["end"]
            and parallel.valid_benchmark(part["benchmark"], len(dates), enabled=use_benchmark)
            and all(len(series) == len(dates) for row in part["rows"] for series in row["curves"].values())
        ):
            raise ValueError(f"时段 {i + 1} 的日期或逐日结果不完整")


def _prepare_report(result, identifier, node_name, *, scheduling=None, encoded=None):
    if risk_free.apply_report(result):
        encoded = None
    extra = {"id": identifier, "time": datetime.now(timezone.utc).isoformat(), "node": node_name}
    if scheduling is not None:
        extra["scheduling"] = scheduling
    # The local worker has already serialized the full, validated result.
    # Append only scheduler-owned fields. Remote/merged results are re-encoded.
    if encoded is not None and result.keys().isdisjoint(extra):
        body = encoded[:-1] + b"," + encode(extra)[1:]
    else:
        body = encode(result | extra)
    result.update(extra)
    best = max(
        result["rows"],
        key=lambda r: r["metrics"]["sharpe"] if r["metrics"]["sharpe"] is not None else -float("inf"),
    )
    metadata = {key: result[key] for key in ("id", "time", "config", "node", "device", "seconds", "source")}
    if "devices" in result:
        metadata["devices"] = result["devices"]
    for key in ("transfer", "scheduling", "mining"):
        if key in result:
            metadata[key] = result[key]
    metadata.update(count=len(result["rows"]), best=best["metrics"], params=best["params"])
    return metadata, gzip.compress(body, compresslevel=3)


def _publish_report(identifier, metadata, compressed):
    path = run_path(identifier)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix, content in ((".gz", compressed), (".json", encode(metadata))):
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(content)
        tmp.chmod(0o600)
        tmp.replace(path.with_suffix(suffix))
    return metadata


def persist(result, identifier, node_name=None):
    return _publish_report(identifier, *_prepare_report(result, identifier, node_name))


def local_target(ordinal, identity, cards):
    """Resolve an explicitly selected local device without consulting remote profiles."""
    if type(ordinal) is not int or not 0 <= ordinal < 256:
        raise ValueError("请选择有效 GPU")
    card = next((c for c in cards if c["available"] and c["index"] == ordinal), None)
    if card is None:
        raise ValueError("所选本机 CUDA 显卡不可用，请重新检测")
    if identity is not None and identity != card["uuid"]:
        raise ValueError("本机显卡列表已更改，请重新选择显卡")
    return {"ordinal": ordinal, "uuid": card["uuid"]}


def _target(cfg, payload, cards, controller, *, mining=False, connected=()):
    if "confirmReplica" in payload and (
        mining or payload.get("confirmPackage") != cfg["dataset"]
        or payload.get("node") is None
    ):
        raise ValueError("远端行情副本只支持自动准备节点的日线回测")
    if "confirmCache" in payload and (
        "confirmPackage" not in payload or payload["confirmCache"] != cfg["dataset"]
        or payload.get("node") is None
    ):
        raise ValueError("请确认要在远端缓存的行情数据集和计算内核")
    ordinal = payload.get("ordinal")
    if type(ordinal) is not int or not 0 <= ordinal < 256:
        raise ValueError("请选择有效 GPU")
    node = None
    package = None
    if payload.get("node") is not None:
        # Defer opening the vault for an already authenticated node. If the
        # group changed or the health check fails, ssh_options requires fresh
        # credentials before it can launch a replacement.
        live = payload["node"] in connected and "confirmReplica" in payload
        node = profile(payload["node"], connected=True) if live else profile(payload["node"])
        if payload.get("confirmHost") != node["host"] or payload.get("confirmPort") != node["port"]:
            raise ValueError("请确认要使用的远程主机和端口")
        if not live and node["auth"] == "password" and not node["hasPassword"]:
            raise ValueError(MISSING_PASSWORD)
        if mining and (payload.get("confirmMining") != cfg["dataset"]
                       or payload.get("confirmPackage") != cfg["dataset"] or "confirmCache" in payload):
            raise ValueError("请确认挖掘节点和要发送的数据集")
        if not mining and cfg["dataset"].startswith("csv-") and "confirmReplica" not in payload:
            raise ValueError(REPLICA_REQUIRED)
        identity = payload.get("uuid")
        if not isinstance(identity, str) or not re.fullmatch(
            r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", identity
        ):
            raise ValueError("请先手动检测并选择远程 GPU")
        # A saved node, a successful probe, and a legacy confirmation are
        # never permission to cache a program or transfer local panels.
        if "confirmPackage" in payload:
            if not auto_prepare(node) or payload["confirmPackage"] != cfg["dataset"]:
                raise ValueError("请重新检测并确认远端运行包和要发送的数据集")
            check_platform(node, payload)
            if controller is None:
                raise ValueError("自动准备需要本机 CUDA 显卡处理行情，请改用远端已有项目")
            package = {"node": check_profile(node), "ordinal": ordinal, "uuid": identity}
            if "confirmReplica" in payload:
                from . import market_sync

                key = market_sync.slot(node, cfg["dataset"])
                try:
                    saved = market_sync.confirmed(key, cfg["dataset"], payload["confirmReplica"])
                except (ValueError, OSError):
                    raise market_check.MarketNotReady({node["id"]: "sync"}) from None
                package.update(marketSlot=key, marketVersion=saved["version"])
            if "confirmCache" in payload:
                package["cache"] = True
            ordinal, identity = controller["index"], controller["uuid"]
        elif not node["root"]:
            raise ValueError("请确认远端运行包和要发送的数据集")
    else:
        if "confirmPackage" in payload:
            raise ValueError("请先选择远程节点")
        identity = local_target(ordinal, payload.get("uuid"), cards)["uuid"]
    request = {"config": cfg, "ordinal": ordinal, "uuid": identity}
    if package:
        request["package"] = package
    return node, request


def _targets(payload, cfg, width, periods, connected=(), *, mining=False):
    # Legacy clients send a single top-level target. Never mix both contracts.
    choices = payload.get("devices", [payload])
    if "devices" in payload and set(payload) - {"devices", "config", "scheduling"}:
        raise ValueError("请仅提交一份显卡选择")
    if not isinstance(choices, list) or not choices or not all(isinstance(c, dict) for c in choices):
        raise ValueError("请选择有效的显卡")
    if len(choices) > width * periods:
        raise ValueError("显卡多于可分配的任务，请增加参数组合或时段，或减少显卡")
    local = [c for c in choices if c.get("node") is None]
    cards = []
    if local or any("confirmPackage" in c for c in choices):
        # A live group needs just the CUDA-visible UUIDs. Its processes
        # re-resolve those on each request. Skip the extra nvidia-smi poll.
        inventory = cuda_runtime()[0] if connected else local_devices()["cards"]
        cards = [c for c in inventory if c["available"]]
    controller = next(
        (card for card in cards if local and card["index"] == local[0].get("ordinal")),
        cards[0] if cards else None,
    )
    targets, slots, identities = [], set(), set()
    for choice in choices:
        node, request = _target(cfg, choice, cards, controller, mining=mining, connected=connected)
        gpu = request.get("package", request)
        slot = (node["id"] if node else None, gpu["ordinal"])
        identity = (gpu["uuid"] or "").lower()
        if slot in slots or (identity and identity in identities):
            raise ValueError("显卡重复，请勿通过多个节点选择同一张物理显卡")
        slots.add(slot)
        identities.add(identity)
        if len(choices) > 1:
            request["shard"] = [len(targets), len(choices)]
            if (
                cfg["dataset"] == "demo"
                and (not node or "package" in request)
                and controller
                and controller["uuid"] != request["uuid"]
            ):
                request["demoUuid"] = controller["uuid"]
        targets.append((node, request))
    return targets


def _terminate(proc):
    if proc.poll() is None:
        try:
            if os.name == "nt":
                # A venv's python.exe can be a redirector. Its child owns
                # the CUDA context and the stdout pipe used by _execute.
                taskkill = os.path.join(os.environ["SystemRoot"], "System32", "taskkill.exe")
                try:
                    subprocess.run(
                        [taskkill, "/PID", str(proc.pid), "/T", "/F"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                        check=True,
                        timeout=5,
                    )
                except (OSError, subprocess.SubprocessError):
                    if proc.poll() is None:
                        proc.terminate()
            else:
                os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def _retire_worker(proc):
    # Popen.__exit__ flushes stdin again on close. After a failed write, that
    # can raise a second BrokenPipeError even though the child has been reaped.
    with suppress(BrokenPipeError), proc:
        _terminate(proc)


def _resident_key(targets, streaming):
    """Only our own local launchers and confirmed replica clients speak this protocol."""
    if os.environ.get("SDV_STUDIO_REUSE_WORKER") == "0" or (not streaming and len(targets) != 1):
        return None
    identity = []
    for node, request in targets:
        package = request.get("package")
        if not request.get("uuid") or bool(node) != bool(package):
            return None
        if node and not (streaming and package.get("marketVersion")):
            return None
        # Includes both UUIDs, host, port, authentication mode, platform,
        # replica slot/version and cache permission. No passwords in this key.
        key = encode([request["ordinal"], request["uuid"], request.get("demoUuid"),
                      package, request["config"]["dataset"] if package else None])
        identity.append((node.get("id") if node else None, key))
    return tuple(identity)


def _workers(value):
    return value if isinstance(value, tuple) else (value,)


class Scheduler:
    def __init__(self, sample_gpu=None):
        self.lock = Lock()
        self._finished = Condition(self.lock)
        self.jobs = OrderedDict()
        self.active = None
        self._monitor_targets = ()
        self._sample_gpu = sample_gpu
        self._processes = {}
        self._idle = None
        self._resident_key = None
        self._closed = False
        self.replaying = None

    def _take_idle(self, key=None):
        """Under the scheduler lock, claim a matching process or retire it."""
        if self._idle is None:
            return None
        identity, proc, timer = self._idle
        self._idle = None
        timer.cancel()
        children = _workers(proc)
        if key == identity and all(child.poll() is None for child in children):
            return children
        for child in children:
            _retire_worker(child)
        return None

    def invalidate_workers(self):
        """Do not keep a session across profile edits or replica maintenance."""
        with self.lock:
            self._take_idle()
            self._resident_key = None

    def _park(self, key, proc):
        def expire():
            with self.lock:
                # A cancelled timer may have already started before a new job.
                if self._idle is not None and self._idle[2] is timer:
                    self._take_idle()

        timer = Timer(_WORKER_IDLE_SECONDS, expire)
        timer.daemon = True
        self._idle = key, proc, timer
        try:
            timer.start()
        except RuntimeError:
            # Losing the optional idle timer must not leave an unbounded worker.
            self._take_idle()
            logger.warning("Cannot start GPU worker idle timer", exc_info=True)

    def close(self):
        """Release any idle CUDA context and stop accepting jobs."""
        with self.lock:
            self._closed = True
            self._take_idle()
            active = self.active
            if active and self.jobs[active].get("stream"):
                self.jobs[active].update(pausing=True, message="正在保存当前批次")
                if self._finished.wait_for(lambda: self.active is None, timeout=2):
                    return
        if active:
            self.cancel(active, expired=True)

    @property
    def process(self):
        return self._processes.get(0)

    def status(self, identifier=None, *, wait=False):
        with self.lock:
            job = self.jobs.get(identifier or self.active)
            if identifier and not job:
                raise ValueError("未找到该任务，服务可能已重启")
            if wait and job and job.get("kind") != "mining":
                self._finished.wait_for(
                    lambda: job["state"] != "running" and (not job.get("stream") or self.active != job["id"]),
                    timeout=0.45,
                )
            return deepcopy(job) if job else None

    def monitor_targets(self, identifier, started_at):
        with self.lock:
            job = self.jobs.get(self.active)
            if (not job or job["id"] != identifier or job["state"] != "running"
                    or job.get("startedAt") != started_at):
                return ()
            return self._monitor_targets

    def submit_strategy(self, strategy_id, *, devices, axes=None, config=None, resume=None):
        """Submit a named strategy directly from Python using the Studio job pipeline."""
        from .strategies import strategy_settings

        return self.submit({
            "config": strategy_settings(strategy_id, axes=axes, config=config),
            "devices": devices,
            "stream": True,
            "resume": resume,
        })

    def submit(self, payload):
        payload = dict(payload)
        streaming = payload.pop("stream", False)
        resume = payload.pop("resume", None)
        if type(streaming) is not bool or (resume is not None and not streaming):
            raise ValueError("请求格式无效")
        cfg = payload.get("config")
        formula = validate(cfg, stream=streaming)
        cfg = strategy_config(cfg, formula)
        risk_free.require_available(cfg)
        # Signal ledgers use the per-window fingerprints and transactional
        # storage of the streaming format, including for a single combination.
        streaming = streaming or formula.signals
        width, periods = len(formula.combos), len(requested_ranges(cfg))
        restored = 0
        if resume is not None:
            with file_lock, stream_store.reader(run_path(resume).with_suffix(".sqlite")) as db:
                checkpoint = stream_store.summary(db)
            if checkpoint["state"] != "paused" or checkpoint["config"] != cfg:
                raise ValueError("断点与当前策略不一致，请恢复原配置")
            restored = checkpoint["done"]
        with self.lock:
            connected = tuple(n for n, _ in self._idle[0] if n) if self._idle else ()
        targets = _targets(payload, cfg, width, periods, connected)
        policy = payload.get("scheduling", "auto" if len(targets) > 1 else "manual")
        targets, decision = routing.schedule(STATE, cfg, formula, targets, policy)
        market_check.require_ready(cfg["dataset"], targets, use_presync=True)
        identifier = resume or uuid.uuid4().hex
        job = {
            "id": identifier,
            "name": cfg["name"],
            "dataset": cfg["dataset"],
            "done": restored,
            "total": width * periods,
            "message": "正在启动 GPU 进程",
            "state": "running",
            "startedAt": time.time_ns() // 1_000_000,
        }
        if streaming:
            job.update(stream=True, resuming=resume is not None, restored=restored)
            for rank, (_, request) in enumerate(targets):
                request.update(stream=True, shard=[rank, len(targets)])
        if decision:
            job.update(scheduling=decision, message=decision["reason"])
        if len(targets) == 1 and not streaming:
            thread = Thread(
                target=self._execute, args=(identifier, *targets[0], formula.combos), daemon=True
            )
        else:
            job["devices"] = [
                {
                    "node": node["name"] if node else None,
                    "ordinal": request.get("package", request)["ordinal"],
                    "done": 0,
                    "total": 0 if (decision and len(targets) > 1) or resume else sum(
                        map(len, parallel.partition(width, periods, i, len(targets)))
                    ),
                    "message": "等待启动",
                }
                for i, (node, request) in enumerate(targets)
            ]
            thread = Thread(target=self._run_group, args=(identifier, targets, formula.combos), daemon=True)
        monitor_targets = []
        for node, request in targets:
            gpu = request.get("package", request)
            profile = {k: v for k, v in node.items() if k != "hasPassword"} if node else None
            monitor_targets.append((profile, gpu["ordinal"], (gpu.get("uuid") or "").lower()))
        return self.start(job, thread, monitor_targets=tuple(monitor_targets))

    def start(self, job, thread, *, monitor_targets=()):
        """Reserve the shared GPU slot for a backtest or a local research plugin."""
        identifier = job["id"]
        with self.lock:
            if self._closed:
                raise ValueError("工作台正在关闭")
            if self.replaying:
                raise ValueError("正在生成成交明细，请稍后再运行回测")
            if self.active:
                raise ValueError("已有任务运行中，请等待完成或取消")
            if job.get("kind") == "mining":
                self._take_idle()
            self.jobs[identifier] = job
            self.jobs.move_to_end(identifier)
            self.active = identifier
            self._monitor_targets = monitor_targets
            while len(self.jobs) > 32:
                self.jobs.popitem(last=False)
            try:
                thread.start()
            except Exception:
                self.active = None
                self._monitor_targets = ()
                del self.jobs[identifier]
                raise
            return deepcopy(job)

    def pause(self, identifier):
        with self.lock:
            if not identifier or identifier != self.active:
                raise ValueError("该任务已经结束")
            job = self.jobs[identifier]
            if not job.get("stream") or job["state"] != "running":
                raise ValueError("该任务不支持暂停")
            job.update(pausing=True, message="正在保存当前批次")
            return deepcopy(job)

    def cancel(self, identifier, expired=False):
        with self.lock:
            if not identifier or identifier != self.active or self.jobs[identifier]["state"] != "running":
                if expired:
                    return
                raise ValueError("该任务已经结束")
            job = self.jobs[identifier]
            message = "运行超时，请缩小网格" if expired else "已取消回测"
            if job.get("kind") == "mining":
                message = "因子挖掘超时，请减少轮数或候选数" if expired else "已取消因子挖掘"
            job.update(
                state="error" if expired else "cancelled",
                message=message,
            )
            self._finished.notify_all()
            self._stop()
            return deepcopy(job)

    def _stop(self):
        for proc in self._processes.values():
            _terminate(proc)

    def _retire_probe(self, rank):
        # Called with the scheduler lock held. A worker that already exited
        # must still report its real failure through the usual error path.
        proc = self._processes.get(rank)
        if proc is None or proc.poll() is not None:
            return False
        _terminate(proc)
        return True

    def _progress(self, job, rank, done, message):
        with self.lock:
            if job["state"] != "running":
                return
            item = job["devices"][rank] if "devices" in job else job
            if type(done) is not int or not item["done"] <= done <= item["total"]:
                raise ValueError("GPU 返回的进度与分配的任务不一致")
            item.update(done=done, message=str(message)[:200])
            if "devices" in job:
                lanes = job["devices"]
                job.update(done=sum(d["done"] for d in lanes), message=f"{len(lanes)} 张显卡并行回测")

    def _claim(self, job, rank, guided, window):
        with self.lock:
            if job["state"] != "running":
                return []
            lane = job["devices"][rank]
            if lane["done"] != lane["total"]:
                raise ValueError("GPU 返回的进度与分配的任务不一致")
            batch = guided.claim(rank, window, time.monotonic())
            lane["total"] += len(batch)
            return batch

    def _worker(self, job, rank, node, request, guided=None):
        expected_selection = custom_selection(request["config"])
        target = None if "package" in request else node
        check_grid = target is not None
        if check_grid:
            # A separately installed project can accept today's config while
            # silently running an older FP32 engine. Require its own response.
            request = request | {"checkGrid": True}
        stream = request.get("stream")
        with self.lock:
            if job["state"] != "running":
                return None, None
            keep = self._resident_key is not None
            proc = self._processes.get(rank)
            # Invalidation during a run forbids parking but must not change
            # the framing of processes already taken from the idle pool.
            keep = keep or proc is not None
        if proc is not None and "package" in request:
            # Check the existing SSH connection before any claim. A dead
            # connection can be replaced without replaying a single row.
            try:
                proc.stdin.write(b"{}\n")
                proc.stdin.flush()
                alive = proc.stdout.readline() == b'{"alive":true}\n'
            except BrokenPipeError:
                alive = False
            if not alive:
                with self.lock:
                    self._processes.pop(rank, None)
                    _retire_worker(proc)
                proc = None
        auth = ssh_options(node) if proc is None else nullcontext({})
        with auth as options:
            # A local persistent worker may handle both streaming and regular requests.
            # Binary curve transport is private to local Studio processes.
            if proc is None and target is None:
                env = dict(options.get("env", os.environ))
                env[stream_wire.FORMAT_ENV] = stream_wire.FORMAT
                options = dict(options, env=env)
            if proc is None:
                duplex = guided and (not keep or guided.size > 1 or node)
                command = worker_command(target, guided=True) if duplex else worker_command(target)
                with self.lock:
                    if job["state"] != "running":
                        return None, None
                    proc = subprocess.Popen(
                        [*command, "--persistent"] if keep else command,
                        cwd=ROOT,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL if node and node["auth"] == "password" else None,
                        start_new_session=os.name == "posix",
                        **options,
                    )
                    self._processes[rank] = proc
            result = encoded = None
            try:
                with nullcontext() if keep else proc:
                    try:
                        # Only our local package controller speaks lookahead.
                        ahead = stream and "package" in request and guided is not None
                        proc.stdin.write(encode(request | {"prefetch": True} if ahead else request) + b"\n")
                        if guided or keep:
                            proc.stdin.flush()
                        else:
                            proc.stdin.close()
                        for line in proc.stdout:
                            if not line.startswith(b"{"):
                                continue
                            event = json.loads(line)
                            if check_grid and "error" not in event:
                                if event != {"grid": ["float64", 16, 32]}:
                                    raise ValueError("计算节点未确认全 FP64 和 16 组 × 32 天，请更新远端 Studio 后重试")
                                check_grid = False
                                continue
                            if stream and "batch" in event and not guided.begin_batch(rank):
                                break
                            if "curveFormat" in event or "curveBytes" in event:
                                if not stream or target is not None or not guided.ready[rank] or result is not None:
                                    raise ValueError("显卡返回了意外的曲线数据")
                                days = len(guided.store.parts[guided.window[rank]]["dates"])
                                event = stream_wire.read_batch(proc.stdout, event, days)
                            if "error" in event:
                                raise ValueError(event["error"])
                            # Check before accepting any result, including partial streamed rows.
                            if expected_selection is not None:
                                if event.get("selection") != expected_selection:
                                    raise ValueError("计算节点未确认多空比例，请更新 Studio 后重试")
                                expected_selection = None
                                continue
                            if stream and "package" in request and "packageReady" in event:
                                if event["packageReady"] is not True or event.keys() - {"packageReady", "roundTripSeconds"}:
                                    raise ValueError("显卡返回的进度与分配的任务不一致")
                                guided.package_ready(rank, event.get("roundTripSeconds"))
                            elif stream and ("window" in event or "batch" in event):
                                if result is not None:
                                    raise ValueError("显卡重复返回了回测结果")
                                guided.receive(rank, event)
                            elif "prefetch" in event:
                                if not ahead or result is not None or len(event) != 1:
                                    raise ValueError("显卡预取请求无效")
                                proc.stdin.write(encode(guided.prefetch(rank, event["prefetch"])) + b"\n")
                                proc.stdin.flush()
                            elif "claim" in event:
                                if not guided or result is not None or len(event) != 1:
                                    raise ValueError("显卡任务分配无效")
                                batch = (guided.claim(rank, event["claim"]) if stream
                                         else self._claim(job, rank, guided, event["claim"]))
                                proc.stdin.write(encode(batch) + b"\n")
                                proc.stdin.flush()
                                if not keep and guided.window[rank] == guided.periods:
                                    proc.stdin.close()
                            elif "result" in event:
                                if result is not None:
                                    raise ValueError("显卡重复返回了回测结果")
                                if guided and guided.window[rank] != guided.periods:
                                    raise ValueError("显卡未返回分配的时段")
                                result = event["result"]
                                if keep:
                                    # Only use the compact single-key envelope emitted by
                                    # our own worker. Other JSON layouts take the safe path.
                                    prefix = b'{"result":'
                                    if len(event) == 1 and line.startswith(prefix + b"{") and line.endswith(b"}}\n"):
                                        encoded = line[len(prefix):-2]
                                    break
                            elif "done" in event:
                                if stream:
                                    # Only committed rows count toward streaming progress.
                                    with self.lock:
                                        job["devices"][rank]["message"] = str(event["message"])[:200]
                                    continue
                                if "devices" in job and event.get("total") != job["devices"][rank]["total"]:
                                    raise ValueError(
                                        "任务数量不匹配，请更新远端 Studio 或使用自动准备运行包"
                                    )
                                self._progress(job, rank, event["done"], event["message"])
                    except Exception:
                        _terminate(proc)
                        raise
            except BrokenPipeError:
                # An older installation can exit before reading the first
                # request. Use the same diagnostic as an early EOF below.
                if result is not None:
                    raise
            finally:
                # Keep a reusable process cancellable through validation and
                # persistence. Only a fully published job may return it to idle.
                if not keep:
                    with self.lock:
                        self._processes.pop(rank, None)
        if stream and rank in guided.retired and result is None:
            return None, None
        if proc.returncode or result is None:
            if node and node["auth"] == "password" and proc.returncode == 255:
                raise ValueError("SSH 连接中断，请检查主机指纹、账号和密码，再重新检测显卡")
            if guided and target and proc.returncode != 255 and (stream or not any(guided.assigned[rank])):
                raise ValueError("远端项目未能启动动态分配，请更新远端 Studio 或使用自动准备运行包")
            if node:
                raise ValueError("远程任务中断，请检查 SSH、项目路径、远端环境及行情文件")
            raise ValueError("GPU 进程提前结束，请检查本机驱动、显存和服务日志")
        if stream:
            guided.flush(rank)
        elif "devices" in job:
            self._progress(job, rank, job["devices"][rank]["total"], "已完成")
        return result, encoded

    def _execute(self, identifier, node, request, combos):
        self._run_group(identifier, [(node, request)], combos)

    def _fail(self, job, exc, label=""):
        with self.lock:
            if job["state"] == "running":
                job.update(state="error", message=(label + str(exc))[:500])
                self._stop()
                logger.warning("Job %s: %s", job["id"], exc, exc_info=not isinstance(exc, ValueError))

    def _run_group(self, identifier, targets, combos):
        started = time.monotonic()
        job = self.jobs[identifier]
        timer = Timer(1800, self.cancel, args=(identifier, True))
        timer.daemon = True
        pool = None
        pipeline = None
        capture = None
        label = ""
        node, request = targets[0]
        try:
            if self._sample_gpu and self._monitor_targets:
                def sample(cards, started_at):
                    if job["state"] == "running":
                        return self._sample_gpu(cards, started_at)

                capture = gpu_history.Capture(job["startedAt"], self._monitor_targets, sample)
                try:
                    capture.start()
                except RuntimeError:
                    logger.warning("Cannot start backtest GPU history", exc_info=True)
                    capture = None
            with self.lock:
                self._resident_key = _resident_key(targets, job.get("stream"))
                ready = self._take_idle(self._resident_key)
                if ready:
                    self._processes.update(enumerate(ready))
            if job.get("stream"):
                pipeline = Pipeline(run_path(identifier).with_suffix(".sqlite"), self, job, targets, combos)
            else:
                timer.start()
            cfg = request["config"]
            encoded = None
            if len(targets) == 1 and not pipeline:
                result, encoded = self._worker(job, 0, node, request)
                name = node["name"] if node else None
            else:
                results = [None] * len(targets)
                guided = pipeline
                if not pipeline and "scheduling" in job:
                    guided = parallel.Guided(len(combos), len(requested_ranges(cfg)), len(targets))
                # Handle errors before shutdown waits for the other processes.
                pool = ThreadPoolExecutor(max_workers=len(targets), thread_name_prefix="studio-gpu")
                futures = {
                    pool.submit(self._worker, job, i, *target, guided): i for i, target in enumerate(targets)
                }
                for future in (pipeline.completed(futures) if pipeline else as_completed(futures)):
                    rank = futures[future]
                    lane = job["devices"][rank]
                    label = f"{lane['node'] or '本机'} GPU {lane['ordinal']} · "
                    results[rank], _ = future.result()
                    label = ""
                if job["state"] != "running":
                    return
                if pipeline:
                    stats = pipeline.verify(results)
                    with self.lock:
                        if job["state"] != "running":
                            return
                        complete = not job.get("pausing") or job["done"] == job["total"]
                        pipeline.store.finish(stats, time.monotonic() - started, complete)
                        if capture:
                            capture.save(run_path(identifier))
                        job.update(state="done" if complete else "paused", pausing=False,
                                   message="回测完成" if complete else "回测已暂停，进度已保存")
                        if complete:
                            self._observe(targets, dict(stats, config=cfg))
                    return
                result = parallel.merge(results, cfg, combos, targets, time.monotonic() - started, guided=guided)
                names = list(dict.fromkeys(d["node"] or "本机" for d in result["devices"]))
                name = " + ".join(names) if any(n for n, _ in targets) else None
            if job["state"] != "running":
                return
            check_result(result, cfg, combos)
            # Compression can take longer than the compute stage. Allow status
            # and cancellation while preparing it, then serialize publication.
            prepared = _prepare_report(result, identifier, name, scheduling=job.get("scheduling"), encoded=encoded)
            with self.lock:
                if job["state"] == "running":
                    _publish_report(identifier, *prepared)
                    if capture:
                        capture.save(run_path(identifier))
                    self._observe(targets, result)
                    job.update(state="done", message="回测完成", done=job["total"])
        except Exception as exc:  # noqa: BLE001 - report any worker failure at the job boundary
            self._fail(job, exc, label)
        finally:
            timer.cancel()
            if capture:
                capture.stop()
            if pool is not None:
                pool.shutdown(cancel_futures=True)
            if pipeline:
                try:
                    pipeline.close()
                    discard = job["state"] == "cancelled" or (job["state"] == "error" and not job["done"])
                    if discard and not job["resuming"]:
                        remove_run(identifier)
                    elif capture and job["state"] == "error" and job["done"]:
                        capture.save(run_path(identifier))
                except (OSError, sqlite3.Error):
                    # A reader can temporarily keep a database open on Windows.
                    # Always release the GPU slot, even if report cleanup fails.
                    logger.exception("Cannot close or remove report %s", identifier)
            with self.lock:
                # The whole group becomes eligible only after successful
                # publication. A cancelled, retired or failed lane poisons it.
                key, self._resident_key = self._resident_key, None
                children = tuple(self._processes[i] for i in sorted(self._processes))
                if (key and not self._closed and job["state"] == "done"
                        and len(children) == len(targets) and all(p.poll() is None for p in children)
                        and not (pipeline and pipeline.retired)):
                    self._park(key, children[0] if len(children) == 1 else children)
                else:
                    for child in children:
                        _retire_worker(child)
                self.active = None
                self._monitor_targets = ()
                self._processes.clear()
                self._finished.notify_all()

    @staticmethod
    def _observe(targets, result):
        try:
            routing.observe(STATE, targets, result)
        except (OSError, TypeError, KeyError, ValueError, OverflowError):
            logger.warning("Cannot update optional GPU timing hints", exc_info=True)
