"""One cancellable backtest at a time, on one or more explicitly selected GPUs."""

import gzip
import json
import logging
import os
import re
import signal
import subprocess
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
from threading import Lock, Thread, Timer

from . import parallel, routing
from .devices import (
    MISSING_PASSWORD,
    auto_prepare,
    check_platform,
    check_profile,
    local_devices,
    profile,
    ssh_options,
    worker_command,
)
from .engine import validate
from .market import ROOT, STATE, requested_ranges
from .records import file_lock, remove_records

logger = logging.getLogger(__name__)


def encode(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def run_path(identifier):
    if not isinstance(identifier, str) or not re.fullmatch("[0-9a-f]{32}", identifier):
        raise ValueError("回测编号无效")
    return STATE / "runs" / identifier


def history():
    reports = []
    with file_lock:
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
    remove_records([run_path(key) for key in identifiers], ".gz")


def check_result(result, cfg, combos):
    """Reject partial reports, including responses from older single-window workers."""
    windows = requested_ranges(cfg)
    parts = [result, *result.get("extraResults", [])]
    if result["config"] != cfg or len(parts) != len(windows):
        raise ValueError("返回的时段或配置与请求不匹配，请确认工作台版本一致")
    for i, (part, window) in enumerate(zip(parts, windows)):
        if i and (part["start"], part["end"]) != (window["start"], window["end"]):
            raise ValueError("返回的时段与请求不匹配")
        if len(part["rows"]) != len(combos):
            raise ValueError("返回的参数组合与请求不匹配")
        if len(parts) == 1:
            continue
        if any(row["id"] != j or row["params"] != combos[j] for j, row in enumerate(part["rows"])):
            raise ValueError("返回的参数组合与请求不匹配")
        dates = part["dates"]
        if not (
            len(dates) >= 2
            and window["start"] <= part["baseDate"] < dates[0] < dates[-1] <= window["end"]
            and all(len(series) == len(dates) for series in part["benchmark"].values())
            and all(len(series) == len(dates) for row in part["rows"] for series in row["curves"].values())
        ):
            raise ValueError(f"时段 {i + 1} 的日期或逐日结果不完整")


def persist(result, identifier, node_name=None):
    path = run_path(identifier)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.update(id=identifier, time=datetime.now(timezone.utc).isoformat(), node=node_name)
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
    for suffix, content in (
        (".gz", gzip.compress(encode(result), compresslevel=3)),
        (".json", encode(metadata)),
    ):
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(content)
        tmp.chmod(0o600)
        tmp.replace(path.with_suffix(suffix))
    return metadata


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


def _target(cfg, payload, cards, controller, *, mining=False):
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
        node = profile(payload["node"])
        if payload.get("confirmHost") != node["host"] or payload.get("confirmPort") != node["port"]:
            raise ValueError("请确认要使用的远程主机和端口")
        if node["auth"] == "password" and not node["hasPassword"]:
            raise ValueError(MISSING_PASSWORD)
        if mining and (payload.get("confirmMining") != cfg["dataset"]
                       or payload.get("confirmPackage") != cfg["dataset"] or "confirmCache" in payload):
            raise ValueError("请确认挖掘节点和要发送的数据集")
        if not mining and cfg["dataset"].startswith("csv-"):
            raise ValueError("本地导入的 CSV 不会发送到远程，请选择本机 GPU")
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


def _targets(payload, cfg, width, periods, *, mining=False):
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
        cards = [c for c in local_devices()["cards"] if c["available"]]
    controller = next(
        (card for card in cards if local and card["index"] == local[0].get("ordinal")),
        cards[0] if cards else None,
    )
    targets, slots, identities = [], set(), set()
    for choice in choices:
        node, request = _target(cfg, choice, cards, controller, mining=mining)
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


class Scheduler:
    def __init__(self):
        self.lock = Lock()
        self.jobs = OrderedDict()
        self.active = None
        self._processes = {}

    @property
    def process(self):
        return self._processes.get(0)

    def status(self, identifier=None):
        with self.lock:
            job = self.jobs.get(identifier or self.active)
            if identifier and not job:
                raise ValueError("未找到该任务，服务可能已重启")
            return deepcopy(job) if job else None

    def submit(self, payload):
        cfg = payload.get("config")
        formula = validate(cfg)
        width, periods = len(formula.combos), len(requested_ranges(cfg))
        targets = _targets(payload, cfg, width, periods)
        policy = payload.get("scheduling", "auto" if len(targets) > 1 else "manual")
        targets, decision = routing.schedule(STATE, cfg, formula, targets, policy)
        identifier = uuid.uuid4().hex
        job = {
            "id": identifier,
            "name": cfg["name"],
            "dataset": cfg["dataset"],
            "done": 0,
            "total": width * periods,
            "message": "正在启动 GPU 进程",
            "state": "running",
        }
        if decision:
            job.update(scheduling=decision, message=decision["reason"])
        if len(targets) == 1:
            thread = Thread(
                target=self._execute, args=(identifier, *targets[0], formula.combos), daemon=True
            )
        else:
            job["devices"] = [
                {
                    "node": node["name"] if node else None,
                    "ordinal": request.get("package", request)["ordinal"],
                    "done": 0,
                    "total": 0 if decision else sum(map(len, parallel.partition(width, periods, i, len(targets)))),
                    "message": "等待启动",
                }
                for i, (node, request) in enumerate(targets)
            ]
            thread = Thread(target=self._run_group, args=(identifier, targets, formula.combos), daemon=True)
        return self.start(job, thread)

    def start(self, job, thread):
        """Reserve the shared GPU slot for a backtest or a local research plugin."""
        identifier = job["id"]
        with self.lock:
            if self.active:
                raise ValueError("已有任务运行中，请等待完成或取消")
            self.jobs[identifier] = job
            self.active = identifier
            while len(self.jobs) > 32:
                self.jobs.popitem(last=False)
            try:
                thread.start()
            except Exception:
                self.active = None
                del self.jobs[identifier]
                raise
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
            self._stop()
            return deepcopy(job)

    def _stop(self):
        for proc in self._processes.values():
            _terminate(proc)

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
        with ssh_options(node) as options:
            target = None if "package" in request else node
            command = worker_command(target, guided=True) if guided else worker_command(target)
            with self.lock:
                if job["state"] != "running":
                    return
                proc = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL if node and node["auth"] == "password" else None,
                    start_new_session=os.name == "posix",
                    **options,
                )
                self._processes[rank] = proc
            result = None
            try:
                with proc:
                    try:
                        proc.stdin.write(encode(request) + b"\n")
                        if guided:
                            proc.stdin.flush()
                        else:
                            proc.stdin.close()
                        for line in proc.stdout:
                            if not line.startswith(b"{"):
                                continue
                            event = json.loads(line)
                            if "error" in event:
                                raise ValueError(event["error"])
                            if "claim" in event:
                                if not guided or result is not None or len(event) != 1:
                                    raise ValueError("显卡任务分配无效")
                                batch = self._claim(job, rank, guided, event["claim"])
                                proc.stdin.write(encode(batch) + b"\n")
                                proc.stdin.flush()
                                if guided.window[rank] == guided.periods:
                                    proc.stdin.close()
                            elif "result" in event:
                                if result is not None:
                                    raise ValueError("显卡重复返回了回测结果")
                                if guided and guided.window[rank] != guided.periods:
                                    raise ValueError("显卡未返回分配的时段")
                                result = event["result"]
                            elif "done" in event:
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
                with self.lock:
                    self._processes.pop(rank, None)
        if proc.returncode or result is None:
            if node and node["auth"] == "password" and proc.returncode == 255:
                raise ValueError("SSH 连接中断，请检查主机指纹、账号和密码，再重新检测显卡")
            if guided and target and proc.returncode != 255 and not any(guided.assigned[rank]):
                raise ValueError("远端项目未能启动动态分配，请更新远端 Studio 或使用自动准备运行包")
            if node:
                raise ValueError("远程任务中断，请检查 SSH、项目路径、远端环境及行情文件")
            raise ValueError("GPU 进程提前结束，请检查本机驱动、显存和服务日志")
        if "devices" in job:
            self._progress(job, rank, job["devices"][rank]["total"], "已完成")
        return result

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
        label = ""
        try:
            timer.start()
            node, request = targets[0]
            cfg = request["config"]
            if len(targets) == 1:
                result = self._worker(job, 0, node, request)
                name = node["name"] if node else None
            else:
                results = [None] * len(targets)
                guided = None
                if "scheduling" in job:
                    guided = parallel.Guided(len(combos), len(requested_ranges(cfg)), len(targets))
                # Handle errors before shutdown waits for the other processes.
                pool = ThreadPoolExecutor(max_workers=len(targets), thread_name_prefix="studio-gpu")
                futures = {
                    pool.submit(self._worker, job, i, *target, guided): i for i, target in enumerate(targets)
                }
                for future in as_completed(futures):
                    rank = futures[future]
                    lane = job["devices"][rank]
                    label = f"{lane['node'] or '本机'} GPU {lane['ordinal']} · "
                    results[rank] = future.result()
                    label = ""
                if job["state"] != "running":
                    return
                result = parallel.merge(results, cfg, combos, targets, time.monotonic() - started, guided=guided)
                names = list(dict.fromkeys(d["node"] or "本机" for d in result["devices"]))
                name = " + ".join(names) if any(n for n, _ in targets) else None
            if job["state"] != "running":
                return
            check_result(result, cfg, combos)
            if "scheduling" in job:
                result["scheduling"] = job["scheduling"]
            with self.lock:
                if job["state"] == "running":
                    persist(result, identifier, name)
                    try:
                        routing.observe(STATE, targets, result)
                    except (OSError, TypeError, KeyError, ValueError, OverflowError):
                        logger.warning("Cannot update optional GPU timing hints", exc_info=True)
                    job.update(state="done", message="回测完成", done=job["total"])
        except Exception as exc:  # noqa: BLE001 - report any worker failure at the job boundary
            self._fail(job, exc, label)
        finally:
            timer.cancel()
            if pool is not None:
                pool.shutdown(cancel_futures=True)
            with self.lock:
                self._stop()
                self.active = None
                self._processes.clear()
