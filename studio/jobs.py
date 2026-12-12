"""One cancellable local or explicitly selected remote GPU job at a time."""

import gzip
import json
import logging
import os
import re
import signal
import subprocess
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from threading import Lock, Thread, Timer

from .devices import (
    MISSING_PASSWORD,
    auto_prepare,
    check_profile,
    local_devices,
    profile,
    ssh_options,
    worker_command,
)
from .engine import validate
from .market import ROOT, STATE, requested_ranges

logger = logging.getLogger(__name__)


def encode(obj):
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def run_path(identifier):
    if not isinstance(identifier, str) or not re.fullmatch("[0-9a-f]{32}", identifier):
        raise ValueError("回测编号无效")
    return STATE / "runs" / identifier


def history():
    reports = []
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
    path = run_path(identifier)
    path.with_suffix(".json").unlink()
    path.with_suffix(".gz").unlink(missing_ok=True)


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


class Scheduler:
    def __init__(self):
        self.lock = Lock()
        self.jobs = OrderedDict()
        self.active = None
        self.process = None

    def status(self, identifier=None):
        with self.lock:
            job = self.jobs.get(identifier or self.active)
            if identifier and not job:
                raise ValueError("未找到该任务，服务可能已重启")
            return job.copy() if job else None

    def submit(self, payload):
        cfg, ordinal = payload.get("config"), payload.get("ordinal")
        formula = validate(cfg)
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
            if cfg["dataset"].startswith("csv-"):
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
                controller = next((g for g in local_devices()["cards"] if g["available"]), None)
                if controller is None:
                    raise ValueError("自动准备需要本机 CUDA 显卡处理行情，请改用远端已有项目")
                package = {"node": check_profile(node), "ordinal": ordinal, "uuid": identity}
                ordinal, identity = controller["index"], controller["uuid"]
            elif not node["root"]:
                raise ValueError("请确认远端运行包和要发送的数据集")
        else:
            if "confirmPackage" in payload:
                raise ValueError("请先选择远程节点")
            cards = local_devices()["cards"]
            card = next((c for c in cards if c["available"] and c["index"] == ordinal), None)
            if card is None:
                raise ValueError("所选本机 CUDA 显卡不可用，请重新检测")
            identity = card["uuid"]
            if payload.get("uuid") is not None and payload["uuid"] != identity:
                raise ValueError("本机显卡列表已更改，请重新选择显卡")
        identifier = uuid.uuid4().hex
        job = {
            "id": identifier,
            "name": cfg["name"],
            "done": 0,
            "total": len(formula.combos) * len(requested_ranges(cfg)),
            "message": "正在启动 GPU 进程",
            "state": "running",
        }
        with self.lock:
            if self.active:
                raise ValueError("已有任务运行中，请等待完成或取消")
            self.jobs[identifier] = job
            self.active = identifier
            while len(self.jobs) > 32:
                self.jobs.popitem(last=False)
        request = {"config": cfg, "ordinal": ordinal, "uuid": identity}
        if package:
            request["package"] = package
        Thread(
            target=self._execute,
            args=(identifier, node, request, formula.combos),
            daemon=True,
        ).start()
        return job.copy()

    def cancel(self, identifier, expired=False):
        with self.lock:
            if not identifier or identifier != self.active or self.jobs[identifier]["state"] != "running":
                if expired:
                    return
                raise ValueError("该任务已经结束")
            job = self.jobs[identifier]
            job.update(
                state="error" if expired else "cancelled",
                message="运行超时，请缩小网格" if expired else "已取消回测",
            )
            self._stop()
            return job.copy()

    def _stop(self):
        proc = self.process
        if proc and proc.poll() is None:
            try:
                if os.name == "nt":
                    # A venv's python.exe can be a redirector. Its child owns
                    # the CUDA context and the stdout pipe used by _execute.
                    taskkill = os.path.join(os.environ["SystemRoot"], "System32", "taskkill.exe")
                    try:
                        subprocess.run(
                            [taskkill, "/PID", str(proc.pid), "/T", "/F"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=subprocess.CREATE_NO_WINDOW, check=True, timeout=5,
                        )
                    except (OSError, subprocess.SubprocessError):
                        if proc.poll() is None:
                            proc.terminate()
                else:
                    os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def _execute(self, identifier, node, request, combos):
        job = self.jobs[identifier]
        timer = Timer(1800, self.cancel, args=(identifier, True))
        timer.daemon = True
        try:
            with ssh_options(node) as options:
                with self.lock:
                    if job["state"] != "running":
                        return
                    proc = subprocess.Popen(
                        worker_command(None if "package" in request else node),
                        cwd=ROOT,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL if node and node["auth"] == "password" else None,
                        start_new_session=os.name == "posix",
                        **options,
                    )
                    self.process = proc
                timer.start()
                with proc:
                    proc.stdin.write(encode(request))
                    proc.stdin.close()
                    result = None
                    for line in proc.stdout:
                        if not line.startswith(b"{"):
                            continue
                        event = json.loads(line)
                        if "result" in event:
                            result = event["result"]
                        elif "error" in event:
                            raise ValueError(event["error"])
                        elif "done" in event:
                            with self.lock:
                                if job["state"] == "running":
                                    job.update(done=event["done"], message=event["message"])
            if proc.returncode or result is None:
                if node and node["auth"] == "password" and proc.returncode == 255:
                    raise ValueError("SSH 连接中断，请检查主机指纹、账号和密码，再重新检测显卡")
                if node:
                    raise ValueError("远程任务中断，请检查 SSH、项目路径、远端环境及行情文件")
                raise ValueError("GPU 进程提前结束，请检查本机驱动、显存和服务日志")
            check_result(result, request["config"], combos)
            with self.lock:
                if job["state"] == "running":
                    persist(result, identifier, node["name"] if node else None)
                    job.update(state="done", message="回测完成", done=job["total"])
        except Exception as exc:
            with self.lock:
                if job["state"] == "running":
                    job.update(state="error", message=str(exc)[:500])
                    logger.warning("Job %s: %s", identifier, exc, exc_info=not isinstance(exc, ValueError))
        finally:
            timer.cancel()
            with self.lock:
                self._stop()
                self.active = None
                self.process = None
