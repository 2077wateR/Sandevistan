"""One confirmed group of daily replica operations. Status checks are always local."""

import json
import os
import subprocess
import sys
import uuid
from contextlib import contextmanager
from copy import deepcopy
from threading import Lock, Thread

from . import devices, market, market_check, market_sync
from .jobs import _terminate


def _settings(obj):
    action, targets, dataset = obj.get("action"), obj.get("targets"), obj.get("dataset")
    market_sync.check_dataset(dataset)
    if (action not in ("sync", "verify", "clear") or obj.get("confirmAction") != action
            or not isinstance(targets, list) or not targets
            or (action == "clear" and len(targets) != 1)):
        raise ValueError("请确认行情操作、数据集和目标节点")
    stamp = obj.get("stamp")
    if action != "clear":
        try:
            expected = market_sync.source_info(dataset)["stamp"]
        except FileNotFoundError:
            raise ValueError("本机行情已变化，请刷新后再确认") from None
        if stamp != expected:
            raise ValueError("本机行情已变化，请刷新后再确认")
    nodes = {}
    for entry in targets:
        if not isinstance(entry, dict) or type(entry.get("confirmPort")) is not int:
            raise ValueError("目标节点无效")
        node = devices.profile(entry.get("id"))
        if (not devices.auto_prepare(node) or node["id"] in nodes
                or entry.get("confirmHost") != node["host"] or entry.get("confirmPort") != node["port"]):
            raise ValueError("请确认自动准备节点的主机和端口，不能重复选择")
        devices.check_platform(node, entry)
        if node["auth"] == "password" and not node["hasPassword"]:
            raise ValueError(devices.MISSING_PASSWORD)
        nodes[node["id"]] = node
    return dataset, action, stamp, nodes


class MarketTasks:
    def __init__(self):
        self.lock = Lock()
        self.job = None
        self.proc = None
        self.thread = None
        self.checks = set()

    @contextmanager
    def checking(self, payload, *, research=False):
        """Reserve only the chosen replicas, without holding the lock during SSH."""
        config = payload if research else payload.get("config")
        targets = payload.get("devices", [] if research else [payload])
        dataset = config.get("dataset") if isinstance(config, dict) else None
        if not isinstance(dataset, str) or not isinstance(targets, list):
            yield
            return
        remote = [target for target in targets
                  if isinstance(target, dict) and isinstance(target.get("node"), str)]
        if not remote:
            yield
            return
        slots = {(dataset, target["node"]) for target in remote}
        managed = [t for t in remote if not research and "confirmPackage" in t]
        if managed:
            market_sync.check_backtest_width(dataset)
        with self.lock:
            busy = slots & self.checks
            if self.job and self.job["running"]:
                busy.update(slots.intersection((self.job["dataset"], key) for key in self.job["items"]))
            if busy:
                raise market_check.MarketNotReady({key: "busy" for _, key in busy})
            # A failed repair can leave a matching older receipt on disk.
            items = self.job["items"] if self.job and self.job["dataset"] == dataset else {}
            missing = {t["node"]: "sync" for t in managed
                       if not t.get("confirmReplica")
                       or items.get(t["node"], {}).get("state") in ("failed", "cancelled")}
            if missing:
                raise market_check.MarketNotReady(missing)
            self.checks.update(slots)
        try:
            yield
        finally:
            with self.lock:
                self.checks.difference_update(slots)

    def update_profile(self, obj, *, remove=False):
        # A profile edit must not detach the address of an in-flight replica.
        with self.lock:
            key = obj.get("id")
            if self.job and isinstance(key, str) and key in self.job["items"]:
                if self.job["running"]:
                    raise ValueError("请等待当前节点的行情操作结束")
                self.job["items"].pop(key)
            return devices.update_profile(obj, remove=remove)

    def remove_dataset(self, key):
        with self.lock:
            if self.job and self.job["running"] and self.job["dataset"] == key:
                raise ValueError("任务正在使用这份行情，请在任务结束后删除")
            market.remove_dataset(key)

    def status(self, dataset="daily"):
        market_sync.check_dataset(dataset)
        with self.lock:
            task = deepcopy(self.job)
        if task and task["dataset"] != dataset and not task["running"]:
            task = None
        try:
            source = market_sync.source_info(dataset)
            error = None
        except market_sync.MarketTooWide as exc:
            source = None
            error = str(exc)
        except (ValueError, OSError, TypeError, IndexError, EOFError, OverflowError):
            source = None
            error = "本机没有可同步的日线行情，请检查数据目录和各字段维度"
        copies = {}
        with devices.PROFILE_LOCK:
            nodes = devices._read_profiles()
        for node in nodes:
            if not devices.auto_prepare(node):
                continue
            key = market_sync.slot(node, dataset)
            try:
                row = market_sync.receipt(key)
                if not row:
                    continue
                if row.get("dataset", "daily") != dataset:
                    raise ValueError("本机同步记录损坏，请重新同步")
                current = source and row["stamp"] == source["stamp"]
                state = "ready" if current else "stale" if row["stamp"] else "invalid"
                copies[node["id"]] = {
                    "state": state, "size": row["size"],
                    "version": row["version"], "checked": row["checked"],
                }
            except (ValueError, OSError, KeyError):
                copies[node["id"]] = {"state": "invalid"}
        return {"dataset": dataset, "source": source, "error": error, "copies": copies, "task": task}

    def start(self, obj):
        with self.lock:
            if self.job and self.job["running"]:
                raise ValueError("已有行情操作正在进行")
            dataset, action, stamp, nodes = _settings(obj)
            if any((dataset, key) in self.checks for key in nodes):
                raise ValueError("请等待当前节点的行情操作结束")
            job = {
                "dataset": dataset,
                "id": uuid.uuid4().hex, "action": action, "running": True, "cancelled": False,
                "items": {key: {"state": "waiting", "done": 0, "uploaded": 0} for key in nodes},
            }
            self.job = job
            self.thread = Thread(target=self._run, args=(job, stamp, nodes), daemon=True)
            try:
                self.thread.start()
            except RuntimeError:
                self.job = None
                raise
        return self.status(dataset)

    def cancel(self, identifier):
        with self.lock:
            if (not self.job or self.job["id"] != identifier or not self.job["running"]
                    or self.job["action"] == "clear"):
                raise ValueError("行情操作已结束，请刷新")
            self.job["cancelled"] = True
            dataset = self.job["dataset"]
            if self.proc:
                _terminate(self.proc)
        return self.status(dataset)

    def close(self):
        with self.lock:
            thread = self.thread
            if self.job and self.job["running"]:
                self.job["cancelled"] = True
                if self.proc:
                    _terminate(self.proc)
        if thread:
            thread.join(timeout=3)

    def _run(self, job, stamp, nodes):
        try:
            for key, node in nodes.items():
                item = job["items"][key]
                with self.lock:
                    if job["cancelled"]:
                        item.update(state="cancelled")
                        continue
                    item.update(state="checking")
                try:
                    result = self._execute(node, job, stamp, item)
                    with self.lock:
                        if result:
                            item.update(result, state="done", done=result["size"])
                        else:
                            item.update(state="cancelled")
                except Exception as exc:  # noqa: BLE001 - isolate failures at the per-node task boundary
                    # Never expose command lines, passwords or untrusted SSH output.
                    msg = str(exc) if isinstance(exc, ValueError) else "行情操作失败，请检查节点连接后重试"
                    with self.lock:
                        if job["cancelled"]:
                            item.update(state="cancelled")
                        else:
                            item.update(state="failed", error=msg[:300])
                finally:
                    with self.lock:
                        self.proc = None
        finally:
            with self.lock:
                job["running"] = False

    def _execute(self, node, job, stamp, item):
        current = devices.profile(node["id"])
        if current != node:
            raise ValueError("目标节点已变化，请刷新后再确认")
        cards = devices.probe(node)
        card = next((c for c in cards if c.get("usePackage") and c["available"] and c["uuid"]), None)
        if card is None:
            raise ValueError("该节点没有可用的自动准备显卡")
        request = {
            "package": {"node": devices.check_profile(node), "ordinal": card["index"], "uuid": card["uuid"]},
            "dataset": job["dataset"], "slot": market_sync.slot(node, job["dataset"]),
            "stamp": stamp, "action": job["action"],
        }
        with devices.ssh_options(node) as options:
            with self.lock:
                if job["cancelled"]:
                    return None
                proc = subprocess.Popen(
                    [sys.executable, "-m", "studio.market_worker"], cwd=market.ROOT,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    start_new_session=os.name == "posix", **options,
                )
                self.proc = proc
                item.update(state="running")
            with proc:
                proc.stdin.write(json.dumps(request).encode())
                proc.stdin.close()
                result = None
                for line in proc.stdout:
                    event = json.loads(line)
                    if "error" in event:
                        raise ValueError(event["error"])
                    if "result" in event:
                        result = event["result"]
                    else:
                        with self.lock:
                            item.update(done=event["done"], uploaded=event["uploaded"])
                if proc.wait() or not result:
                    raise ValueError("行情同步进程已中断，请重试")
                return result
