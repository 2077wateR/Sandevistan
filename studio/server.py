"""Loopback-only API and bundled React client."""

import contextlib
import csv
import gzip
import io
import json
import logging
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from . import (
    ai_settings,
    assistant,
    devices,
    gpu_history,
    market,
    risk_free,
    stocks,
    stream_store,
    trades,
)
from .engine import strategy_config, validate
from .formula import FIELDS, FUNCTIONS, MAX_AXIS, MAX_GRID, STREAM_LIMIT
from .gpu_metrics import GpuMetrics
from .jobs import Scheduler, encode, history, remove_runs, run_path
from .market_check import MarketNotReady
from .market_tasks import MarketTasks
from .plugins.rdagent import research, runtime
from .plugins.rdagent import service as mining
from .precompile import Precompiler
from .records import file_lock
from .strategies import strategy_library
from .templates import EDITOR_TEMPLATES, default_config

WEB = Path(__file__).parent / "dist"
# The Windows registry can map .js to text/plain. Module scripts and
# stylesheets need consistent MIME types with nosniff enabled.
_WEB_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
}
GPU_METRICS = GpuMetrics()
SCHEDULER = Scheduler(GPU_METRICS.read_job)
MARKET_TASKS = MarketTasks()
logger = logging.getLogger(__name__)


def catalog():
    active = SCHEDULER.status()
    items = history()
    if active and active["state"] == "cancelled" and not active.get("resuming"):
        return [item for item in items if item["id"] != active["id"]]
    if active and active.get("stream") and active["state"] == "running":
        for item in items:
            if item["id"] == active["id"]:
                item["state"] = "running"
    return items


def job_status(identifier, *, wait=False):
    """A tab may keep polling while the controller restarts or evicts a finished job."""
    try:
        return SCHEDULER.status(identifier, wait=wait)
    except ValueError:
        path = run_path(identifier).with_suffix(".sqlite")
        if not path.is_file():
            raise
    with stream_store.reader(path) as db:
        checkpoint = stream_store.summary(db)
    return {
        "id": identifier, "name": checkpoint["config"]["name"], "stream": True,
        "state": checkpoint["state"], "done": checkpoint["done"], "total": checkpoint["total"],
        "counts": checkpoint["counts"],
        "message": "回测完成" if checkpoint["state"] == "done" else "回测已暂停，进度已保存",
    }


def bootstrap():
    all_datasets = market.datasets(include_drafts=True)
    datasets = [d for d in all_datasets if not d.get("draft")]
    source = datasets[0]
    defaults = default_config(source["id"])
    template = EDITOR_TEMPLATES[0]
    if defaults["start"] < source["start"] or defaults["end"] > source["end"]:
        defaults.update(start=source["start"], end=source["end"])
    if "volume" not in source["fields"]:
        template = EDITOR_TEMPLATES[5]
    defaults.update({k: template[k] for k in ("name", "code", "axes")})
    return {
        "datasets": datasets,
        "draftDatasets": [d for d in all_datasets if d.get("draft")],
        "riskFreeCurves": risk_free.catalog(),
        "templates": EDITOR_TEMPLATES,
        "worldAlpha": strategy_library(),
        "fields": FIELDS,
        "functions": FUNCTIONS,
        "limit": MAX_GRID,
        "streamLimit": STREAM_LIMIT,
        "axisLimit": MAX_AXIS,
        "defaults": defaults,
        "nodes": devices.profiles(),
        "ai": assistant.options(),
        "history": catalog(),
        "job": SCHEDULER.status(),
    }


@contextlib.contextmanager
def _lock_dataset(key, check):
    # Match deletion lock order and hold these only for the final publication.
    with SCHEDULER.lock, MARKET_TASKS.lock, file_lock:
        active = SCHEDULER.jobs.get(SCHEDULER.active)
        sync = MARKET_TASKS.job
        if (active and active.get("dataset") == key) or (sync and sync["running"] and sync["dataset"] == key):
            raise ValueError("任务正在使用这份行情，请在任务结束后修改")
        check()
        SCHEDULER._take_idle()
        yield


def post(path, obj, *, precompiler=None):
    if path == "/api/validate":
        f = validate(obj, stream=obj.get("stream") is True)
        effective = strategy_config(obj, f)
        check = {
            "count": len(f.combos), "warmup": f.warmup, "fields": f.fields,
            "strategy": {key: effective[key] for key in ("mode", "topK", "rebalance", "longPct", "shortPct")
                         if key in effective},
        }
        # Importing a strategy or targeting another node must not require local data.
        if obj.get("extraRanges"):
            try:
                check["rangeDays"] = market.calendar_days(obj, f)
            except ValueError as exc:
                check["rangeIssue"] = str(exc)
            except OSError:
                check["rangeIssue"] = "本机没有可用的行情日历，请重新选择数据集。"
        return check
    if path == "/api/devices":
        return devices.local_devices(refresh=True)
    if path == "/api/devices/metrics":
        return GPU_METRICS.read(obj)
    if path in ("/api/market-sync", "/api/nodes", "/api/nodes/remove"):
        SCHEDULER.invalidate_workers()
    if path == "/api/market-sync":
        return MARKET_TASKS.start(obj)
    if path == "/api/market-sync/cancel":
        return MARKET_TASKS.cancel(obj.get("id"))
    if path in ("/api/nodes", "/api/nodes/remove"):
        nodes = MARKET_TASKS.update_profile(obj, remove=path == "/api/nodes/remove")
        GPU_METRICS.forget(obj.get("id"))
        return nodes
    if path == "/api/nodes/probe":
        node = devices.profile(obj.get("id"))
        if obj.get("confirmHost") != node["host"] or obj.get("confirmPort") != node["port"]:
            raise ValueError("请确认要检测的远程节点")
        if devices.auto_prepare(node):
            devices.check_platform(node, obj)
        cards = GPU_METRICS.register(node, devices.probe(node))
        if precompiler is not None:
            precompiler.request(cards)
        return cards
    if path == "/api/jobs":
        with MARKET_TASKS.checking(obj):
            return SCHEDULER.submit(obj)
    if path == "/api/jobs/gpu-metrics":
        started_at = obj.get("startedAt")
        targets = SCHEDULER.monitor_targets(obj.get("id"), started_at)
        return GPU_METRICS.read_job(targets, started_at) if targets else {"cards": []}
    if path == "/api/jobs/pause":
        return SCHEDULER.pause(obj["id"])
    if path == "/api/jobs/cancel":
        return SCHEDULER.cancel(obj["id"])
    if path == "/api/mining/preview":
        return research.preview(obj)
    if path == "/api/mining/install":
        return runtime.start_install()
    if path == "/api/mining":
        with MARKET_TASKS.checking(obj, research=True):
            return mining.submit(SCHEDULER, obj)
    if path == "/api/mining/remove":
        return mining.remove(SCHEDULER, obj.get("id"))
    if path == "/api/runs/trades":
        return trades.page(SCHEDULER, obj)
    if path in ("/api/runs/page", "/api/runs/row", "/api/runs/selection"):
        with stream_store.reader(run_path(obj["id"]).with_suffix(".sqlite")) as db:
            if path == "/api/runs/row":
                return stream_store.detail(db, obj["window"], obj["index"])
            if path == "/api/runs/selection":
                return stream_store.selection(db, obj)
            return stream_store.page(db, obj)
    if path == "/api/runs/remove":
        if ("id" in obj) == ("ids" in obj):
            raise ValueError("请求格式无效")
        ids = [obj["id"]] if "id" in obj else obj["ids"]
        with SCHEDULER.lock:
            if (SCHEDULER.active and SCHEDULER.active in ids) or (SCHEDULER.replaying and SCHEDULER.replaying in ids):
                raise ValueError("任务进行中，请先暂停或取消")
            remove_runs(ids)
        return catalog()
    if path == "/api/assistant":
        return assistant.respond(obj)
    if path == "/api/assistant/settings":
        return assistant.options(ai_settings.save(obj))
    if path == "/api/assistant/settings/reset":
        return assistant.options(ai_settings.reset(obj))
    if path == "/api/assistant/test":
        return assistant.test_connection(obj)
    if path == "/api/assistant/models":
        return assistant.list_models(obj)
    if path == "/api/datasets/save":
        return stocks.save(obj, _lock_dataset)
    if path == "/api/stocks/detail":
        return stocks.detail(obj.get("source"), obj.get("code"))
    if path == "/api/stocks/remove":
        return stocks.remove(obj)
    if path == "/api/datasets/remove":
        with SCHEDULER.lock:
            active = SCHEDULER.jobs.get(SCHEDULER.active)
            if active and active.get("dataset") == obj["id"]:
                raise ValueError("任务正在使用这份行情，请在任务结束后删除")
            if "revision" in obj:
                stocks.check_revision(obj["id"], obj["revision"])
            SCHEDULER._take_idle()
            MARKET_TASKS.remove_dataset(obj["id"])
        return market.datasets(include_drafts=True)
    raise FileNotFoundError


class Handler(BaseHTTPRequestHandler):
    server_version = "Sandevistan"
    sys_version = ""

    def export(self, path):
        q = parse_qs(urlsplit(self.path).query)
        with stream_store.reader(path) as db:
            window = int(q.get("window", ["0"])[0])
            view = q.get("view", ["grid"])[0]
            if view == "trades":
                rows = trades.export_rows(db, window, int(q["index"][0]))
            else:
                rows = stream_store.export_rows(db, window, view, q.get("lang", ["zh-CN"])[0])
            output = io.StringIO()
            writer = csv.writer(output, quoting=csv.QUOTE_ALL)
            writer.writerow(next(rows))
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", "attachment")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(b"\xef\xbb\xbf")
                for row in rows:
                    writer.writerow(row)
                    if output.tell() >= 65536:
                        self.wfile.write(output.getvalue().encode())
                        output.seek(0)
                        output.truncate()
                self.wfile.write(output.getvalue().encode())

    def respond(self, data, mime="application/json; charset=utf-8", status=200, compressed=False):
        if not isinstance(data, bytes):
            data = encode(data)
        accepts_gzip = "gzip" in self.headers.get("Accept-Encoding", "")
        if compressed and not accepts_gzip:
            data = gzip.decompress(data)
            compressed = False
        if not compressed and accepts_gzip and len(data) > 2048 and "font" not in mime:
            data = gzip.compress(data, compresslevel=3)
            compressed = True
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.send_header(
            "Cache-Control",
            "no-store" if "/assets/" not in self.path else "public, max-age=31536000, immutable",
        )
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(data)

    def handle_request(self, method):
        port = self.server.server_port
        host = self.headers.get("Host", "")
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origins = {f"http://{h}" for h in allowed}
        if getattr(self.server, "dev", False):
            origins |= {"http://127.0.0.1:5186", "http://localhost:5186"}
        path = urlsplit(self.path).path
        if (
            host not in allowed
            or self.headers.get("Origin", f"http://{host}") not in origins
            or self.headers.get("Sec-Fetch-Site") == "cross-site"
            or (method == "POST" and self.headers.get("X-Studio") != "1")
        ):
            return self.respond({"error": "要求本机同源访问"}, status=403)
        try:
            if method == "POST":
                upload = path == "/api/datasets"
                size = int(self.headers.get("Content-Length", "0"))
                limit = 16 * 1024**2 if upload else 65536
                if path == "/api/risk-free-curves":
                    limit = risk_free.MAX_UPLOAD
                if path in ("/api/jobs", "/api/validate"):
                    limit = 256 * 1024
                if path in ("/api/runs/remove", "/api/datasets/save", "/api/stocks/remove"):
                    limit = 1024**2  # One selection can contain thousands of 32-character IDs.
                if not 0 < size <= limit:
                    raise ValueError("请求为空或超过大小限制")
                content = self.rfile.read(size)
                if path == "/api/risk-free-curves":
                    return self.respond(risk_free.import_curve(content, unquote(self.headers.get("X-Filename", ""))))
                if upload:
                    name = unquote(self.headers.get("X-Filename", ""))
                    kind = self.headers.get("X-Format", "csv").lower()
                    if kind not in ("csv", "parquet"):
                        raise ValueError("请选择 CSV 或 Parquet 文件")
                    load = market.import_parquet if kind == "parquet" else market.import_csv
                    return self.respond(load(content, name, group=self.headers.get("X-Market", "auto")))
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("请提交 JSON")
                obj = json.loads(content)
                if not isinstance(obj, dict):
                    raise ValueError("请求格式无效")
                return self.respond(post(path, obj, precompiler=getattr(self.server, "precompiler", None)))
            if path == "/api/bootstrap":
                return self.respond(bootstrap())
            if path == "/api/stocks":
                return self.respond(stocks.catalog())
            if path in ("/api/datasets/example.csv", "/api/datasets/example.parquet"):
                return self.respond(*market.example(path.endswith(".parquet")))
            if path.startswith("/api/datasets/") and path.endswith(".json"):
                key = path.removeprefix("/api/datasets/").removesuffix(".json")
                return self.respond(market.csv_bars(key), compressed=True)
            if path == "/api/assistant/settings":
                return self.respond(assistant.options())
            if path == "/api/devices":
                return self.respond(devices.local_devices())
            if path == "/api/market-sync":
                keys = parse_qs(urlsplit(self.path).query, keep_blank_values=True).get("dataset", ["daily"])
                if len(keys) != 1:
                    raise ValueError("数据集编号无效")
                return self.respond(MARKET_TASKS.status(keys[0]))
            if path == "/api/runs":
                return self.respond(catalog())
            if path == "/api/mining/runtime":
                return self.respond(runtime.status())
            if path == "/api/mining":
                return self.respond(mining.index(SCHEDULER))
            if path.startswith("/api/mining/"):
                return self.respond(mining.detail(SCHEDULER, path.removeprefix("/api/mining/")))
            if path.startswith("/api/runs/"):
                key = path.removeprefix("/api/runs/")
                if key.endswith("/gpu-history"):
                    return self.respond(gpu_history.report(run_path(key.removesuffix("/gpu-history"))))
                if key.endswith("/export"):
                    return self.export(run_path(key.removesuffix("/export")).with_suffix(".sqlite"))
                file = run_path(key)
                if file.with_suffix(".sqlite").is_file():
                    with stream_store.reader(file.with_suffix(".sqlite")) as db:
                        report = stream_store.report(db, compact=self.headers.get("X-Studio-View") == "summary")
                    active = SCHEDULER.status()
                    if active and active["id"] == key and active["state"] == "running" and report["state"] != "done":
                        report["state"] = "running"
                    return self.respond(report)
                with file_lock:
                    content = file.with_suffix(".gz").read_bytes()
                return self.respond(content, compressed=True)
            if path.startswith("/api/jobs/"):
                wait = self.headers.get("X-Studio-Wait") == "1"
                return self.respond(job_status(path.removeprefix("/api/jobs/"), wait=wait))
            if "\\" in path or ":" in path:
                raise FileNotFoundError
            file = (WEB / (path.lstrip("/") or "index.html")).resolve()
            if (
                WEB.resolve() not in file.parents
                or file.name.casefold() == "assistant-api.json"
                or file.name.casefold().startswith(".assistant-api.")
                or file.suffix.casefold() == ".dpapi"
                or not file.is_file()
            ):
                raise FileNotFoundError
            mime = _WEB_TYPES.get(file.suffix.lower()) or mimetypes.guess_type(file.name)[0]
            return self.respond(file.read_bytes(), mime or "application/octet-stream")
        except FileNotFoundError:
            error = "未找到所请求的资源或数据集"
            if method == "POST" and path in ("/api/runs/remove", "/api/datasets/remove"):
                error = "所选数据已不存在或文件不完整，请刷新后重新选择。"
            self.respond({"error": error}, status=404)
        except MarketNotReady as exc:
            self.respond({"error": str(exc), "marketIssues": exc.issues}, status=409)
        except (KeyError, TypeError, ValueError, csv.Error, RecursionError, OverflowError) as exc:
            self.respond({"error": str(exc)[:600]}, status=400)
        except Exception:
            logger.exception("Studio request failed")
            self.respond({"error": "服务处理失败，请查看本机服务日志"}, status=500)

    def do_GET(self):
        self.handle_request("GET")

    def do_POST(self):
        self.handle_request("POST")

    def log_message(self, fmt, *args):
        if args and len(args) > 1 and str(args[1]) not in ("200", "304"):
            super().log_message(fmt, *args)


class StudioServer(ThreadingHTTPServer):
    def __init__(self, *args, **kwargs):
        self.precompiler = Precompiler()
        super().__init__(*args, **kwargs)

    def server_close(self):
        super().server_close()
        self.precompiler.close()

    def service_actions(self):
        # Called on every serve_forever tick, including when all tabs close.
        GPU_METRICS.reap()


def serve(port, dev=False):
    with StudioServer(("127.0.0.1", port), Handler) as server:
        server.dev = dev
        print(f"Sandevistan Studio   http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            SCHEDULER.close()
            GPU_METRICS.reap(close=True)
            MARKET_TASKS.close()
