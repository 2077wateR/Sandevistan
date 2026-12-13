"""Loopback-only API and bundled React client."""

import contextlib
import csv
import gzip
import json
import logging
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import ai_settings, assistant, devices, market
from .engine import validate
from .formula import FIELDS, FUNCTIONS, MAX_GRID
from .jobs import Scheduler, encode, history, remove_run, run_path
from .templates import TEMPLATES, default_config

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
SCHEDULER = Scheduler()
logger = logging.getLogger(__name__)


def bootstrap():
    datasets = market.datasets()
    source = datasets[0]
    defaults = default_config(source["id"])
    if defaults["start"] < source["start"] or defaults["end"] > source["end"]:
        defaults.update(start=source["start"], end=source["end"])
    if "volume" not in source["fields"]:
        defaults.update({k: TEMPLATES[5][k] for k in ("name", "code", "axes")})
    return {
        "datasets": datasets,
        "templates": TEMPLATES,
        "fields": FIELDS,
        "functions": FUNCTIONS,
        "limit": MAX_GRID,
        "defaults": defaults,
        "nodes": devices.profiles(),
        "ai": assistant.options(),
        "history": history(),
        "job": SCHEDULER.status(),
    }


def post(path, obj):
    if path == "/api/validate":
        f = validate(obj)
        check = {"count": len(f.combos), "warmup": f.warmup, "fields": f.fields}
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
    if path == "/api/nodes":
        return devices.update_profile(obj)
    if path == "/api/nodes/remove":
        return devices.update_profile(obj, remove=True)
    if path == "/api/nodes/probe":
        node = devices.profile(obj.get("id"))
        if obj.get("confirmHost") != node["host"] or obj.get("confirmPort") != node["port"]:
            raise ValueError("请确认要检测的远程节点")
        if devices.auto_prepare(node):
            devices.check_platform(node, obj)
        return devices.probe(node)
    if path == "/api/jobs":
        return SCHEDULER.submit(obj)
    if path == "/api/jobs/cancel":
        return SCHEDULER.cancel(obj["id"])
    if path == "/api/runs/remove":
        remove_run(obj["id"])
        return history()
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
    if path == "/api/datasets/remove":
        base = market.csv_path(obj["id"])
        base.with_suffix(".json").unlink()
        base.with_suffix(".npz").unlink(missing_ok=True)
        base.with_suffix(".bars").unlink(missing_ok=True)
        return market.datasets()
    raise FileNotFoundError


class Handler(BaseHTTPRequestHandler):
    server_version = "Sandevistan"
    sys_version = ""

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
                csv_upload = path == "/api/datasets"
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= (16 * 1024**2 if csv_upload else 65536):
                    raise ValueError("请求为空或超过大小限制")
                content = self.rfile.read(size)
                if csv_upload:
                    obj = market.import_csv(content, unquote(self.headers.get("X-Filename", "")))
                    return self.respond(obj)
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("请提交 JSON")
                obj = json.loads(content)
                if not isinstance(obj, dict):
                    raise ValueError("请求格式无效")
                return self.respond(post(path, obj))
            if path == "/api/bootstrap":
                return self.respond(bootstrap())
            if path.startswith("/api/datasets/") and path.endswith(".json"):
                key = path.removeprefix("/api/datasets/").removesuffix(".json")
                return self.respond(market.csv_bars(key), compressed=True)
            if path == "/api/assistant/settings":
                return self.respond(assistant.options())
            if path == "/api/devices":
                return self.respond(devices.local_devices())
            if path == "/api/runs":
                return self.respond(history())
            if path.startswith("/api/runs/"):
                file = run_path(path.removeprefix("/api/runs/")).with_suffix(".gz")
                return self.respond(file.read_bytes(), compressed=True)
            if path.startswith("/api/jobs/"):
                return self.respond(SCHEDULER.status(path.removeprefix("/api/jobs/")))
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
            self.respond({"error": "未找到所请求的资源或数据集"}, status=404)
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


def serve(port, dev=False):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.dev = dev
        print(f"Sandevistan Studio   http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if SCHEDULER.active:
                with contextlib.suppress(ValueError):
                    SCHEDULER.cancel(SCHEDULER.active)
