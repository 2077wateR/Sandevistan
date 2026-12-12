"""Single-user model endpoint settings. Secrets stay outside the browser and the web root."""

import base64
import json
import os
import re
import secrets
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from . import market

_LOCK = Lock()
_ENV_VERSION = secrets.token_hex(16)


def _windows_key(data, *, decrypt=False):
    """Use Windows DPAPI in current-user scope, without interactive prompts."""
    if os.name != "nt":
        raise ValueError("Windows credentials require the original Windows user")
    import ctypes as ct
    from ctypes import wintypes

    class Blob(ct.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ct.c_void_p)]

    buffer = ct.create_string_buffer(data)
    source = Blob(len(data), ct.addressof(buffer))
    result = Blob()
    api = ct.WinDLL("crypt32", use_last_error=True)
    transform = api.CryptUnprotectData if decrypt else api.CryptProtectData
    # CRYPTPROTECT_UI_FORBIDDEN = 1. No machine-wide key and no UI.
    if not transform(ct.byref(source), None, None, None, None, 1, ct.byref(result)):
        raise ct.WinError(ct.get_last_error())
    try:
        return ct.string_at(result.data, result.size)
    finally:
        ct.windll.kernel32.LocalFree(ct.c_void_p(result.data))


def _path():
    return market.STATE / "assistant-api.json"


def base_url(value):
    if not isinstance(value, str) or not (value := value.strip()):
        raise ValueError("请填写 API 服务地址")
    if len(value) > 2048 or re.search(r"[\s\\?#\x00-\x1f\x7f]", value) or not value.isascii():
        raise ValueError("服务地址不能包含空格、查询参数或片段，请将密钥填在单独的输入框")
    try:
        parts = urlsplit(value)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise ValueError("请检查 API 服务地址和端口") from None
    if not host or parts.username is not None or port == 0 or parts.netloc.endswith(":"):
        raise ValueError("请填写有效的服务地址，不要在地址中加入账号或密钥")
    if "[" in parts.netloc and parts.netloc.split("]", 1)[-1] not in ("", f":{port}"):
        raise ValueError("请检查 IPv6 地址和端口")
    if parts.scheme != "https" and not (parts.scheme == "http" and host in {"127.0.0.1", "localhost", "::1"}):
        raise ValueError("模型地址应使用 HTTPS 或本机回环地址")
    if not re.fullmatch(r"[a-z0-9.:-]+", host) or ".." in host:
        raise ValueError("请检查 API 服务的主机名")
    path = parts.path.rstrip("/").removesuffix("/chat/completions").rstrip("/")
    return f"{parts.scheme}://{parts.netloc.lower()}{path}"


def model_id(value):
    if (
        not isinstance(value, str)
        or not (value := value.strip())
        or not value.isprintable()
        or len(value) > 256
    ):
        raise ValueError("请填写有效的模型 ID，最多 256 个字符")
    return value


def _key(value):
    if not isinstance(value, str) or not re.fullmatch(r"[!-~]{0,4096}", value.strip()):
        raise ValueError("请直接填写 API 密钥，不要包含空格、换行或 Bearer 前缀")
    return value.strip()


@dataclass(frozen=True)
class Profile:
    base: str = ""
    model: str = ""
    key: str = field(default="", repr=False)
    env_key: bool = False
    source: str = "none"
    version: str = _ENV_VERSION
    error: str = ""

    def public(self):
        return {
            "baseUrl": self.base,
            "model": self.model,
            "hasKey": bool(self.key),
            "source": self.source,
            "version": self.version,
            "error": self.error,
            "hasEnv": bool(os.environ.get("SDV_AI_BASE_URL")),
        }


def _environment():
    address = os.environ.get("SDV_AI_BASE_URL")
    if not address:
        return Profile()
    try:
        base = base_url(address)
        model = os.environ.get("SDV_AI_MODEL", "").strip()
        key = _key(os.environ.get("SDV_AI_KEY", ""))
        return Profile(base, model_id(model) if model else "", key, bool(key), "env")
    except ValueError as exc:
        return Profile(source="env", error=str(exc))


def current():
    try:
        raw = json.loads(_path().read_bytes())
        version = raw["version"]
        if not isinstance(version, str) or not re.fullmatch("[0-9a-f]{32}", version):
            raise ValueError
        base = base_url(raw["baseUrl"])
        model = model_id(raw["model"])
        if raw.get("envKey"):
            env = _environment()
            if base != env.base or not env.key:
                return Profile(base=base, source="saved", error="环境密钥已不可用，请重新填写或移除本机配置")
            key = env.key
        elif "windowsKey" in raw:
            data = base64.b64decode(raw["windowsKey"], validate=True)
            key = _key(_windows_key(data, decrypt=True).decode("utf-8"))
        else:
            key = _key(raw["key"])
        return Profile(base, model, key, bool(raw.get("envKey")), "saved", version)
    except FileNotFoundError:
        return _environment()
    except (OSError, KeyError, ValueError, TypeError, AttributeError, RecursionError):
        # A damaged settings file must not prevent local GPU use or expose its contents.
        return Profile(source="saved", error="无法读取本机 API 配置，请重新保存或移除配置")


def _check_version(body, profile):
    if body.get("version") != profile.version:
        raise ValueError("API 设置已更改，请重新打开设置并确认服务地址")


def active(body):
    profile = current()
    if profile.error:
        raise ValueError(profile.error)
    if not profile.model:
        raise ValueError("请先在 API 设置中配置模型服务")
    # Keep compatibility with the original, environment-only endpoint.
    if profile.source == "saved" or "version" in body:
        _check_version(body, profile)
    return profile


def draft(body, *, require_model=True):
    previous = current()
    _check_version(body, previous)
    base = base_url(body.get("baseUrl"))
    model = model_id(body.get("model")) if require_model else ""
    if "key" in body:
        key, env_key = _key(body["key"]), False
    else:
        if previous.key and base != previous.base:
            raise ValueError("服务地址已更改，不能沿用原密钥。请填写新密钥或选择无密钥")
        key, env_key = previous.key, previous.env_key
    return Profile(base, model, key, env_key, "saved", secrets.token_hex(16))


def save(body):
    with _LOCK:
        profile = draft(body)
        payload = {
            "baseUrl": profile.base,
            "model": profile.model,
            "version": profile.version,
            # Refer to an existing environment key without copying it to disk.
            "envKey": profile.env_key,
            "key": "" if profile.env_key else profile.key,
        }
        path = _path()
        temp_path = None
        try:
            if os.name == "nt" and payload["key"]:
                data = _windows_key(payload.pop("key").encode("utf-8"))
                payload["windowsKey"] = base64.b64encode(data).decode("ascii")
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            # NamedTemporaryFile creates mode 0600 on POSIX.
            with tempfile.NamedTemporaryFile(
                dir=path.parent, prefix=".assistant-api.", mode="w", encoding="utf-8", delete=False
            ) as tmp:
                temp_path = Path(tmp.name)
                json.dump(payload, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(temp_path, path)
        except OSError:
            raise ValueError("保存失败，请检查本机用户凭据和工作台目录的写入权限") from None
        finally:
            if temp_path:
                temp_path.unlink(missing_ok=True)
        return profile


def reset(body):
    with _LOCK:
        _check_version(body, current())
        try:
            _path().unlink(missing_ok=True)
        except OSError:
            raise ValueError("移除配置失败，请检查本机工作台目录的写入权限") from None
        return _environment()
