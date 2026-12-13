"""Local discovery and explicitly requested SSH connections."""

import csv
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import uuid
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from threading import Lock

from . import ssh_credentials
from .market import ROOT, STATE
from .ssh_askpass import askpass, password_bytes

SMI = [
    "nvidia-smi",
    (
        "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu,"
        "temperature.gpu,driver_version,compute_cap"
    ),
    "--format=csv,noheader,nounits",
]
PROFILE_LOCK = Lock()
_CUDA_LOCK = Lock()
# A process-local credential is valid only for this node, account, host and port.
# Never merge it into a profile, API response, or worker request.
_PASSWORDS: dict[str, tuple[str, int, bytes]] = {}
MISSING_PASSWORD = "请在计算资源中编辑节点，重新填写 SSH 密码并保存。"


def _integer(raw):
    return int(raw) if raw.isdigit() else None


def parse_smi(output):
    cards = []
    for fields in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(fields) != 9 or not fields[0].isdigit():
            continue
        index, identity, name, total, used, busy, temp, driver, sm = fields
        cards.append(
            {
                "index": int(index),
                "uuid": identity.removeprefix("GPU-"),
                "name": name,
                "total": _integer(total),
                "used": _integer(used),
                "utilization": _integer(busy),
                "temperature": _integer(temp),
                "driver": driver,
                "capability": sm,
            }
        )
    return cards


def supports_cuda(capability, *, windows=None):
    # SM 7.5 is a preview path for the pinned Windows build. Keep Linux's
    # existing minimum and check the target OS when probing a remote worker.
    if windows is None:
        windows = sys.platform == "win32"
    return capability >= (8, 0) or (windows and capability == (7, 5))


def _read_cuda():
    try:
        import torch

        cards = []
        for ordinal in range(torch.cuda.device_count()):
            card = torch.cuda.get_device_properties(ordinal)
            cards.append(
                {
                    "index": ordinal,
                    "uuid": str(getattr(card, "uuid", "")),
                    "name": card.name,
                    "capability": f"{card.major}.{card.minor}",
                    "available": supports_cuda((card.major, card.minor)),
                    "total": card.total_memory // 2**20,
                }
            )
        return cards, torch.version.cuda
    except (ImportError, RuntimeError, AssertionError, OSError):
        return [], None


@lru_cache(maxsize=1)
def cuda_runtime():
    if sys.platform != "win32":
        return _read_cuda()
    # A Windows CUDA build can keep several GB of DLLs and runtime state in
    # the HTTP server. Release the probe before starting a backtest process.
    try:
        result = subprocess.run(
            [sys.executable, "-m", "studio.devices"], cwd=ROOT, stdin=subprocess.DEVNULL,
            capture_output=True, check=True, timeout=60,
        )
        cards, version = json.loads(result.stdout)
        return cards, version
    except (OSError, subprocess.SubprocessError, ValueError, TypeError):
        return [], None


def local_devices(refresh=False):
    # Several tabs can request the initial list concurrently.
    with _CUDA_LOCK:
        if refresh:
            cuda_runtime.cache_clear()
        visible, version = cuda_runtime()
    try:
        result = subprocess.run(SMI, capture_output=True, encoding="utf-8", errors="replace", timeout=4, check=True)
        detected = parse_smi(result.stdout)
    except (OSError, subprocess.SubprocessError):
        detected = []
    by_uuid = {row["uuid"]: row for row in detected}
    cards = []
    for entry in visible:
        physical = by_uuid.pop(entry["uuid"], {})
        card = {**entry, **physical, "index": entry["index"], "available": entry["available"]}
        cards.append(card)
    if not visible:
        cards.extend({**card, "available": False} for card in detected)
    return {
        "cards": cards,
        "cuda": version,
        "error": None
        if any(c["available"] for c in cards)
        else "未检测到可用的 CUDA 显卡，请检查驱动、PyTorch 和设备可见性。"
        + ("支持计算能力 8.0 及以上，7.5 为实验支持。" if sys.platform == "win32" else "要求计算能力 8.0 及以上。"),
    }


def auto_prepare(node):
    # Legacy nodes used the example path even on machines with no installation.
    return node.get("autoPrepare", node.get("root", "") in ("", "/opt/Sandevistan"))


def check_profile(obj):
    if not isinstance(obj, dict):
        raise TypeError("节点配置不完整")
    name, host, port = (obj.get(k) for k in ("name", "host", "port"))
    root = obj.get("root", "")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40:
        raise ValueError("节点名称应为 1 到 40 个字符")
    if (
        not isinstance(host, str)
        or len(host) > 253
        or not re.fullmatch(r"(?:[a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9_][a-zA-Z0-9_.-]*", host)
    ):
        raise ValueError("请填写 SSH 别名或 user@host，密码请在单独的输入框填写")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("SSH 端口应为 1 至 65535 的整数")
    auth = obj.get("auth", "key")
    if auth not in ("key", "password"):
        raise ValueError("请选择 SSH 密钥或密码认证")
    auto = auto_prepare(obj)
    if type(auto) is not bool:
        raise ValueError("请选择自动准备或已有项目")
    if not isinstance(root, str) or len(root) > 256 or (not root and not auto):
        raise ValueError("请填写远端项目绝对路径，最多 256 个字符")
    if re.match(r"[A-Za-z]:[\\/]", root):
        if auto:
            raise ValueError("Windows 节点请选择已有项目")
        root = root.replace("/", "\\")
        # cmd.exe expands %variables% even inside quotes. Allow only literal
        # directory names, without ambiguous trailing dots/spaces or devices.
        for part in root[3:].split("\\"):
            if (
                not re.fullmatch(r"[\w.-][\w. -]*", part)
                or part.endswith((".", " "))
                or re.match(r"^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)", part, re.IGNORECASE)
            ):
                raise ValueError(r"请填写 Windows 项目绝对路径，例如 D:\Quant Research\Sandevistan")
    elif root and (
        not re.fullmatch(r"/(?:[\w.-]+/)*[\w.-]+", root, re.ASCII) or {"..", "."}.intersection(root.split("/"))
    ):
        raise ValueError(r"请填写远端项目绝对路径，例如 /opt/Sandevistan 或 D:\Sandevistan")
    result = {"name": name.strip(), "host": host, "port": port, "root": root, "auth": auth}
    if "autoPrepare" in obj:
        result["autoPrepare"] = auto
    if auth == "password" and "rememberPassword" in obj:
        if type(obj["rememberPassword"]) is not bool:
            raise ValueError("请选择是否在本机记住密码")
        result["rememberPassword"] = obj["rememberPassword"]
    return result


def _read_profiles():
    path = STATE / "nodes.json"
    rows = json.loads(path.read_bytes()) if path.is_file() else []
    return [dict(check_profile(row), id=row["id"]) for row in rows]


def _write_profiles(rows):
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=STATE, prefix=".nodes.", mode="w", encoding="utf-8", delete=False
        ) as file:
            tmp = Path(file.name)
            json.dump(rows, file, ensure_ascii=False)
        tmp.replace(STATE / "nodes.json")
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def _password(node):
    if node["auth"] != "password":
        return None
    if node.get("rememberPassword"):
        try:
            return ssh_credentials.read(STATE, node)
        except ValueError:
            # A locked or missing vault must not prevent opening Studio.
            return None
    saved = _PASSWORDS.get(node.get("id"))
    if saved and saved[:2] == (node["host"], node["port"]):
        return saved[2]
    return None


def _public(rows):
    return [dict(row, hasPassword=bool(_password(row))) for row in rows]


def profiles():
    with PROFILE_LOCK:
        return _public(_read_profiles())


def profile(identifier):
    for row in profiles():
        if row["id"] == identifier:
            return row
    raise ValueError("未找到该远程节点")


def update_profile(obj, remove=False):
    with PROFILE_LOCK:
        rows = _read_profiles()
        original = rows.copy()
        identifier = obj.get("id")
        position = next((i for i, row in enumerate(rows) if row["id"] == identifier), len(rows))
        previous = rows.pop(position) if position < len(rows) else None
        if previous is None and (remove or identifier is not None):
            raise ValueError("未找到该远程节点")
        identifier = identifier or uuid.uuid4().hex
        credential = None
        remembered = previous and previous.get("rememberPassword")
        keep_old = False
        store_new = False
        if not remove:
            # An older client editing the name or path must not clear a password.
            if previous and "auth" not in obj:
                obj = dict(obj, auth=previous["auth"])
            if previous and "autoPrepare" in previous and "autoPrepare" not in obj:
                obj = dict(obj, autoPrepare=previous["autoPrepare"])
            if previous and "rememberPassword" in previous and "rememberPassword" not in obj:
                obj = dict(obj, rememberPassword=previous["rememberPassword"])
            data = dict(check_profile(obj), id=identifier)
            if any((r["host"], r["port"]) == (data["host"], data["port"]) for r in rows):
                raise ValueError("该主机和端口已保存，请编辑已有节点")
            raw = obj.get("password", "")
            if data["auth"] == "password":
                same = previous and (previous["host"], previous["port"]) == (data["host"], data["port"])
                password = password_bytes(raw) if raw != "" else _password(previous) if same else None
                if not password:
                    raise ValueError("请填写此主机和账号的 SSH 密码")
                if data.get("rememberPassword"):
                    keep_old = same and remembered
                    store_new = not keep_old or raw != ""
                else:
                    credential = (data["host"], data["port"], password)
            elif raw != "":
                raise ValueError("使用 SSH 密钥时请勿提交密码")
            rows.insert(position, data)
        _write_profiles(rows)
        try:
            if store_new:
                ssh_credentials.store(STATE, data, password)
            if remembered and not keep_old:
                ssh_credentials.clear(STATE, previous)
        except ValueError:
            # Still holding PROFILE_LOCK. Do not report a saved or forgotten
            # password unless the corresponding vault operation succeeded.
            _write_profiles(original)
            if store_new and not keep_old:
                ssh_credentials.clear(STATE, data)
            raise
        if credential:
            _PASSWORDS[identifier] = credential
        else:
            _PASSWORDS.pop(identifier, None)
        return _public(rows)


def ssh_options(node):
    if not node or node.get("auth", "key") == "key":
        return nullcontext({})
    with PROFILE_LOCK:
        password = _password(node)
    if not password:
        raise ValueError(MISSING_PASSWORD)
    return askpass(password)


def ssh_command(node, command):
    node = check_profile(node)
    auth = ["-oBatchMode=yes"]
    if node["auth"] == "password":
        # Only the target's password prompt may consume askpass. Do not
        # authenticate a jump host or reuse a multiplexed key connection.
        auth = [
            "-oBatchMode=no",
            "-oPreferredAuthentications=password",
            "-oPasswordAuthentication=yes",
            "-oNumberOfPasswordPrompts=1",
            "-oControlPath=none",
            "-oProxyCommand=none",
            "-oUpdateHostKeys=no",
        ]
    return [
        "ssh",
        "-T",
        *auth,
        "-oStrictHostKeyChecking=yes",
        "-oConnectTimeout=8",
        "-oClearAllForwardings=yes",
        "-oForwardAgent=no",
        "-oForwardX11=no",
        "-oPermitLocalCommand=no",
        "-p",
        str(node["port"]),
        "--",
        node["host"],
        command,
    ]


def worker_command(node):
    if node is None:
        return [sys.executable, "-m", "studio.worker"]
    # No data paths, user code, or other request text become shell syntax.
    root = check_profile(node)["root"]
    if not root:
        raise ValueError("请重新检测显卡并确认使用远端运行包")
    if not root.startswith("/"):
        return ssh_command(node, rf'cd /d "{root}" && .venv\Scripts\python.exe -m studio.worker')
    return ssh_command(node, f"cd {root} && exec .venv/bin/python -m studio.worker")


def _probe_request(node):
    """Check the worker and query the GPU in one authenticated session."""
    root = check_profile(node)["root"]
    query = " ".join(SMI)
    if root and not root.startswith("/"):
        return ssh_command(node, query), {"stdin": subprocess.DEVNULL}

    # Pass the validated path as a single positional argument, never as shell code.
    # The probe does not import or execute any code from the configured project.
    script = f"""if [ -z "$1" ] || [ ! -d "$1" ]; then echo SDV_MISSING_ROOT
elif [ ! -f "$1/studio/worker.py" ]; then echo SDV_MISSING_WORKER
elif [ ! -x "$1/.venv/bin/python" ]; then echo SDV_MISSING_PYTHON
fi
if [ "$(uname -sm)" != "Linux x86_64" ]; then echo SDV_OTHER_PLATFORM; fi
for tool in sha256sum mktemp head mv; do
    command -v "$tool" >/dev/null || {{ echo SDV_NO_TOOLS; break; }}
done
{query} </dev/null && exit 0
echo
echo SDV_CUDA_FALLBACK
export CUDA_CACHE_DISABLE=1
exec python3 -I -B -S -
"""
    command = shlex.join(["sh", "-c", script, "studio-probe", root])
    source = Path(__file__).with_name("cuda_probe.py").read_text(encoding="utf-8")
    return ssh_command(node, command), {"input": source}


def _gpu_error(output, stderr):
    if "driver/library version mismatch" in (output + (stderr or "")).lower():
        return "远端 NVIDIA 驱动与 NVML 库版本不匹配"
    return "远端 nvidia-smi 不可用"


def probe(node):
    try:
        command, stream = _probe_request(node)
        with ssh_options(node) as options:
            result = subprocess.run(
                command, timeout=15, capture_output=True, start_new_session=os.name == "posix",
                encoding="utf-8", errors="replace", check=True, **stream, **options,
            )
    except subprocess.TimeoutExpired:
        raise ValueError("检测超时，请检查网络和 SSH 端口") from None
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 255:
            problem = _gpu_error(exc.stdout or "", exc.stderr)
            if "SDV_CUDA_FALLBACK" in (exc.stdout or ""):
                raise ValueError(f"SSH 已连接，{problem}，CUDA 查询也失败了。请检查 Python 3 和显卡驱动。") from None
            raise ValueError(f"SSH 已连接，{problem}。请检查远端 NVIDIA 驱动。") from None
        if "Host key verification failed" in (exc.stderr or ""):
            raise ValueError("主机指纹验证失败，请先在本机核对 SSH 主机指纹") from None
        if "Permission denied" in (exc.stderr or ""):
            if node.get("auth") == "password":
                raise ValueError("SSH 认证失败，请检查账号、密码及远端是否允许密码登录") from None
            raise ValueError("SSH 密钥认证失败，请检查密钥或编辑节点改用密码登录") from None
        raise ValueError("SSH 连接失败，请检查主机、端口和网络") from None
    except OSError:
        raise ValueError("无法启动 SSH，请检查本机 OpenSSH 和临时目录权限") from None
    output = result.stdout
    lines = output.splitlines()
    fallback = "SDV_CUDA_FALLBACK" in lines
    cards = parse_smi(output.rpartition("SDV_CUDA_FALLBACK")[2] if fallback else output)
    if not cards:
        raise ValueError("SSH 已连接，但未检测到可见的 NVIDIA 显卡")
    issue = None
    if "SDV_MISSING_ROOT" in lines:
        issue = f"找不到远端目录 {node['root']}，请编辑节点并填写实际项目路径。"
    elif "SDV_MISSING_WORKER" in lines:
        issue = "远端目录缺少 studio/worker.py，请选择包含同版 Studio 的项目目录。"
    elif "SDV_MISSING_PYTHON" in lines:
        issue = "远端项目的 .venv/bin/python 不可用，请检查虚拟环境。"
    package = auto_prepare(node) and (bool(issue) or not node["root"])
    if package:
        issue = None
        if "SDV_OTHER_PLATFORM" in lines:
            issue = "自动准备需要 Linux x86_64 节点，请改用已有项目。"
        elif "SDV_NO_TOOLS" in lines:
            issue = "自动准备需要远端提供 sha256sum、mktemp、head 和 mv。"
    for card in cards:
        if fallback:
            card["probeWarning"] = _gpu_error(output, result.stderr) + "。已通过 CUDA 识别显卡，实时监控数据暂不可用。"
        if issue:
            card["projectIssue"] = issue
        elif package:
            card["usePackage"] = True
        major, _, minor = card["capability"].partition(".")
        capability = (_integer(major) or 0, _integer(minor) or 0)
        windows = bool(node["root"]) and not node["root"].startswith("/")
        # The native worker uses controller-compiled kernels. An installed
        # project must still satisfy its local PyTorch and Triton requirements.
        supported = capability >= (7, 5) if package else supports_cuda(capability, windows=windows)
        card["available"] = not issue and supported
    return cards


if __name__ == "__main__":
    print(json.dumps(_read_cuda()))
