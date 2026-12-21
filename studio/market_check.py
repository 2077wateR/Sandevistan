"""Check local sync records and any project nodes needed for a job."""

import re
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import devices, market_sync, project_market


class MarketNotReady(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__("请检查节点连接和行情版本，同步行情后重试")


def _project(node, dataset):
    # Run the same reader from stdin on both old and new Studio installations.
    root = devices.check_profile(node)["root"]
    if not root or dataset not in ("daily", "demo"):
        raise ValueError("无效的项目行情")
    if root.startswith("/"):
        command = f"cd {root} && exec .venv/bin/python -B - {dataset}"
    else:
        command = rf'cd /d "{root}" && .venv\Scripts\python.exe -B - {dataset}'
    return command, Path(project_market.__file__).read_bytes()


# Match the native reader's private directory and file checks. Do not run its
# bootstrap here: even opening a missing snapshot would create directories.
_LINUX = r"""
set -eu
unset CDPATH
missing() { echo SDV-MISSING; exit 0; }
[ ! -L "$HOME" ] && cd "$HOME" || exit 1
for part in .cache sandevistan daily-v1-$1; do
    [ -d "$part" ] || missing
    [ ! -L "$part" ] && [ -O "$part" ] || exit 1
    cd "$part"
    mode=$(stat -c %a .)
    [ $((0$mode & 022)) = 0 ] || exit 1
done
[ $((0$mode & 077)) = 0 ] || exit 1
if command -v flock >/dev/null; then
    exec 9<.
    flock -sn 9
fi
count=0
while read -r key size; do
    [ -f "$key" ] || missing
    [ ! -L "$key" ] && [ -O "$key" ] || exit 1
    set -- $(stat -c '%a %h %s' "$key")
    [ $((0$1 & 077)) = 0 ] && [ "$2" = 1 ] || exit 1
    [ "$3" = "$size" ] || missing
    [ "$(sha256sum <"$key")" = "$key  -" ] || missing
    count=$((count + 1))
done
[ "$count" = "$expected" ]
echo SDV-READY
"""


def _replica(node, slot, record):
    blocks = {part["digest"]: part["size"] for parts in record["blocks"].values() for part in parts}
    if (not 0 < len(blocks) <= 4096 or not re.fullmatch("[0-9a-f]{32}", slot)
            or any(not re.fullmatch("[0-9a-f]{64}", key) or type(size) is not int or size < 1
                   for key, size in blocks.items())):
        raise ValueError("本机同步记录损坏，请重新同步")
    if devices.node_platform(node) == "windows":
        script = (
            "$ErrorActionPreference='Stop'; "
            "try { $dir=$env:LOCALAPPDATA; "
            f"foreach ($part in @('', 'Sandevistan', 'daily-v1-{slot}')) {{ "
            "if ($part) { $dir=Join-Path $dir $part }; "
            "if ((Get-Item -LiteralPath $dir).Attributes -band [IO.FileAttributes]::ReparsePoint) { exit 1 } }; "
            f"for ($i=0; $i -lt {len(blocks)}; $i++) {{ "
            "$key,$size=[Console]::ReadLine().Split(' '); if ($key -notmatch '^[0-9a-f]{64}$') { exit 1 }; "
            "$file=Get-Item -LiteralPath (Join-Path $dir $key); "
            "if ($file.Attributes -band [IO.FileAttributes]::ReparsePoint) { exit 1 }; "
            "if ($file.Length -ne [long]$size -or "
            "((Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName).Hash -ne $key)) { throw 'invalid' } "
            "}; Write-Output SDV-READY } catch { Write-Output SDV-MISSING }"
        )
        command = f'powershell.exe -NoLogo -NoProfile -NonInteractive -Command "{script}"'
    else:
        command = f"expected={len(blocks)} sh -c {shlex.quote(_LINUX)} sh {slot}"
    return command, "".join(f"{key} {size}\n" for key, size in blocks.items()).encode("ascii")


def _read(node, command, payload):
    with devices.ssh_options(node) as options:
        result = subprocess.run(
            devices.ssh_command(node, command), input=payload, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, timeout=45, check=True, **options,
        )
    return result.stdout.strip()


def _check(node, dataset, version, reference):
    try:
        if version is None:
            reply = _read(node, *_project(node, dataset))
            if reply == b"SDV-MISSING" or re.fullmatch(rb"SDV-MARKET [0-9a-f]{64}", reply):
                return None if reply == b"SDV-MARKET " + reference else "project"
            return "unavailable"
        slot = market_sync.slot(node, dataset)
        try:
            record = market_sync.confirmed(slot, dataset, version)
            request = _replica(node, slot, record)
        except (ValueError, OSError, KeyError, TypeError):
            return "sync"
        reply = _read(node, *request)
        if reply == b"SDV-MISSING":
            return "sync"
        return None if reply == b"SDV-READY" else "unavailable"
    except (OSError, subprocess.SubprocessError, ValueError):
        # Never forward SSH output, command lines or credentials to the browser.
        return "unavailable"


def require_ready(dataset, targets, *, research=False, use_presync=False):
    """Use local receipts for pre-synced backtests. Projects have no receipt."""
    if len(targets) < 2:
        return
    remote = {}
    issues = {}
    for node, request in targets:
        if not node:
            continue
        key = node["id"]
        package = request.get("package")
        version = None
        if package is not None:
            slot = market_sync.slot(node, dataset)
            if research:
                # Research authorizes a dataset, not a reusable worker session.
                try:
                    version = (market_sync.receipt(slot) or {}).get("version")
                except (ValueError, OSError):
                    issues[key] = "sync"
            else:
                version = package.get("marketVersion")
                if package.get("marketSlot") != slot:
                    issues[key] = "sync"
            if not version:
                issues[key] = "sync"
                continue
        if key in remote:
            if (remote[key][1] is None) != (version is None):
                raise ValueError("同一节点不能混用运行包和已有项目")
            if remote[key][1] != version:
                issues[key] = "sync"
        remote[key] = node, version
    if issues:
        raise MarketNotReady(issues)
    if not remote:
        return
    stamp = market_sync._stamp(dataset)
    reference = None
    if any(version is None for _, version in remote.values()):
        try:
            reference = project_market.identity(dataset).encode("ascii")
        except (OSError, TypeError, ValueError, EOFError, IndexError):
            raise ValueError("本机行情不可用，无法核对已有项目节点") from None
    # Sync verifies all blocks before publishing its receipt. Native workers
    # also verify each requested slice as they load it into GPU memory.
    probes = {key: (node, version) for key, (node, version) in remote.items()
              if version is None or research or not use_presync}
    if probes:
        with ThreadPoolExecutor(max_workers=min(8, len(probes))) as pool:
            pending = {
                key: pool.submit(_check, node, dataset, version, reference)
                for key, (node, version) in probes.items()
            }
            issues = {key: reason for key, task in pending.items() if (reason := task.result())}
    # Another tab can edit a profile or replace a dataset during a long check.
    for key, (node, version) in remote.items():
        try:
            if devices.check_profile(devices.profile(key, connected=True)) != devices.check_profile(node):
                issues[key] = "unavailable"
        except (ValueError, OSError):
            issues[key] = "unavailable"
        if version is not None:
            try:
                market_sync.confirmed(market_sync.slot(node, dataset), dataset, version)
            except (ValueError, OSError):
                issues[key] = "sync"
    if issues:
        raise MarketNotReady(issues)
    if market_sync._stamp(dataset) != stamp:
        raise ValueError("本机行情已变化，请刷新后再确认")
