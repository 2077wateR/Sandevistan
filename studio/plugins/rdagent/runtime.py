"""Install only the pinned RD-Agent loop dependencies in a private interpreter.

The official distribution also declares packages for unrelated scenarios. None of
these, or the RD-Agent runtime itself, belong on Studio's Python import path.
"""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path
from threading import Lock, Thread

from ... import market

VERSION = "1.0.0"
SOURCE = Path(__file__).resolve().parent
LOCK = SOURCE / "requirements.lock"
ENTRY = SOURCE / "agent.py"
LOCAL = SOURCE.parents[1] / ".local"
BASE = (
    market.STATE
    if os.name == "nt" or not os.access(LOCAL if LOCAL.exists() else LOCAL.parent, os.W_OK)
    else LOCAL
) / "rdagent"
_INTERPRETER = "Scripts/python.exe" if os.name == "nt" else "bin/python"
_guard = Lock()
_installing = False
_failure = False


def _build():
    return "3.12-" + hashlib.sha256(LOCK.read_bytes()).hexdigest()[:12]


def interpreter():
    return BASE / _build() / _INTERPRETER


def ready():
    try:
        return (
            interpreter().is_file() and (BASE / _build() / ".verified").read_text(encoding="ascii") == VERSION
        )
    except (OSError, UnicodeError):
        return False


def status():
    with _guard:
        return {"version": VERSION, "ready": ready(), "installing": _installing, "failed": _failure}


def isolated_env(work):
    # Keep provider credentials, proxy variables, project configuration and user
    # site packages out of the workflow interpreter, including its trace dumps.
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "COMSPEC") if key in os.environ}
    env.update(
        PATH=os.defpath,
        HOME=str(work),
        USERPROFILE=str(work),
        LANG="C.UTF-8",
        TEMP=str(work),
        TMP=str(work),
        TMPDIR=str(work),
        LITELLM_LOCAL_MODEL_COST_MAP="True",
        DO_NOT_TRACK="1",
        HF_HUB_OFFLINE="1",
    )
    return env


def command():
    return [str(interpreter()), "-I", "-B", "-u", str(ENTRY)]


def _create(target, uv, env):
    # The locked binary wheels target Python 3.12 even when Studio uses a
    # different interpreter. Do not upgrade the host or install into its venv.
    if sys.version_info[:2] == (3, 12):
        venv.EnvBuilder(with_pip=not uv, symlinks=os.name != "nt").create(target)
        return
    if uv:
        cmd = [uv, "--no-config", "venv", "--python", "3.12", "--allow-existing"]
    elif os.name == "nt" and shutil.which("py"):
        cmd = ["py", "-3.12", "-I", "-m", "venv"]
    else:
        cmd = ["python3.12", "-I", "-m", "venv"]
    subprocess.run([*cmd, str(target)], check=True, stdin=subprocess.DEVNULL, timeout=300, env=env)


def _packages(uv, env):
    packages = ["--require-hashes", "--only-binary", ":all:", "--no-deps", "-r", str(LOCK)]
    if uv:
        installer = [uv, "--no-config", "--system-certs", "pip", "install", "--python", str(interpreter())]
        cached = subprocess.run(
            [*installer, "--offline", *packages],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
            check=False,
        )
        if not cached.returncode:
            return
    else:
        installer = [str(interpreter()), "-I", "-m", "pip", "install"]
    subprocess.run([*installer, *packages], check=True, stdin=subprocess.DEVNULL, timeout=900, env=env)


def install():
    target = interpreter().parent.parent
    if not ready():
        target.mkdir(parents=True, exist_ok=True)
        uv = shutil.which("uv")
        env = {
            k: v for k, v in os.environ.items() if not k.startswith(("SDV_", "OPENAI_", "AZURE_", "PYTHON"))
        }
        _create(target, uv, env)
        _packages(uv, env)
    with tempfile.TemporaryDirectory(prefix="sdv-rd-check-") as work:
        subprocess.run(
            [*command(), "--check"],
            env=isolated_env(work),
            cwd=work,
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=90,
        )
    (target / ".verified").write_text(VERSION, encoding="ascii")


def _background():
    global _failure, _installing
    try:
        subprocess.run(
            [sys.executable, "-m", "studio.setup_rdagent"],
            cwd=market.ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        failed = not ready()
    except (OSError, subprocess.SubprocessError):
        failed = True
    with _guard:
        _failure, _installing = failed, False


def start_install():
    global _installing, _failure
    with _guard:
        if not _installing and not ready():
            _installing, _failure = True, False
            try:
                Thread(target=_background, daemon=True).start()
            except RuntimeError:
                _installing, _failure = False, True
                raise
    return status()
