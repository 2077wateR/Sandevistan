"""Studio-owned SSH credentials, scoped to this profile and exact SSH endpoint."""

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

UNAVAILABLE = "本机凭据库不可用，请解锁系统密钥环后重试，或取消勾选「在本机记住密码」。"


def _key(home, node):
    identity = (str(home.resolve()), node["id"], node["host"], str(node["port"]))
    return hashlib.sha256("\0".join(identity).encode()).hexdigest()


def _windows(home, key, action, password):
    from .ai_settings import _windows_key

    path = home / f".ssh-{key}.dpapi"
    if action == "clear":
        path.unlink(missing_ok=True)
    elif action == "read":
        if path.exists():
            return _windows_key(path.read_bytes(), decrypt=True)
    else:
        protected = _windows_key(password)
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=home, prefix=".ssh-", suffix=".dpapi", delete=False) as file:
            temp = Path(file.name)
        try:
            temp.write_bytes(protected)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return None


def _access(home, node, action, password=b""):
    key = _key(home, node)
    try:
        if os.name == "nt":
            return _windows(home, key, action, password)
        # PyGObject is distributed with the desktop's Python, independently
        # of the project's CUDA environment. Never put a password in argv/env.
        label = f"Sandevistan Studio · SSH {node['host']}:{node['port']}"
        result = subprocess.run(
            ["/usr/bin/python3", "-I", "-B", str(Path(__file__).resolve()), action, key, label],
            input=password, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            check=True, timeout=6,
        )
        return result.stdout or None
    except (OSError, subprocess.SubprocessError, ValueError):
        raise ValueError(UNAVAILABLE) from None


def read(home, node):
    from .ssh_askpass import password_bytes

    data = _access(home, node, "read")
    if data:
        return password_bytes(data.decode("utf-8"))
    return None


def store(home, node, password):
    _access(home, node, "store", password)


def clear(home, node):
    _access(home, node, "clear")


def _secret_service(action, key, label):
    import gi

    gi.require_version("Secret", "1")
    from gi.repository import Secret

    service = Secret.Service.get_sync(Secret.ServiceFlags.OPEN_SESSION, None)
    collection = Secret.Collection.for_alias_sync(
        service, Secret.COLLECTION_DEFAULT, Secret.CollectionFlags.NONE, None,
    )
    if collection is None or collection.get_locked():
        raise SystemExit(1)
    attrs = {"profile": key}
    schema = Secret.Schema.new(
        "org.sandevistan.Studio.SSH", Secret.SchemaFlags.NONE, {"profile": Secret.SchemaAttributeType.STRING},
    )
    if action == "store":
        password = sys.stdin.buffer.read().decode("utf-8")
        if not password or not Secret.password_store_sync(
            schema, attrs, Secret.COLLECTION_DEFAULT, label, password, None,
        ):
            raise SystemExit(1)
    elif action == "clear":
        Secret.password_clear_sync(schema, attrs, None)
        if Secret.password_lookup_sync(schema, attrs, None) is not None:
            raise SystemExit(1)
    elif action == "read":
        password = Secret.password_lookup_sync(schema, attrs, None)
        if password:
            sys.stdout.buffer.write(password.encode("utf-8"))
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    _secret_service(*sys.argv[1:])
