"""Pass one password to OpenSSH without using argv, env values or worker stdin."""

import mmap
import os
import secrets
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path


def password_bytes(value):
    # OpenSSH reads at most 1023 bytes and terminates at a NUL or newline.
    if not isinstance(value, str) or not value or any(c in value for c in "\r\n\0"):
        raise ValueError("请填写有效的 SSH 密码，不支持换行或空字符")
    try:
        data = value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("SSH 密码包含无效字符") from None
    if len(data) > 1023:
        raise ValueError("SSH 密码的 UTF-8 长度不能超过 1023 字节")
    return data


@contextmanager
def askpass(password):
    """Only a launcher is written to disk. The private channel lasts for one ssh process."""
    with tempfile.TemporaryDirectory(prefix="sdv-ssh-") as folder, ExitStack() as cleanup:
        windows = os.name == "nt"
        helper = Path(folder) / ("askpass.cmd" if windows else "askpass")
        env = dict(
            os.environ,
            SSH_ASKPASS=str(helper),
            SSH_ASKPASS_REQUIRE="force",
            SDV_ASKPASS_PYTHON=sys.executable,
            SDV_ASKPASS_SCRIPT=str(Path(__file__).resolve()),
        )
        env.pop("SSH_ASKPASS_PROMPT", None)
        if windows:
            tag = "Local\\sdv-ssh-" + secrets.token_hex(24)
            memory = cleanup.enter_context(mmap.mmap(-1, 1024, tagname=tag))
            memory.write(password)
            env["SDV_ASKPASS_CHANNEL"] = tag
            launcher = '@"%SDV_ASKPASS_PYTHON%" -I -S "%SDV_ASKPASS_SCRIPT%"\r\n'
        else:
            pipe = str(helper) + ".fifo"
            os.mkfifo(pipe, 0o600)
            fd = os.open(pipe, os.O_RDWR | os.O_NONBLOCK)
            cleanup.callback(os.close, fd)
            os.write(fd, password)
            env["SDV_ASKPASS_CHANNEL"] = pipe
            launcher = '#!/bin/sh\nexec "$SDV_ASKPASS_PYTHON" -I -S "$SDV_ASKPASS_SCRIPT"\n'
        helper.write_bytes(launcher.encode("ascii"))
        helper.chmod(0o700)
        yield {"env": env, "creationflags": subprocess.CREATE_NO_WINDOW if windows else 0}


def _read_once():
    if os.environ.get("SSH_ASKPASS_PROMPT"):
        return b""  # Never answer a confirmation or a notification.
    channel = os.environ["SDV_ASKPASS_CHANNEL"]
    if os.name == "nt":
        with mmap.mmap(-1, 1024, tagname=channel) as memory:
            data = memory[:].rstrip(b"\0")
            memory[:] = bytes(1024)
            return data
    with os.fdopen(os.open(channel, os.O_RDONLY | os.O_NONBLOCK), "rb") as pipe:
        return pipe.read(1024)


if __name__ == "__main__":
    data = _read_once()
    if not data:
        sys.exit(1)
    sys.stdout.buffer.write(data)
