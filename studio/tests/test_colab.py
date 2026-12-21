"""Colab transport tests. Never contact a runtime or start the real CLI."""

import os
import subprocess

import pytest

from studio import devices, remote_package


pytestmark = pytest.mark.skipif(os.name != "posix", reason="OpenSSH POSIX proxy configuration")
NODE = {"name": "Google Colab", "host": "colab", "port": 22, "root": "", "auth": "key"}
CONFIG = """user root
hostname colab
stricthostkeychecking false
userknownhostsfile /dev/null
identityfile /home/test/.ssh/colab-key
proxycommand /opt/bin/colab ssh --proxy-mode -s colab -i /home/test/.ssh/colab-key
"""


def mock_ssh(monkeypatch, config=CONFIG):
    def run(argv, **kwargs):
        assert argv[:2] == ["ssh", "-G"]
        assert argv[-1] in ("colab", "root@colab")
        return subprocess.CompletedProcess(argv, 0, stdout=config, stderr="")

    monkeypatch.setattr(subprocess, "run", run)


def test_colab_only_runs_commands_on_an_existing_session(monkeypatch):
    mock_ssh(monkeypatch)
    prefix = ["/opt/bin/colab", "ssh", "-s", "colab", "-i", "/home/test/.ssh/colab-key", "--"]
    query, stream = devices._probe_request(NODE)
    assert query[:-1] == prefix
    assert "nvidia-smi" in query[-1] and "input" in stream
    upload = remote_package.bootstrap(b"test worker")
    assert devices.ssh_command(NODE, upload) == prefix + [upload]
    worker = devices.worker_command(NODE | {"host": "root@colab", "root": "/opt/Sandevistan"})
    assert worker[:-1] == prefix and "studio.worker" in worker[-1]


def test_colab_default_identity(monkeypatch):
    mock_ssh(monkeypatch, CONFIG.replace("/opt/bin/colab", "colab").replace(" -i /home/test/.ssh/colab-key", ""))
    assert devices.ssh_command(NODE, "pwd") == ["colab", "ssh", "-s", "colab", "--", "pwd"]


@pytest.mark.parametrize("change", [{"port": 2222}, {"host": "lab"}, {"host": "dev@colab"}, {"auth": "password"}])
def test_unrelated_nodes_keep_strict_ssh(monkeypatch, change):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("unrelated alias lookup"))
    command = devices.ssh_command(NODE | change, "pwd")
    assert command[0] == "ssh" and "-oStrictHostKeyChecking=yes" in command
    if change.get("auth") == "password":
        assert "-oProxyCommand=none" in command


def test_regular_ssh_host_named_colab_keeps_strict_verification(monkeypatch):
    mock_ssh(monkeypatch, "user root\nhostname colab\nproxycommand ssh -W colab:22 gateway\n")
    command = devices.ssh_command(NODE, "pwd")
    assert command[0] == "ssh" and "-oStrictHostKeyChecking=yes" in command


@pytest.mark.parametrize("config", [
    CONFIG.replace("user root", "user other"),
    CONFIG.replace("false", "true"),
    CONFIG.replace("/dev/null", "~/.ssh/known_hosts"),
    CONFIG.replace("-s colab", "-s unrelated"),
    CONFIG.replace("-s colab", "-s colab --rm"),
    CONFIG.replace("-s colab", "-s colab --gpu A100"),
    CONFIG.replace("-i /home/test/.ssh/colab-key", "-i /tmp/unrelated"),
])
def test_cannot_substitute_target_or_enable_provisioning(monkeypatch, config):
    mock_ssh(monkeypatch, config)
    with pytest.raises(ValueError, match="Colab"):
        devices.ssh_command(NODE, "pwd")


def local_cli(monkeypatch, tmp_path, script):
    executable = tmp_path / "colab"
    executable.write_text("#!/bin/sh\n" + script)
    executable.chmod(0o700)
    mock_ssh(monkeypatch, CONFIG.replace("/opt/bin/colab", str(executable)))


def test_missing_session_error_is_actionable_and_private(monkeypatch, tmp_path):
    local_cli(monkeypatch, tmp_path, """echo "[colab] session 'colab' not found. private detail" >&2
exit 2
""")
    with pytest.raises(ValueError, match="colab sessions") as error:
        devices.probe(NODE)
    assert "private detail" not in str(error.value)


def test_colab_cold_start_and_gpu_detection(monkeypatch, tmp_path):
    local_cli(monkeypatch, tmp_path, """set -eu
test "$1" = ssh && test "$2" = -s && test "$3" = colab && test "$6" = -- || exit 2
grep -q 'CUDA' || exit 3
echo SDV_MISSING_ROOT
echo '0, GPU-test, NVIDIA L4, 23034, 1, 0, 35, 580.82.07, 8.9'
""")
    communicate = subprocess.Popen.communicate

    def check_timeout(self, *args, **kwargs):
        assert kwargs["timeout"] >= 60
        return communicate(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", check_timeout)
    [card] = devices.probe(NODE)
    assert card["name"] == "NVIDIA L4" and card["total"] == 23034
    assert card["available"] and card["usePackage"]


def test_timeout_stops_only_the_colab_probe_group(monkeypatch, tmp_path):
    local_cli(monkeypatch, tmp_path, "exec sleep 5\n")
    killpg = os.killpg
    killed = []

    def record(group, sig):
        assert group != os.getpgrp()
        killed.append(group)
        killpg(group, sig)

    def timeout(self, *args, **kwargs):
        assert os.getpgid(self.pid) == self.pid
        raise subprocess.TimeoutExpired(self.args, kwargs["timeout"])

    monkeypatch.setattr(os, "killpg", record)
    monkeypatch.setattr(subprocess.Popen, "communicate", timeout)
    with pytest.raises(ValueError, match="Colab.*超时"):
        devices.probe(NODE)
    assert len(killed) == 1
