"""Mixed-device Studio tests. All child processes and GPU checks are local."""

import gzip
import json
import platform
import subprocess
import sys
import time

import pytest

from studio import devices, engine, jobs, market
from studio.templates import default_config

LOCAL = {"uuid": "11111111-1111-1111-1111-111111111111", "index": 0, "available": True, "name": "First"}
SECOND = {"uuid": "22222222-2222-2222-2222-222222222222", "index": 1, "available": True, "name": "Second"}
REMOTE_ID = "33333333-3333-3333-3333-333333333333"
LOCAL_CARD = {"ordinal": 0, "uuid": LOCAL["uuid"]}
SECOND_CARD = {"ordinal": 1, "uuid": SECOND["uuid"]}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for module in (jobs, devices, market):
        monkeypatch.setattr(module, "STATE", tmp_path)
    monkeypatch.setattr(devices, "_PASSWORDS", {})
    monkeypatch.setattr(jobs, "local_devices", lambda: {"cards": [LOCAL, SECOND]})
    return tmp_path


def remote_target(**options):
    node = devices.update_profile({"name": "Lab", "host": "dev@lab.invalid", "port": 2222, **options})[-1]
    return {
        "node": node["id"],
        "ordinal": 0,
        "uuid": REMOTE_ID,
        "confirmHost": node["host"],
        "confirmPort": node["port"],
        "confirmPackage": "demo",
    }


def config():
    return default_config("demo") | {
        "start": "2024-01-02",
        "end": "2024-04-10",
        "extraRanges": [{"start": "2024-05-02", "end": "2024-07-19"}],
    }


def wait(scheduler, identifier, timeout=12):
    end = time.monotonic() + timeout
    while scheduler.active and time.monotonic() < end:
        time.sleep(0.025)
    assert scheduler.active is None
    return scheduler.status(identifier)


def test_balanced_partitions_cover_each_pair_once():
    from studio.parallel import partition

    for width in (1, 2, 3, 13, 32, 63, 256):
        for periods in (1, 2, 5, 32):
            for size in (1, 2, 3, 5, 11, 32):
                if size > width * periods:
                    continue
                plans = [partition(width, periods, i, size) for i in range(size)]
                totals = [sum(map(len, p)) for p in plans]
                assert min(totals) and max(totals) - min(totals) <= 1
                for j in range(periods):
                    assert sorted(i for p in plans for i in p[j]) == list(range(width))


def test_all_targets_validated_before_any_process_or_connection(monkeypatch):
    remote = remote_target()

    def reject(*a, **kw):
        pytest.fail("validation must finish before starting the job")

    monkeypatch.setattr(jobs, "Thread", reject)
    monkeypatch.setattr(subprocess, "Popen", reject)
    for targets, message in [
        ([], "显卡"),
        ([None], "显卡"),
        ([LOCAL_CARD, LOCAL_CARD], "重复"),
        ([LOCAL_CARD, remote | {"uuid": LOCAL["uuid"]}], "重复"),
        ([LOCAL_CARD, remote, remote | {"uuid": SECOND["uuid"]}], "重复"),
        ([LOCAL_CARD, SECOND_CARD | {"uuid": "old"}], "本机"),
        ([LOCAL_CARD, remote | {"confirmHost": "other.invalid"}], "主机"),
        ([LOCAL_CARD, remote | {"confirmPort": 22}], "主机"),
        ([LOCAL_CARD, remote | {"uuid": "bad"}], "检测"),
        ([LOCAL_CARD, remote | {"confirmPackage": "daily"}], "确认"),
        ([LOCAL_CARD, {k: v for k, v in remote.items() if k != "confirmPackage"}], "确认"),
    ]:
        with pytest.raises(ValueError, match=message):
            jobs.Scheduler().submit({"config": config(), "devices": targets})
    with pytest.raises(ValueError, match="CSV"):
        jobs.Scheduler().submit(
            {"config": config() | {"dataset": "csv-" + "a" * 20}, "devices": [LOCAL_CARD, remote]}
        )
    with pytest.raises(ValueError, match="显卡"):
        jobs.Scheduler().submit({"config": config(), "devices": [LOCAL_CARD, SECOND_CARD], "ordinal": 1})
    with pytest.raises(ValueError, match="可分配"):
        fixed = config() | {"axes": [], "code": "score = close", "extraRanges": []}
        jobs.Scheduler().submit({"config": fixed, "devices": [LOCAL_CARD, remote]})


def test_multiple_cards_per_host_and_selected_controller():
    remote = remote_target()
    another = remote | {"ordinal": 1, "uuid": "44444444-4444-4444-4444-444444444444"}
    choices = [remote, SECOND_CARD, LOCAL_CARD, another]
    targets = jobs._targets({"devices": choices}, config(), 12, 2)
    assert [req["shard"] for _, req in targets] == [[i, 4] for i in range(4)]
    assert [req["package"]["ordinal"] for node, req in targets if node] == [0, 1]
    # Preserve selection order even if a package appears before any local choice.
    assert [req["ordinal"] for _, req in targets] == [1, 1, 0, 1]
    assert targets[2][1]["demoUuid"] == SECOND_CARD["uuid"]
    assert all("demoUuid" not in req for node, req in targets if node)


def test_remote_projects_can_share_a_grid_without_local_cuda(monkeypatch):
    remote = remote_target(root="/srv/studio", autoPrepare=False)
    del remote["confirmPackage"]
    another = remote | {"ordinal": 1, "uuid": "44444444-4444-4444-4444-444444444444"}
    monkeypatch.setattr(jobs, "local_devices", lambda: pytest.fail("no local controller needed"))
    targets = jobs._targets({"devices": [remote, another]}, config(), 12, 2)
    assert [req["ordinal"] for _, req in targets] == [0, 1]
    assert all(node["id"] == remote["node"] and "package" not in req for node, req in targets)


def test_invalid_partition_cannot_reach_cuda():
    from studio.parallel import partition

    for rank, count in ((0, 0), (-1, 3), (3, 3), (1, 8), (True, 2), (0, 1.5)):
        with pytest.raises(ValueError):
            partition(2, 2, rank, count)


# A rendezvous makes serial scheduling fail the test. Only localhost subprocesses
# are started, never ssh, and the worker gets no access to other node profiles.
WORKER = r"""
from pathlib import Path
import json, os, sys, time
from studio.parallel import partition
from studio.engine import validate
from studio.market import requested_ranges
root, mode, connection = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
req=json.load(sys.stdin)
rank,size=req["shard"]
assert "password-for-test" not in json.dumps(req)
assert ("SSH_ASKPASS" in os.environ) == ("package" in req)
assert (connection=="ssh") == (rank==2)
cfg=req["config"]
combos=validate(cfg).combos
windows=requested_ranges(cfg)
slices=partition(len(combos),len(windows),rank,size)
total=sum(map(len,slices))
(root/("started-"+str(rank))).write_text(str(os.getpid()))
end=time.monotonic()+8
while len(list(root.glob("started-*")))<size:
    assert time.monotonic()<end, "workers did not run concurrently"
    time.sleep(.01)
print(json.dumps(dict(done=1,total=total,message="ready")),flush=True)
if mode=="stop":
    time.sleep(45)
if mode=="fail":
    if rank==1:
        print(json.dumps(dict(error="device offline")),flush=True)
        sys.exit(0)
    time.sleep(45)
if mode=="legacy" and rank==2:
    print(json.dumps(dict(done=0,total=len(combos)*len(windows),message="previous version")),flush=True)
    sys.exit(0)
parts=[]
for w,ids in zip(windows,slices):
    if not ids:
        parts.append(None)
        continue
    periods={w["start"][:4]:0, w["start"][:7]:0}
    rows=[dict(id=i,params=combos[i],metrics={"sharpe":i},periods=periods,curves={
        k:[i,i] for k in ("gain","draw","ic","rankIc","daily","turnover")}) for i in ids]
    if rank==1 and mode=="duplicate":
        rows[0]["id"]=0
    dates=["2024-01-03","2024-01-04"] if w==windows[0] else ["2024-05-03","2024-05-06"]
    if rank==1 and mode=="calendar":
        dates[1]=dates[1][:-1]+'5'
    if rank==1 and mode=="incomplete":
        rows[-1]["curves"]["daily"].pop()
    parts.append(dict(baseDate=w["start"],dates=dates,rows=rows,benchmark={k:[0.,0.] for k in ("daily","gain","draw")}))
if not rank:
    time.sleep(.1)
value=dict(config=cfg,device="Device "+str(rank),seconds=0.1,source={"id":"demo","count":160},
           shard=req["shard"],inputs=[("b" if mode=="data" and rank==2 else "a")*64]*len(windows),parts=parts)
print(json.dumps(dict(result=value)),flush=True)
"""


def mixed_job(monkeypatch, folder, mode):
    package = remote_target(auth="password", password="password-for-test")
    full = devices.update_profile(
        {
            "name": "Installed",
            "host": "second.invalid",
            "port": 22,
            "root": "/srv/studio",
            "autoPrepare": False,
        }
    )[-1]
    project = {
        "node": full["id"],
        "ordinal": 1,
        "uuid": "44444444-4444-4444-4444-444444444444",
        "confirmHost": full["host"],
        "confirmPort": 22,
    }

    def command(node):
        return [sys.executable, "-c", WORKER, str(folder), mode, "ssh" if node else "local"]

    monkeypatch.setattr(jobs, "worker_command", command)
    scheduler = jobs.Scheduler()
    task = scheduler.submit({"config": config(), "devices": [LOCAL_CARD, package, project]})
    return scheduler, task["id"]


def test_mixed_job_runs_concurrently_and_publishes_one_ordered_report(monkeypatch, isolated):
    scheduler, identifier = mixed_job(monkeypatch, isolated, "ok")
    status = wait(scheduler, identifier)
    assert status["state"] == "done", status
    assert len({f.read_text() for f in isolated.glob("started-*")}) == 3
    assert status["done"] == status["total"] == 24
    assert [lane["done"] for lane in status["devices"]] == [8, 8, 8]
    [entry] = jobs.history()
    assert entry["count"] == 12 and entry["best"]["sharpe"] == 11
    assert [d["node"] for d in entry["devices"]] == [None, "Lab", "Installed"]
    data = gzip.decompress(jobs.run_path(identifier).with_suffix(".gz").read_bytes())
    assert b"password-for-test" not in data and b"lab.invalid" not in data
    result = json.loads(data)
    assert result["devices"] == entry["devices"]
    for part in [result, *result["extraResults"]]:
        assert [row["id"] for row in part["rows"]] == list(range(12))


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("fail", "device offline"),
        ("duplicate", "参数组合"),
        ("data", "行情不一致"),
        ("calendar", "交易日"),
        ("legacy", "更新远端"),
        ("incomplete", "逐日结果不完整"),
    ],
)
def test_bad_or_partial_results_are_never_published(monkeypatch, isolated, mode, error):
    scheduler, identifier = mixed_job(monkeypatch, isolated, mode)
    status = wait(scheduler, identifier)
    assert status["state"] == "error" and error in status["message"], status
    assert not jobs.history() and not scheduler._processes


def test_cancel_stops_every_worker_and_freezes_progress(monkeypatch, isolated):
    scheduler, identifier = mixed_job(monkeypatch, isolated, "stop")
    end = time.monotonic() + 12
    while scheduler.status(identifier)["done"] < 3 and time.monotonic() < end:
        time.sleep(0.02)
    state = scheduler.status(identifier)
    assert state["done"] == 3
    children = list(scheduler._processes.values())
    assert len(children) == 3
    state["devices"][0]["done"] = 99
    assert scheduler.status(identifier)["devices"][0]["done"] == 1
    assert scheduler.cancel(identifier)["state"] == "cancelled"
    assert wait(scheduler, identifier)["done"] == 3
    assert all(proc.returncode for proc in children) and not jobs.history()


def test_native_package_accepts_turing_without_lowering_local_minimum(monkeypatch):
    node = devices.check_profile({"name": "Lab", "host": "test.invalid", "port": 22})

    def probe(cmd, **_):
        return subprocess.CompletedProcess(cmd, 0, "0,GPU-123,Test,10240,0,0,0,1,7.5\n", "")

    monkeypatch.setattr(subprocess, "run", probe)
    [card] = devices.probe(node)
    assert card["available"] and card["usePackage"]
    assert not devices.supports_cuda((7, 5), windows=False)
    [card] = devices.probe(node | {"root": "/srv/studio", "autoPrepare": False})
    assert not card["available"]


@pytest.mark.parametrize("fixed", [False, True])
def test_real_cuda_split_results_match_unsplit_job(fixed):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not devices.supports_cuda(torch.cuda.get_device_capability()):
        pytest.skip("A supported CUDA GPU is required")
    cfg = config()
    if fixed:
        cfg.update(axes=[], code="score = close")
    else:
        cfg.update(
            code="score = rolling_mean(close, days) + volume * w",
            axes=[{"name": "days", "values": [3, 9, 21]}, {"name": "w", "values": [1e-6, 2e-6, 3e-6]}],
        )
    width = len(engine.validate(cfg).combos)
    expected = engine.evaluate(cfg, 0)
    # Also exercise cross-device input copies on machines with a second card.
    second = next(
        (
            i
            for i in range(1, torch.cuda.device_count())
            if devices.supports_cuda(torch.cuda.get_device_capability(i))
        ),
        0,
    )
    ordinals = [0, second]
    parts = [engine.evaluate(cfg, i, shard=[rank, 2], demo_ordinal=0) for rank, i in enumerate(ordinals)]
    from studio.parallel import merge

    targets = [(None, {"ordinal": i}) for i in ordinals]
    actual = merge(parts, cfg, engine.validate(cfg).combos, targets, 0.1)
    assert sum(lane["total"] for lane in actual["devices"]) == 2 * width
    compare_reports(expected, actual)


def compare_reports(expected, actual):
    import numpy as np

    for left, right in zip(
        [expected, *expected["extraResults"]], [actual, *actual["extraResults"]], strict=True
    ):
        assert left["dates"] == right["dates"]
        for key, series in left["benchmark"].items():
            np.testing.assert_allclose(series, right["benchmark"][key], rtol=1e-5, atol=1e-7)
        for a, b in zip(left["rows"], right["rows"], strict=True):
            assert (a["id"], a["params"]) == (b["id"], b["params"])
            for field in ("metrics", "curves", "periods"):
                assert a[field].keys() == b[field].keys()
                for key in a[field]:
                    np.testing.assert_allclose(
                        np.asarray(a[field][key], dtype=float),
                        np.asarray(b[field][key], dtype=float),
                        rtol=2e-5,
                        atol=1e-6,
                        equal_nan=True,
                        err_msg=key,
                    )


LOOPBACK = """
import io, json, sys
from studio import devices, worker

def local_only(node, command):
    assert node["host"] == "dev@lab.invalid"
    return ["env", "HOME=" + sys.argv[1], "sh", "-c", command]

devices.ssh_command = local_only
request = json.load(sys.stdin.buffer)
if "package" in request:
    # Emulate the second GPU only inside this test process. No network/SSH.
    assert request["package"]["uuid"] == sys.argv[2]
    request["package"]["uuid"] = request["uuid"]
sys.stdin = io.TextIOWrapper(io.BytesIO(json.dumps(request).encode()))
worker.main()
"""


@pytest.mark.skipif(sys.platform != "linux" or platform.machine() != "x86_64", reason="Linux native worker")
def test_local_cuda_and_native_worker_in_one_scheduler_job(monkeypatch, isolated):
    """Exercise the entire mixed protocol on one physical CUDA GPU."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not devices.supports_cuda(torch.cuda.get_device_capability()):
        pytest.skip("A supported CUDA GPU is required")
    gpu_id = str(torch.cuda.get_device_properties(0).uuid)
    monkeypatch.setattr(jobs, "local_devices", lambda: {"cards": [LOCAL | {"uuid": gpu_id}]})

    def command(node):
        assert node is None
        return [sys.executable, "-c", LOOPBACK, str(isolated), REMOTE_ID]

    monkeypatch.setattr(jobs, "worker_command", command)
    cfg = config()
    scheduler = jobs.Scheduler()
    task = scheduler.submit({"config": cfg, "devices": [{"ordinal": 0, "uuid": gpu_id}, remote_target()]})
    status = wait(scheduler, task["id"], timeout=120)
    assert status["state"] == "done", status
    assert [card["done"] for card in status["devices"]] == [12, 12]
    [report] = jobs.history()
    assert report["devices"][1]["packageReused"] is False
    with gzip.open(jobs.run_path(task["id"]).with_suffix(".gz")) as stream:
        actual = json.load(stream)
    compare_reports(engine.evaluate(cfg, 0), actual)
