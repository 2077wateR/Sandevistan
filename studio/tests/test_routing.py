"""Offline tests for explicit cache permission, cost estimates and exact allocations."""

import json
import time

import pytest

from studio import devices, engine, jobs, market, parallel, routing
from studio.templates import default_config

LOCAL = {"index": 0, "uuid": "11111111-1111-1111-1111-111111111111", "available": True}
LOCAL_CARD = {"ordinal": 0, "uuid": LOCAL["uuid"]}


def test_large_grid_cost_estimate_matches_per_task_scheduler():
    windows = [(2, 2), (3, 1), (1, 1)]
    costs = [(1., [1., 2., 0.], [2., 3., 1.]), (0., [0., 1., 2.], [1., 5., 1.]),
             (4., [2., 0., 1.], [4., 1., 3.])]
    for width in (1025, 4096, 12500):
        elapsed = [0.] * len(costs)
        expected = [[0] * len(costs) for _ in windows]
        for w in (1, 0, 2):
            next_done = [(elapsed[i] or start) + first[w] + step[w]
                         for i, (start, first, step) in enumerate(costs)]
            for _ in range(width):
                rank = next_done.index(min(next_done))
                expected[w][rank] += 1
                elapsed[rank] = next_done[rank]
                next_done[rank] += costs[rank][2][w]
        assert routing._assign(costs, windows, width) == (expected, max(elapsed))


@pytest.fixture
def choices(monkeypatch, tmp_path):
    for module in (jobs, devices, market):
        monkeypatch.setattr(module, "STATE", tmp_path)
    monkeypatch.setattr(devices, "_PASSWORDS", {})
    monkeypatch.setattr(jobs, "local_devices", lambda: {"cards": [LOCAL]})
    monkeypatch.setattr(jobs, "ssh_options", lambda node: pytest.fail("unexpected SSH"))
    (node,) = devices.update_profile({"name": "Sim", "host": "lab@remote.invalid", "port": 2222})
    return [
        LOCAL_CARD,
        {
            "node": node["id"],
            "ordinal": 0,
            "uuid": "22222222-2222-2222-2222-222222222222",
            "confirmHost": node["host"],
            "confirmPort": 2222,
            "confirmPackage": "demo",
        },
    ]


def targets(choices, cache=True):
    cfg = default_config("demo")
    payload = {"devices": [choices[0], choices[1] | ({"confirmCache": "demo"} if cache else {})]}
    return jobs._targets(payload, cfg, 12, 1)


def test_windows_confirmation_and_costs_do_not_inherit_linux(choices):
    cfg = default_config("demo")
    linux = targets(choices)[1]
    [win] = devices.update_profile(linux[0] | {"platform": "windows", "autoPrepare": True})
    with pytest.raises(ValueError, match="系统"):
        targets(choices)
    choices[1]["confirmPlatform"] = "windows"
    first = targets(choices, False)[1]
    assert not first[1]["package"].get("cache")
    _, windows = targets(choices)
    assert windows[1]["package"]["node"]["platform"] == "windows"
    assert windows[1]["package"]["cache"] is True
    assert routing._key(windows, cfg) != routing._key(linux, cfg)
    devices.update_profile(win | {"platform": "linux"})
    with pytest.raises(ValueError, match="系统"):
        targets(choices)


def test_cache_authorization_is_per_target_and_dataset(choices):
    cfg = default_config("demo")
    local, remote = choices
    assert "cache" not in targets(choices, False)[1][1]["package"]
    assert targets(choices)[1][1]["package"]["cache"] is True
    for invalid in [True, False, 1, "", "daily", None, ["demo"]]:
        with pytest.raises(ValueError, match="缓存"):
            jobs._targets({"devices": [local, remote | {"confirmCache": invalid}]}, cfg, 12, 1)
    without = {k: v for k, v in remote.items() if k != "confirmPackage"}
    for request in [local, without]:
        with pytest.raises(ValueError, match="缓存"):
            jobs._targets(request | {"confirmCache": "demo"}, cfg, 12, 1)
    with pytest.raises(ValueError, match="显卡选择"):
        jobs._targets({"devices": choices, "confirmCache": "demo"}, cfg, 12, 1)
    assert "cache" not in jobs._targets(remote | {"cache": True}, cfg, 12, 1)[0][1]["package"]


def test_auto_declines_wrong_targets_and_bad_policy(choices):
    cfg = default_config("demo")
    for card in choices:
        with pytest.raises(ValueError, match="智能调度"):
            jobs.Scheduler().submit({"config": cfg, **card, "scheduling": "auto"})
    with pytest.raises(ValueError, match="智能调度"):
        jobs.Scheduler().submit({"config": cfg, "devices": choices, "scheduling": True})
    local, (node, _) = targets(choices)
    with pytest.raises(ValueError, match="智能调度"):
        routing.choose(jobs.STATE, cfg, engine.validate(cfg), [local, (node, {"ordinal": 0})])


@pytest.mark.parametrize("policy", [{}, {"scheduling": "auto"}])
def test_auto_small_job_relies_only_on_local_worker(choices, monkeypatch, policy):
    cfg = default_config("demo")
    chosen, decision = routing.choose(jobs.STATE, cfg, engine.validate(cfg), targets(choices))
    assert len(chosen) == decision["used"] == 1
    assert not decision["remote"] and decision["measured"] == 0
    assert chosen == [(None, {"config": cfg, **LOCAL_CARD})]
    received = []

    def execute(self, identifier, node, request, combos):
        received.append((node, request))

    monkeypatch.setattr(jobs.Scheduler, "_execute", execute)
    monkeypatch.setattr(jobs.Thread, "start", lambda thread: thread.run())
    job = jobs.Scheduler().submit({"config": cfg, "devices": choices, **policy})
    assert received == chosen and job["scheduling"] == decision


def test_estimates_use_link_gpu_rates_and_verified_warm_history(choices, monkeypatch):
    cfg = default_config("demo")
    formula = engine.validate(cfg)
    selected = targets(choices)
    # The same grid runs on one slow connection, then on a warm remote cache.
    monkeypatch.setattr(routing, "_windows", lambda *_: [(3_500_000, 483), (1_750_000, 190)])
    local = {"workSeconds": 4.0, "workCells": 21_000_000}
    transfer = {
        "panelUploaded": 12_000_000,
        "kernelUploaded": 1_000_000,
        "uploadSeconds": 13.0,
        "connectSeconds": 0.18,
        "unsaved": 0,
        "cacheEnabled": False,
    }
    remote = {"workSeconds": 2.0, "workCells": 21_000_000, "transfer": transfer}
    job = {"config": cfg, "devices": [local, remote]}
    routing.observe(jobs.STATE, selected, job)
    assert len(routing.choose(jobs.STATE, cfg, formula, selected)[0]) == 1
    transfer.update(cacheEnabled=True, unsaved=1)
    routing.observe(jobs.STATE, selected, job)
    assert len(routing.choose(jobs.STATE, cfg, formula, selected)[0]) == 1
    transfer.update(unsaved=0)
    routing.observe(jobs.STATE, selected, job)
    chosen, stats = routing.choose(jobs.STATE, cfg, formula, selected)
    assert len(chosen) == stats["used"] == stats["measured"] == 2
    assert stats["predictedSeconds"] < stats["localSeconds"]
    assert stats["dispatch"] == "guided"
    assert all("allocation" not in req for _, req in chosen)
    assert [req["shard"] for _, req in chosen] == [[0, 2], [1, 2]]
    assert len(routing.choose(jobs.STATE, cfg, formula, targets(choices, cache=False))[0]) == 1
    changed = cfg | {"end": "2025-12-30"}
    assert len(routing.choose(jobs.STATE, changed, formula, selected)[0]) == 1
    text = (jobs.STATE / routing._HISTORY).read_text()
    for sensitive in (cfg["code"], cfg["name"], choices[1]["confirmHost"], LOCAL["uuid"]):
        assert sensitive not in text


def test_slow_first_batch_informs_only_the_matching_auto_job(choices, monkeypatch):
    cfg = default_config("demo") | {
        "code": "score = close * weight", "axes": [{"name": "weight", "values": list(range(12))}],
    }
    formula = engine.validate(cfg)
    selected = targets(choices, cache=False)
    monkeypatch.setattr(routing, "_windows", lambda *_: [(3_500_000, 483)])
    local = {"workSeconds": 4.0, "workCells": 21_000_000}
    remote = {
        "workSeconds": 0, "workCells": 0, "seconds": 13.0,
        "transfer": {"connectSeconds": 0.2, "cacheRequested": False},
    }
    result = {"config": cfg, "devices": [local, remote], "scheduling": {"dispatch": "guided"}}
    routing.observe(jobs.STATE, selected[:1], {"config": cfg, **local})

    def decision(config, policy="auto"):
        return routing.schedule(jobs.STATE, config, formula, selected, policy)[1]

    assert decision(cfg)["used"] == 2
    routing.observe(jobs.STATE, selected, result)
    assert decision(cfg)["used"] == 1
    assert decision(cfg, "guided")["used"] == 2
    assert decision(cfg | {"end": "2025-12-30"})["used"] == 2
    # A later successful run with steady-state batches supersedes the probe.
    remote.update(workSeconds=1.0, workCells=21_000_000, seconds=3.0)
    routing.observe(jobs.STATE, selected, result)
    assert decision(cfg)["used"] == 2


def test_observation_is_optional_and_respects_expiration(choices):
    cfg = default_config("demo")
    chosen = targets(choices)
    path = jobs.STATE / routing._HISTORY
    for malformed in ("{}", "[]", "broken", "null", '{"x": null}', "z" * 300_000):
        path.write_text(malformed)
        assert not routing._load(jobs.STATE)
    key = routing._key(chosen[0], cfg)
    for t in (time.time() + 3600, time.time() - 8 * 86400):
        path.write_text(json.dumps({key: {"updated": int(t), "rate": 1}}))
        assert not routing._load(jobs.STATE)
    routing.observe(jobs.STATE, chosen[:1], {"config": cfg, "workCells": 0, "workSeconds": 0})
    assert not routing._load(jobs.STATE)
    routing.observe(jobs.STATE, chosen[:1], {"config": cfg, "workCells": 1000, "workSeconds": 0.002})
    assert routing._load(jobs.STATE)[key]["rate"] == pytest.approx(500_000)
    assert routing._key(chosen[0], cfg | {"code": "score = volume"}) != key


@pytest.mark.parametrize(
    "allocation",
    [
        [[10, 3], [5, 7]],
        [[12, 0], [12, 0]],
        [[12, 0], [13, -1]],
        [[11, True], [7, 5]],
        [[6, 6]],
        [[6.0, 6], [3, 9]],
        [[12], [0, 12]],
        [],
    ],
)
def test_partition_rejects_malformed_allocations(allocation):
    with pytest.raises(ValueError, match="分配"):
        parallel.partition(12, 2, 0, 2, allocation)


def test_asymmetric_shares_cover_exactly_once():
    a = [[12, 0, 0], [2, 8, 2], [0, 0, 12]]
    plans = [parallel.partition(12, 3, rank, 3, a) for rank in range(3)]
    for w, counts in enumerate(a):
        assert [len(plan[w]) for plan in plans] == counts
        assert [i for plan in plans for i in plan[w]] == list(range(12))


@pytest.mark.parametrize("policy", ["auto", "guided"])
def test_streaming_multi_gpu_reserves_real_work_without_cost_rejection(choices, monkeypatch, policy):
    cfg = default_config("demo")
    formula = engine.validate(cfg, stream=True)
    monkeypatch.setattr(routing, "choose", lambda *_: pytest.fail("stream must probe first"))
    selected = targets(choices, cache=False)
    chosen, decision = routing.schedule(jobs.STATE, cfg, formula, selected, policy)
    assert chosen == selected
    assert decision["mode"] == policy and decision["dispatch"] == "guided"
    assert decision["selected"] == 2 and decision["live"] is True
    assert decision["measured"] == 0 and "predictedSeconds" not in decision
