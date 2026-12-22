"""Native scoring reuse, exact paired ranks and bounded factor storage."""

import itertools
import json

import numpy as np
import pytest

from studio import engine, market
from studio.templates import default_config
from studio.tests import test_market_sync as sync
from studio.tests.test_remote_bulk import legacy_handshake

fixture = sync.fixture


@pytest.mark.parametrize("n", [5, 127, 128, 257, 4096, 4097, 5718, 8192])
def test_paired_return_ranks_independent_ties_missing_and_warmup(n):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from sandevistan._remote_kernels import _paired_returns, _return_order
    from sandevistan._remote_plan import _rank_width

    rng = np.random.default_rng(1218)
    warmup, days, batch = 3, 8, 5
    choices = [-np.inf, -4, -0., 0., 1., 1., 2., np.inf, np.nan]
    labels = rng.choice(choices, (warmup + days, n)).astype("f")
    labels[warmup] = np.nan
    labels[warmup + 1] = 3
    labels[warmup + 2] = np.arange(n)[::-1]
    labels[-1, :5] = [-0., 0., -0., 0., 0.]
    x = rng.normal(size=(batch, warmup + days, n)).astype("f")
    x[rng.random(x.shape) < .38] = np.nan
    x[0, warmup + 1] = np.nan
    x[1, warmup + 1] = np.nan
    x[1, warmup + 1, 0] = 1
    x[-1] = 1
    x[:, ~np.isfinite(labels)] = np.nan
    expected = np.full((batch, days, n), np.nan, dtype="f")
    for b, day in itertools.product(range(batch), range(days)):
        valid = np.isfinite(x[b, day + warmup])
        _, inv, count = np.unique(labels[day + warmup, valid], return_inverse=True, return_counts=True)
        expected[b, day, valid] = (np.cumsum(count) - .5 * (count - 1))[inv]
    block, warps = _rank_width(n)
    returns = torch.as_tensor(labels, device="cuda")[warmup:]
    ranks = torch.as_tensor(x, device="cuda")[:, warmup:]
    order = torch.empty_like(returns, dtype=torch.int32)
    ties = torch.empty_like(order)
    # Sentinels on both sides detect stray writes in a padded final row.
    out = returns.new_full((batch * days * n + 2,), -17.)
    _return_order[(days,)](returns, order, ties, n, BLOCK=block, num_warps=warps)
    _paired_returns[(days, batch)](ranks, order, ties, out[1:], n, ranks.stride(0), BLOCK=block, num_warps=warps)
    actual = out.cpu().numpy()
    assert actual[0] == actual[-1] == -17
    np.testing.assert_array_equal(actual[1:-1].reshape(expected.shape), expected)


def _stream(cfg, package, sizes):
    count = len(engine.validate(cfg, stream=True).combos)
    windows = [iter(range(count)) for _ in range(1 + len(cfg.get("extraRanges", [])))]
    claims = [itertools.cycle(sizes) for _ in windows]
    rows, batches = [], []

    def pull(w):
        return list(itertools.islice(windows[w], next(claims[w])))

    def collect(**event):
        if "batch" in event:
            batches.append(len(event["batch"]))
            rows.extend(event["batch"])

    stats = engine.evaluate(cfg, 0, package=package, shard=[0, 1], pull=pull, prefetch=pull, emit=collect)
    assert [r["id"] for r in rows] == list(range(count)) * len(windows)
    assert stats["completed"] == len(rows)
    assert stats["transfer"]["remoteFactors"] == len(rows)
    assert stats["transfer"]["panelUploaded"] == 0
    return rows, batches, stats["transfer"]


@sync.NATIVE
@pytest.mark.parametrize("kind", ["weighted", "fixed", "uneven", "dynamic", "limited", "disabled"])
def test_combined_native_results_match_every_legacy_value(fixture, monkeypatch, kind):
    from sandevistan import _remote_cuda as wire
    from sandevistan import _remote_program as remote

    node, _ = fixture
    sync.source(size=517)
    close = np.load(market.DAILY / "close.npy")
    close[65:71, :200] = 2.
    close[69, :51] = np.nan
    close[112, 44:77] = np.nan
    np.save(market.DAILY / "close.npy", close)
    package = sync.package_for(node) | {"cache": True}
    package["marketVersion"] = sync.run_action(package, "sync")["version"]
    cfg = default_config() | {
        "start": "2023-02-15", "end": "2023-05-10",
        "extraRanges": [{"start": "2023-06-01", "end": "2023-07-24"}],
        "axes": [{"name": "window", "values": [3, 4, 5, 6]},
                 {"name": "period", "values": list(range(2, 11))},
                 {"name": "weight", "values": [.1, .9]}],
    }
    sizes = [36]
    if kind == "fixed":
        cfg["code"] = cfg["code"].replace("weight", "0.5")
        cfg["axes"].pop()
    if kind == "uneven":
        cfg["axes"][1]["values"][4] = 1
        cfg["axes"][2]["values"] = [.2, .03, -1.35]
        sizes = [17, 8, 23, 41, 13]
    if kind == "dynamic":
        cfg["code"] = ("ret = pct_change(close, window)\nvol = volume / rolling_mean(volume, period)\n"
                       "score = cs_rank(weight * ret + scale * vol)")
        cfg["axes"].append({"name": "scale", "values": [.7, -.2]})
        cfg["lag"] = 0
        sizes = [32]
    if kind in ("limited", "disabled"):
        init = remote.FactorCache.__init__

        def fit(self, worker, program, room, stats):
            panel = max((b.size for b in program.cache_inputs.values()), default=0)
            return init(self, worker, program, min(room, 4 * panel * (3 if kind == "limited" else 0)), stats)

        monkeypatch.setattr(remote.FactorCache, "__init__", fit)
    rows, batches, stats = _stream(cfg, package, sizes)
    assert stats["scoreBatches"] > 0 and stats["scoreGroups"] > stats["scoreBatches"]
    # The controller may publish several GPU scoring groups in one batch.
    assert 0 < stats["scoreMaxCombinations"] <= 16
    assert stats["scoreMaxCombinations"] <= max(batches) <= 32
    assert stats["returnOrderHits"] > 0
    runtime_periods = getattr(engine.validate(cfg, stream=True), "period_slots", None)
    if kind == "uneven" and not runtime_periods:
        assert stats["returnOrderBuilds"] > 2
    else:
        assert stats["returnOrderBuilds"] == 2
    if kind in ("weighted", "fixed"):
        assert stats["factorCacheMisses"] == 2 * (4 + 9)
        assert stats["factorCacheRevisits"] > 0 and stats["factorStagesPruned"] > 0
    if kind == "limited":
        assert stats["factorCacheMisses"] > 2 * (4 + 9) and stats["factorCacheHits"] > 0
    if kind == "disabled":
        assert not stats.get("factorCacheBytes") and not stats.get("factorCacheHits")
    legacy_handshake(wire, monkeypatch)
    expected, _, old = _stream(cfg, package, sizes)
    assert not old.get("asyncPackets") and not old.get("bulkRequests")
    assert old.get("scoreBatches", 0) == (stats["scoreBatches"] if runtime_periods else 0)
    assert old.get("returnOrderBuilds", 0) == (2 if runtime_periods else 0)
    assert json.dumps(rows, sort_keys=True) == json.dumps(expected, sort_keys=True)


def test_factor_slots_eviction_panel_version_incomplete_and_shared_ancestor():
    torch = pytest.importorskip("torch")
    from sandevistan._remote_cuda import Buffer
    from sandevistan._remote_program import (
        BATCH,
        Program,
        ResidentPrograms,
        _Launch,
        memory_reserve,
    )

    class Worker:
        sm = 86
        cache = None
        total = 8 << 30
        # Four active panels, then enough headroom for three cached slots.
        free = memory_reserve(total) + 4 * 64 + 4 * 3 * 64

        def reset(self):
            self.slots = self.allocated = self.modules = 0

        def module(self, *args):
            self.modules += 1
            return self.modules - 1

        def allocate(self, count, dtype):
            self.allocated += count * dtype.itemsize
            self.slots += 1
            return Buffer(self.slots - 1, count * dtype.itemsize, dtype)

        def upload_panel(self, *args):
            pass

    worker = Worker()
    worker.reset()
    stats = {}
    resident = ResidentPrograms(worker, stats)
    data = torch.arange(16, dtype=torch.float32)

    def prepare(window, *, panel=data, shared=False, complete=True, module=b"rank"):
        program = Program(resident)
        src = program.panel(panel)
        a, b = program.array(16, fixed=True), program.array(16, fixed=True)
        out = program.array(16)
        program.cache_inputs[b.id] = b
        for binary in (b"rolling", module, b"variable"):
            resident.module(binary, "run", 4, 0)
        program._launches.append(_Launch(0, (1, 1, 1), (src, a, window)))
        program.mark_fixed(0, [src], [a])
        program._launches.append(_Launch(1, (1, 1, 1), (a, b)))
        program.mark_fixed(1, [a], [b], rank=True)
        program._launches.append(_Launch(2, (1, 1, 1), (b, a if shared else src, out, BATCH)))
        resident.prepare(program, 1)
        resident.state.complete = complete
        cached = program._launches[-1].args[0]
        assert cached.id == 4 and cached.offset in (0, 64, 128)
        return [op.kernel for op in program._launches], cached.offset

    cold = [0, 1, 2]
    assert prepare(3) == (cold, 0)
    assert prepare(4) == (cold, 64)
    assert prepare(5) == (cold, 128)
    assert stats["factorCacheBytes"] == 3 * 64
    assert prepare(3) == ([2], 0)
    assert stats["factorStagesPruned"] == 1
    # The unneeded rolling result was omitted. It must be rebuilt if a
    # second branch starts reading it, even if the rank remains a hit.
    assert prepare(3, shared=True) == ([0, 2], 0)
    assert prepare(5, shared=True) == ([0, 2], 128)
    assert prepare(6) == (cold, 64)
    assert prepare(4)[0] == cold
    assert prepare(5, complete=False)[0] == [2]
    assert prepare(5)[0] == cold
    assert prepare(5)[0] == [2]
    data.add_(2)
    assert prepare(5)[0] == cold
    assert prepare(5, panel=data.clone())[0] == cold
    assert prepare(5)[0] == cold
    assert prepare(5, module=b"other")[0] == cold
    resident.close()
    assert resident.factors is None and resident.state is None


@pytest.mark.parametrize("rows", [1, 2, 4, 32])
def test_optional_order_never_changes_a_memory_limited_reduction_width(rows):
    from types import SimpleNamespace

    from sandevistan import _remote_program as remote

    worker = SimpleNamespace(sm=86, total=8 << 30)
    resident = remote.ResidentPrograms(worker, {})
    program = remote.Program(resident)
    program.array(16, fixed=True)
    program.array(12)
    # Sorting uses 24 fixed bytes and saves eight bytes of warmup per
    # combination. The more expensive layout changes at three rows.
    program.return_order = remote.ReturnOrder(0, 24, 8)
    room = max(64 + 48 * rows, 40 + 56 * rows)
    worker.free = remote.memory_reserve(worker.total) + room
    resident.module(b"test")
    assert resident.fits(program, rows) and resident.pending
    worker.free -= 1
    assert not resident.fits(program, rows) and not resident.pending


def test_reused_wide_allocation_still_limits_merged_rows_and_checks_the_suffix():
    from types import SimpleNamespace

    from sandevistan._remote_batch import ScoreGroups
    from sandevistan._remote_cuda import Buffer
    from sandevistan._remote_program import BATCH, Program, _Launch

    class Queue:
        def __init__(self):
            self.stats = {}
            self.resident = SimpleNamespace(state=None, can_chain=lambda *_: True, prepare=lambda *a, **k: None)

        def prepare(self, program, limit):
            return ()

        def submit(self, program, ids, inputs, outputs):
            yield ids, program._launches

    factor = Buffer(0, 40, np.dtype("f"))
    weight = Buffer(1, 8, np.dtype("d"))
    groups = ScoreGroups(Queue())
    replies = []
    for j in range(12):
        program = Program(None)
        program.capacity = 32
        program.score_factor = factor
        program.score_count = 1
        program._launches = [_Launch(0, (1, int, 1), (weight, factor, BATCH, j)),
                             _Launch(1, (1, int, 1), (factor, int(j >= 10)))]
        ids = [2 * j, 2 * j + 1]
        replies.extend(groups.add(program, ids, {weight: ids}, {}))
    replies.extend(groups.finish())
    assert [len(ids) for ids, _ in replies] == [16, 4, 4]
    assert [j for ids, _ in replies for j in ids] == list(range(24))
    for ids, kernels in replies:
        assert ids.reduction_rows == 2 and len(kernels) == len(ids) // 2 + 1
        assert kernels[-1].args == (factor, int(ids[0] >= 20))
        for i, op in enumerate(kernels[:-1]):
            assert op.grid == (1, 2, 1) and op.args[2:] == (2, ids[0] // 2 + i)
            assert [b.offset for b in op.args[:2]] == [i * 16, i * 80]
