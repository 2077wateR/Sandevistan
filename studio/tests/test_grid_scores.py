"""The streamed scorer can combine independent grids but cannot reorder calculations within them."""

import pytest
import torch

from studio import engine, grid_scores
from studio.templates import default_config


def _run(config):
    n = len(engine.validate(config).combos)
    packets = {}
    sent = {}
    active = None

    def pull(window):
        nonlocal active
        if active is not None:
            assert sum(map(len, packets[active])) == sent[active]
        active = window
        first = sent.get(window, 0)
        sent[window] = min(n, first + 32)
        return list(range(first, sent[window]))

    def emit(**ev):
        if "window" in ev:
            packets[ev["window"]] = []
        else:
            packets[active].append(ev["batch"])

    result = engine.evaluate(config, 0, shard=[0, 1], pull=pull, emit=emit)
    assert result["completed"] == n * len(packets)
    return list(packets.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("mode,weights", [("long_short", 2), ("top_k", 3), ("top_k", 4), ("long_short", 1)])
def test_grid_bundle_matches_independent_windows(monkeypatch, mode, weights):
    cfg = default_config("demo") | {
        "code": "score = weight * pct_change(close, look)",
        "axes": [{"name": "look", "values": list(range(1, 20))},
                 {"name": "weight", "values": list(range(1, weights + 1))}],
        "mode": mode, "lag": 1, "rebalance": 3,
        "start": "2024-02-20", "end": "2024-04-26",
        "extraRanges": [{"start": "2025-02-17", "end": "2025-04-28"}],
    }
    actual = _run(cfg)
    # Three weights straddle the 32-row claim. Compare to exactly the same
    # original reduction sizes, including the singleton starting claim two.
    monkeypatch.setattr(grid_scores, "_capacity", lambda *a: 0)
    original = _run(cfg)
    ref = engine.evaluate(cfg, 0)
    for packet, raw, expected in zip(actual, original, [ref] + ref["extraResults"], strict=True):
        assert len(packet[0]) == weights
        assert weights < max(map(len, packet)) <= 16
        rows = [row for batch in packet for row in batch]
        assert rows == [row for batch in raw for row in batch]
        if 32 % weights == 0:
            assert rows == expected["rows"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("failure", ["oom", "chunk", "budget"])
def test_failed_bundle_replays_only_unreported_ids(monkeypatch, failure):
    cfg = default_config("demo") | {
        "code": "score = pct_change(close, look)",
        "axes": [{"name": "look", "values": list(range(1, 23))}],
        "end": "2024-02-26",
    }
    ref = engine.evaluate(cfg, 0)
    original = grid_scores.rt._grid_search
    counter = 0

    def fail(*args, **kw):
        nonlocal counter
        if kw.get("defer_scores"):
            counter += 1
            if counter == 3:
                if failure == "chunk":
                    return None
                raise torch.OutOfMemoryError("simulated")
        return original(*args, **kw)

    if failure == "budget":
        monkeypatch.setattr(grid_scores, "_capacity", lambda *a: 0)
    monkeypatch.setattr(grid_scores.rt, "_grid_search", fail)
    batches, = _run(cfg)
    assert [row for batch in batches for row in batch] == ref["rows"]
    assert counter == (0 if failure == "budget" else 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("algorithm", ["auto", "bitonic"])
def test_orders_follow_return_version_and_skip_warmup_in_full_vectors(monkeypatch, algorithm):
    import sandevistan as sdv
    from sandevistan import _shared_rank as shared

    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", algorithm)
    returns = torch.randn((79, 111), generator=torch.Generator(device="cuda").manual_seed(97), device="cuda")
    mask = torch.ones_like(returns, dtype=torch.bool)
    start = 20
    cfg = sdv.PortfolioConfig(mode="top_k", top_k=5)
    metrics = ("ic", "rank_ic", "top_k")
    ids = list(range(32))
    params = {"weight": list(range(1, 33))}
    expr = sdv.Expr("input", attrs={"tensor": returns.clone()}) * sdv.param("weight")
    scores = grid_scores.WindowScores(returns, mask, start, cfg, None)
    calls = []
    original = grid_scores.WideRanks.prepare
    shared_available = shared._local_kernel(returns.double().unsqueeze(0), "return_order64") is not None

    def record(labels):
        calls.append(labels.shape)
        return original(labels)

    monkeypatch.setattr(grid_scores.WideRanks, "prepare", staticmethod(record))
    for i in range(3):
        if i == 2:
            returns.neg_()
        res = scores.run([(expr, ids, params)], metrics)
        assert isinstance(scores.order, grid_scores.WideRanks) is shared_available
        assert res.daily_ic[:, :start].isnan().all() and res.daily_rank_ic[:, :start].isnan().all()
        assert torch.allclose(res.daily_rank_ic[:, start:], torch.full_like(res.daily_rank_ic[:, start:],
                                                                           -1. if i == 2 else 1.))
    assert calls == [(59, 111), (59, 111)]
