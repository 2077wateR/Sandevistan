"""Demand-driven Studio scheduling. No network or CUDA required."""

import random

import pytest

from studio import parallel


def test_first_batch_is_reserved_and_next_batch_tracks_speed():
    queue = parallel.Guided(128, 1, 3)
    first = queue.claim(0, 0, 0.0)
    assert len(queue.claim(1, 0, 0.0)) == len(first)
    fast = queue.claim(0, 0, 0.1)
    slow = queue.claim(1, 0, 0.9)
    assert len(fast) > len(slow) > 0
    while queue.claim(0, 0, 1.0):
        pass
    # Even a GPU which was still connecting gets a probe, without slowing
    # down the first GPU or reserving an entire third of the grid.
    last = queue.claim(2, 0, 2.0)
    assert len(last) == len(first)
    assert not queue.claim(2, 0, 3.0)
    assert not queue.claim(1, 0, 3.0)
    assert len(queue.assigned[0][0]) > len(queue.assigned[1][0]) > len(last)
    assert sorted(i for lane in queue.assigned for i in lane[0]) == list(range(128))


def test_claims_cover_every_window_without_idle_ranks_or_duplicate_work():
    rng = random.Random(12)
    for width in (1, 2, 7, 31, 32, 93, 256):
        for periods in (1, 2, 7, 32):
            for size in (2, 3, 8, 33):
                if width * periods < size:
                    continue
                queue = parallel.Guided(width, periods, size)
                active = {i: 0 for i in range(size)}
                t = 0.
                while active:
                    rank = rng.choice(list(active))
                    t += rng.random()
                    batch = queue.claim(rank, active[rank], t)
                    assert len(batch) <= 32
                    if not batch:
                        active[rank] += 1
                        if active[rank] == periods:
                            del active[rank]
                assert all(any(lane) for lane in queue.assigned)
                for j in range(periods):
                    assert sorted(i for lane in queue.assigned for i in lane[j]) == list(range(width))


def test_claims_reject_skipped_repeated_or_unknown_windows():
    queue = parallel.Guided(1, 2, 2)
    for rank in (-1, 2, False):
        with pytest.raises(ValueError, match="分配"):
            queue.claim(rank, 0, 0.)
    for period in (1, None, -1, 0.0, False):
        with pytest.raises(ValueError, match="分配"):
            queue.claim(0, period, 0.)
    assert queue.claim(0, 0, 0.) == [0]
    assert not queue.claim(0, 0, 1.)
    with pytest.raises(ValueError, match="分配"):
        queue.claim(0, 0, 2.)
    assert not queue.claim(0, 1, 2.)
    with pytest.raises(ValueError, match="分配"):
        queue.claim(0, 2, 3.)


def test_guided_worker_validates_shard_before_loading_cuda():
    from studio import engine
    from studio.templates import default_config

    cfg = default_config("demo")
    for shard in (None, [1, 1], [-1, 2], [True, 2], [0, 13]):
        with pytest.raises(ValueError, match="分配"):
            engine.evaluate(cfg, 0, shard=shard, pull=lambda _: [])
    with pytest.raises(ValueError, match="分配"):
        engine.evaluate(cfg, 0, shard=[0, 2], pull=lambda _: [], allocation=[[6, 6]])


def test_measured_tail_stops_only_in_smart_mode():
    for smart in (False, True):
        q = parallel.Guided(64, 1, 2, pending=[64], adaptive=smart)
        assert len(q.claim(0, 0, 0)) == len(q.claim(1, 0, 0)) == 8
        fast = q.claim(0, 0, .05)
        assert fast
        slow = q.claim(1, 0, 4)
        assert bool(slow) is not smart
        assert q.skipped[1] is smart
        assert q.samples[1] == 1
        assert q.rates[1] == 2
        assert sum(map(len, [fast, slow])) + q.remaining + 16 == 64


def test_adaptive_rate_excludes_initial_startup_and_tracks_new_conditions():
    q = parallel.Guided(20000, 1, 4, pending=[20000], adaptive=True)
    for rank in range(4):
        assert len(q.claim(rank, 0, 0)) == 8
    assert len(q.claim(0, 0, .1)) == 32
    second = q.claim(1, 0, 2.)
    assert 0 < len(second) < 32
    assert q.probe_seconds[1] == 2.
    q.claim(1, 0, 2. + len(second) / 50)
    assert q.rates[1] == pytest.approx(50.)
    q.claim(1, 0, 24)
    assert 0 < q.rates[1] < 50


def test_smart_sparse_queue_never_strands_work():
    rng = random.Random(41)
    for _ in range(250):
        width, periods = rng.randint(1, 120), rng.randint(1, 10)
        size = rng.randint(1, min(width * periods, 8))
        pending = [rng.randrange(width + 1) for _ in range(periods)]
        q = parallel.Guided(width, periods, size, pending=pending, adaptive=True)
        counts = [0] * size
        active = dict.fromkeys(range(size), 0)
        now = 0.
        while active:
            rank = rng.choice(list(active))
            now += rng.random() ** 4
            chunk = q.claim(rank, active[rank], now)
            counts[rank] += len(chunk)
            if not chunk:
                active[rank] += 1
                if active[rank] == periods:
                    del active[rank]
        assert sum(counts) == sum(pending) and q.remaining == 0
        assert sum(c > 0 for c in counts) == min(size, sum(pending))


def test_smart_tail_uses_idle_gpu_when_faster_peer_is_busy():
    q = parallel.Guided(256, 1, 2, pending=[256], adaptive=True)
    q.claim(0, 0, 0)
    q.claim(1, 0, 0)
    assert len(q.claim(0, 0, .08)) == 32
    assert q.claim(1, 0, .4)
    # Bring both workers to a real two-combination tail without changing
    # their measured speeds. The fast peer is still working on 32 rows.
    q.left[0] = q.remaining = 2
    q.inflight = [(32, 1.), (2, .9)]
    assert q.claim(1, 0, 1.) and not q.skipped[1]


def test_smart_slow_link_has_a_steady_batch_after_the_cold_probe():
    q = parallel.Guided(20000, 1, 2, pending=[20000], adaptive=True)
    for rank in range(2):
        q.claim(rank, 0, 0)
    assert len(q.claim(0, 0, .02)) == 32
    assert len(q.claim(1, 0, 2)) == 8


def test_batches_keep_adjacent_weights_together_without_omitting_probes():
    for adaptive in (True, False):
        for group in (2, 3, 5, 7, 8):
            q = parallel.Guided(420 * group, 1, 4, pending=[420 * group], adaptive=adaptive, group=group)
            assert q.probe % group == 0 and 1 <= q.probe <= 8
            active = set(range(4))
            now = 0.
            seen = []
            while active:
                for rank in list(active):
                    now += (rank + 1) * .012
                    claim = q.claim(rank, 0, now)
                    assert len(claim) % group == 0
                    seen.extend(claim)
                    if not claim:
                        active.remove(rank)
            assert seen == list(range(420 * group))
