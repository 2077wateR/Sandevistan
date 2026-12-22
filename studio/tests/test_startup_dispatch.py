"""Multi-GPU startup and tail behavior on the real Studio queues and store."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest

from studio import engine, jobs, market, parallel, streaming
from studio.templates import default_config
from studio.tests.test_streaming import UID, calendar, config, row


@contextmanager
def pipeline(tmp_path, monkeypatch, mode="auto", size=4096, *, synced=True, cfg=None, event=None):
    now = [10.]
    monkeypatch.setattr(streaming, "time", SimpleNamespace(monotonic=lambda: now[0]))
    cfg = cfg or config(size)
    package = {"ordinal": 0}
    if synced:
        package["marketVersion"] = "a" * 64
    targets = [(None, {"config": cfg}), ({"name": "remote"}, {"config": cfg, "package": package})]
    job = {"id": UID, "resuming": False, "state": "running", "scheduling": {"mode": mode},
           "devices": [{"done": 0, "total": 0, "ordinal": 0, "node": n} for n in (None, "remote")]}
    combos = engine.validate(cfg, stream=True).combos
    with closing(jobs.Scheduler()) as scheduler, closing(streaming.Pipeline(
        tmp_path / f"{uuid4().hex}.sqlite", scheduler, job, targets, combos,
    )) as queue:
        for rank in (0, 1):
            queue.receive(rank, event or calendar())
        yield queue, now


def send(queue, rank, ids):
    for pos in range(0, len(ids), 32):
        assert queue.begin_batch(rank)
        queue.receive(rank, {"batch": [row(i) for i in ids[pos:pos + 32]]})
    queue.flush(rank)


def test_native_write_ahead_is_bounded_and_only_counts_durable_rows(tmp_path, monkeypatch):
    release, blocked = Event(), Event()
    with pipeline(tmp_path, monkeypatch) as (queue, _):
        ids = queue.claim(1, 0)
        depth = queue.write_depth[1]
        assert queue.write_depth[0] == 1 and depth == 8 and len(ids) > depth
        write, wait_write = queue._write, queue._wait_write

        def delayed(rank, w, rows):
            assert release.wait(5)
            write(rank, w, rows)

        def waiting(writes):
            blocked.set()
            wait_write(writes)

        def receive(i):
            assert queue.begin_batch(1)
            queue.receive(1, {"batch": [row(i)]})

        monkeypatch.setattr(queue, "_write", delayed)
        monkeypatch.setattr(queue, "_wait_write", waiting)
        with ThreadPoolExecutor(max_workers=1) as receiver:
            try:
                for i in ids[:depth]:
                    receive(i)
                assert len(queue.pending[1]) == depth and queue.job["done"] == 0
                incoming = receiver.submit(receive, ids[depth])
                assert blocked.wait(3) and not incoming.done()
            finally:
                release.set()
            incoming.result(timeout=5)
        queue.flush(1)
        assert queue.job["done"] == depth + 1
        assert queue.inflight[1] == set(ids[depth + 1:])


@pytest.mark.parametrize("mode", ["auto", "guided"])
@pytest.mark.parametrize("size", [1024, 4096])
def test_large_replica_preloads_while_first_packet_is_still_outstanding(tmp_path, monkeypatch, mode, size):
    with pipeline(tmp_path, monkeypatch, mode, size) as (queue, now):
        cold = queue.claim(1, 0)
        assert 16 <= len(cold) <= 32
        queue.package_ready(1, .025)
        reserved = queue.guided.reserved
        ahead = queue.prefetch(1, 0)
        assert 32 <= len(ahead) <= 64 and not set(cold) & set(ahead)
        assert not queue.guided.samples[1] and queue.guided.inflight[1][0] == len(cold)
        assert queue.guided.reserved == reserved and queue.guided.remaining >= reserved
        local = queue.claim(0, 0)
        assert 16 <= len(local) <= 32
        assert queue.job["done"] == 0 and queue.job["devices"][1]["total"] == len(cold) + len(ahead)
        with pytest.raises(ValueError, match="预取"):
            queue.prefetch(1, 0)
        now[0] += .75
        send(queue, 1, cold)
        assert queue.guided.samples[1] == 1 and queue.guided.probe_seconds[1] == .75
        assert queue.inflight[1] == set(ahead)
        third = queue.prefetch(1, 0)
        assert 32 <= len(third) <= 64
        now[0] += .25
        send(queue, 1, ahead)
        assert queue.guided.rates[1] == pytest.approx(len(ahead) / .25)
        queue.job["pausing"] = True
        assert not queue.prefetch(1, 0)
        send(queue, 1, third)
        send(queue, 0, local)
        assert queue.claim(1, 0) is None
        assert queue.claim(0, 0) is None
        saved = cold + ahead + third + local
        assert queue.job["done"] == len(saved)
        assert list(queue.store.missing(0, range(size))) == sorted(set(range(size)) - set(saved))


@pytest.mark.parametrize("mode", ["auto", "guided"])
def test_small_stream_still_reserves_the_remote_probe(tmp_path, monkeypatch, mode):
    with pipeline(tmp_path, monkeypatch, mode, size=64) as (queue, _):
        local = queue.claim(0, 0)
        remote = queue.claim(1, 0)
        assert len(local) == len(remote) == 8
        queue.package_ready(1, .2)
        assert not queue.prefetch(1, 0)
        assert queue.guided.remaining + 16 == 64


@pytest.mark.parametrize("mode, expected", [("auto", 2), ("guided", 8)])
def test_large_static_upload_keeps_small_probes_without_a_replica(tmp_path, monkeypatch, mode, expected):
    cfg = default_config("demo") | {
        "start": "2024-01-02", "end": "2025-12-31",
        "axes": [{"name": name, "values": list(range(1, 51))} for name in ("window", "period")]
                + [{"name": "weight", "values": [.2, .4]}],
    }
    dates = [str(d) for d in market.DEMO_DATES if "2024-01-02" < str(d) < "2025-12-30"]
    event = calendar()
    event["dates"] = dates
    event["source"]["count"] = 5718
    event["benchmark"] = dict.fromkeys(event["benchmark"], [0.] * len(dates))
    with pipeline(tmp_path, monkeypatch, mode, synced=False, cfg=cfg, event=event) as (queue, _):
        assert len(queue.claim(1, 0)) == expected
        queue.package_ready(1, .03)
        assert queue.prefetch(1, 0) == []
        assert len(queue.claim(0, 0)) == 32


@pytest.mark.parametrize("adaptive", [True, False])
def test_streaming_local_claims_follow_time_and_keep_the_32_row_contract(adaptive):
    def claim_after_two(rate):
        q = parallel.Guided(8000, 1, 2, pending=[8000], adaptive=adaptive)
        q.claim(0, 0, 0.)
        second = q.claim(0, 0, 1.)
        return len(q.claim(0, 0, 1. + len(second) / rate))

    assert claim_after_two(20) == 10
    assert claim_after_two(40) == 20
    assert claim_after_two(500) == 32


@pytest.mark.parametrize("adaptive", [True, False])
def test_taper_is_once_per_run_but_packets_cannot_cross_a_window(adaptive):
    def offered(remaining):
        q = parallel.Guided(4000, 2, 2, pending=[4000, 4000], adaptive=adaptive)
        q.rates = [200., 200.]
        q.samples = [8, 8]
        q.refill[1] = .05
        q.inflight[1] = (64, 0.)
        q.probes[1] = 32
        q.reserved = 0
        q.left = remaining.copy()
        q.remaining = sum(q.left)
        extra = q.reserve_next(1, 0)
        assert q.left == [remaining[0] - extra, remaining[1]] and q.remaining == sum(q.left)
        return extra

    full_packet = offered([1500, 4000])
    assert full_packet == 170
    assert 0 < offered([1500, 0]) < full_packet
    assert offered([400, 0]) == offered([30, 4000]) == 0
    assert 0 < offered([50, 4000]) <= 25


@pytest.mark.parametrize("group", [1, 3, 8, 9, 15, 16, 17, 25, 32])
def test_startup_preserves_vector_boundaries_after_a_short_peer_probe(group):
    width = 960 - 960 % group
    q = parallel.Guided(width, 1, 2, pending=[width], group=group)
    local = q.claim(0, 0, 0.)
    q.prime(1, 0)
    first = q.claim(1, 0, 0., bulk=True)
    ahead = q.reserve_next(1, 0)
    assert 16 <= len(first) <= 32 and 32 <= ahead <= 64
    assert (len(local) + len(first) + ahead) % group == 0
    assert not q.reserved and q.remaining + len(local) + len(first) + ahead == width


@pytest.mark.parametrize(("width", "expected"), [(4096, 64), (20000, 256)])
def test_startup_lookahead_uses_spare_grid_capacity(width, expected):
    q = parallel.Guided(width, 1, 3, pending=[width], adaptive=True, group=16)
    for rank in range(3):
        q.prime(rank, 0)
    assert len(q.claim(1, 0, 1., bulk=True)) == 32
    assert q.reserve_next(1, 0) == expected
    assert len(q.claim(2, 0, 1., bulk=True)) == 32
    assert q.reserve_next(2, 0) == expected
    assert len(q.claim(0, 0, 1., bulk=False)) == 32
    assert q.remaining == width - 3 * 32 - 2 * expected


def test_smart_tail_includes_prefetched_work_on_an_otherwise_idle_faster_peer():
    def claim(ahead):
        q = parallel.Guided(256, 1, 2, pending=[256], adaptive=True)
        q.reserved = 0
        q.rates = [100., 10.]
        q.samples = [2, 2]
        q.left = [2]
        q.remaining = 2
        # This peer is still within its estimated 100 ms service time.
        q.inflight[0] = (10, .96)
        return q.claim(1, 0, 1., ahead=[ahead, None])

    assert not claim(None)
    assert claim(set(range(32)))


@pytest.mark.parametrize("bad", [-1, True, "0.1", float("inf"), float("nan")])
def test_invalid_link_measurements_cannot_change_reservations(tmp_path, monkeypatch, bad):
    with pipeline(tmp_path, monkeypatch) as (queue, _):
        ids = queue.claim(1, 0)
        with pytest.raises(ValueError):
            queue.package_ready(1, bad)
        assert queue.inflight[1] == set(ids) and not queue.guided.samples[1]


@pytest.mark.parametrize("mode", ["auto", "guided"])
def test_refill_delay_changes_packet_budget_and_tapers_at_the_end(tmp_path, monkeypatch, mode):
    def offer(remaining, link, gap):
        with pipeline(tmp_path, monkeypatch, mode) as (queue, now):
            cold = queue.claim(1, 0)
            queue.package_ready(1, link)
            second = queue.prefetch(1, 0)
            now[0] += .3
            send(queue, 1, cold)
            assert queue.prefetch(1, 0)
            now[0] += gap
            send(queue, 1, second[:16])
            now[0] += .5 - gap
            send(queue, 1, second[16:])
            q = queue.guided
            assert q.rates[1] == pytest.approx(len(second) / .5)
            q.remaining = q.left[0] = remaining
            count = q.reserve_next(1, 0)
            assert q.remaining == q.left[0] == remaining - count
            return count

    fast = offer(3800, .005, .01)
    assert fast < offer(3800, .2, .01) <= parallel.REMOTE_CLAIM
    assert fast < offer(3800, .005, .35) <= parallel.REMOTE_CLAIM
    assert 0 < offer(1500, .005, .01) < fast
    assert 0 < offer(650, .005, .01) < fast
    assert offer(30, .005, .01) == 0


def test_steady_rate_weights_completed_work_not_short_reply_bursts():
    queue = parallel.Guided(2048, 1, 2, pending=[2048], adaptive=True)
    for size, duration in [(8, 2.), (100, 1.), (1, .0001)]:
        queue.inflight[1] = (size, 0.)
        queue.measure(1, duration)
    assert 100 < queue.rates[1] < 102
    assert queue.probe_seconds[1] == 2.


@pytest.mark.parametrize("completed", [0, 1])
def test_startup_stall_hands_off_both_outstanding_packets(tmp_path, monkeypatch, completed):
    with pipeline(tmp_path, monkeypatch, size=1024) as (queue, now):
        stops = []
        monkeypatch.setattr(queue.scheduler, "_retire_probe", lambda rank: stops.append(rank) or True)
        local = queue.claim(0, 0)
        remote = queue.claim(1, 0)
        queue.package_ready(1, .025)
        ahead = queue.prefetch(1, 0)
        assert ahead
        if completed:
            now[0] += .125
            send(queue, 1, remote)
            remote = ahead
            ahead = queue.prefetch(1, 0)
            assert ahead
        while local:
            now[0] += .04
            send(queue, 0, local)
            if not queue.guided.remaining:
                break
            local = queue.claim(0, 0)
        now[0] += 40.
        adopted = []
        while batch := queue.claim(0, 0):
            adopted.extend(batch)
            send(queue, 0, batch)
        assert stops == [1] and adopted == remote + ahead
        assert queue.job["done"] == 1024 and not queue.begin_batch(1)
        assert queue.job["scheduling"]["reclaimed"] == len(adopted)
        assert queue.store.counts == [1024]


def test_drain_counts_rows_in_transit_and_keeps_a_packet_free_for_peers():
    def offer(left, outstanding):
        q = parallel.Guided(4000, 1, 2, pending=[4000], adaptive=True)
        q.rates = [200., 200.]
        q.samples = [8, 8]
        q.refill[1] = .02
        q.inflight[1] = (100, 0.)
        q.probes[1] = 32
        q.reserved = 0
        q.remaining = q.left[0] = left
        return q.reserve_next(1, 0, outstanding=outstanding)

    assert offer(300, 100) == 0
    assert 0 < offer(300, 120) <= 150
    assert 0 < offer(80, 1200) <= 40
    assert offer(30, 1200) == 0


def test_native_lookahead_can_fill_512_combinations():
    q = parallel.Guided(20000, 1, 3, pending=[20000], adaptive=True, group=2)
    q.rates = [140., 810., 775.]
    q.samples = [8, 8, 8]
    q.inflight[1] = (512, 0.)
    q.refill[1] = .12
    q.reserved = 0
    assert q.reserve_next(1, 0, outstanding=512) == 512
    assert q.inflight[1] == (512, 0.) and q.remaining == 20000 - 512


def test_smart_last_claim_accounts_for_a_busy_peer():
    def claim(busy):
        q = parallel.Guided(4096, 1, 2, pending=[4096], adaptive=True)
        q.prime(1, 0)
        q.rates = [120., 60.]
        q.samples = [8, 8]
        q.reserved = 0
        q.inflight[0] = (60, 1.) if busy else None
        q.remaining = q.left[0] = 45
        return len(q.claim(1, 0, 1.))

    assert claim(False) == 15
    assert claim(True) == 30


def test_idle_gpu_does_not_wait_for_an_overdue_fast_peer_to_take_the_last_pair():
    q = parallel.Guided(4000, 1, 2, pending=[4000], adaptive=True, group=2)
    q.prime(1, 0)
    q.samples = [30, 98]
    q.rates = [576., 379.]
    q.reserved = 0
    q.remaining = q.left[0] = 2
    q.inflight[0] = (256, 9.9)
    ids = q.claim(1, 0, 13.85, ahead=[None, None])
    assert ids == [3998, 3999] and not q.skipped[1]
    assert q.inflight[0] == (256, 9.9) and q.remaining == 0


@pytest.mark.parametrize("adaptive", [True, False])
def test_new_large_window_does_not_start_with_the_previous_256_row_packet(adaptive):
    q = parallel.Guided(8000, 2, 2, pending=[0, 8000], adaptive=adaptive)
    q.rates = [200., 600.]
    q.samples = [80, 30]
    q.refill[1] = .01
    q.reserved = 0
    assert not q.claim(1, 0, 0., bulk=True)
    q.prime(1, 1)
    assert not q.reserved
    first = q.claim(1, 1, 0., bulk=True)
    ahead = q.reserve_next(1, 1, outstanding=len(first))
    assert 16 <= len(first) <= 32 and 32 <= ahead <= 64
    assert q.samples[1] == 30 and q.left == [0, 8000 - len(first) - ahead]
