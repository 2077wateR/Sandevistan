"""Check FP64 grid optimizations against the original unfused execution paths."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch

import sandevistan as sdv
from sandevistan import _shared_rank as shared
from sandevistan import runtime as rt
from sandevistan._fixed_ranks import FixedRanks
from sandevistan._grid_tiles import FactorTiles, day_blocks
from sandevistan.backtest import _rank_tile, _wide_masked_tile
from studio import grid_scores, remote_package
from studio.tests import test_market_sync as sync

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
fixture = sync.fixture


def _exact(x, y):
    assert x.dtype == y.dtype == torch.float64
    assert torch.equal(x.isnan(), y.isnan())
    finite = ~x.isnan()
    assert torch.equal(x[finite].view(torch.int64), y[finite].view(torch.int64))


def _dense(expr, params):
    plan, config, prepared = rt._grid_plan(expr, None, storage_dtype=torch.float64)
    batch, bindings, _ = rt._parameter_vectors(plan, params, prepared[1], config)
    launch = partial(rt._execute_stage, params=bindings, batch=batch, storage_dtype=torch.float64)
    return rt._execute_plan(plan, config, launch, prepared=prepared, storage_dtype=torch.float64)


def _stream(expr, params, cache=None):
    tiles = FactorTiles.prepare(expr, params, fixed_ranks=cache)
    return torch.cat([tiles.block(a, b) for a, b in day_blocks(tiles.days, 11)], dim=1)


@cuda
@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("width", [4097, 5951, 6145, 8192])
def test_stable_fp64_sort_keeps_low_bits_and_signed_zero(monkeypatch, descending, width):
    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "auto")
    gen = torch.Generator(device="cuda").manual_seed(616)
    scores = torch.randint(-7, 8, (2, 7, width), generator=gen, device="cuda").double()
    scores[0, 0] = float("nan")
    scores[:, 1] = 1.
    scores[:, 2:, :10] = scores.new_tensor([
        float("inf"), 1.0 + 2**-52, 1., 1. - 2**-53, -0., 0., -0., -float("inf"), float("nan"), 1.,
    ])
    values, ids = shared.sorted_scores(scores, descending)
    # CUDA groups non-finite scores at the end. The wide Torch path keeps
    # its own ordering of infinities and NaNs. Compare each finite subsequence.
    fill = -float("inf") if descending else float("inf")
    valid = scores.isfinite()
    ref = scores.masked_fill(~valid, fill).argsort(dim=-1, descending=descending, stable=True)
    expected_finite = valid.gather(-1, ref)
    actual_finite = valid.gather(-1, ids.long())
    assert torch.equal(values.isfinite(), actual_finite)
    assert torch.equal(actual_finite.sum(dim=-1), expected_finite.sum(dim=-1))
    assert torch.equal(ids[actual_finite].long(), ref[expected_finite])
    _exact(values[actual_finite], scores.gather(-1, ref)[expected_finite])
    narrow = scores[..., ::2]
    actual = shared.sorted_scores(narrow, descending)
    expected = narrow.contiguous().sort(dim=-1, descending=descending, stable=True)
    assert torch.equal(actual[1], expected.indices)
    _exact(actual[0], expected.values)


@cuda
def test_fixed_windows_are_versioned_and_bounded(monkeypatch):
    gen = torch.Generator(device="cuda").manual_seed(911)
    x = torch.randn(113, 127, dtype=torch.float64, generator=gen, device="cuda")
    cache = FixedRanks()
    params = {"combination": [0]}

    def evaluate(period):
        rank = sdv.cs_rank(sdv.rolling_mean(x, period), ties="average")
        expr = sdv.delay(sdv.rolling_corr(rank, x, 9) + sdv.rolling_std(x, 7), 1)
        _exact(_stream(expr, params, cache)[0], _dense(expr, params))

    evaluate(5)
    assert cache.entries
    hits = cache.hits
    evaluate(5)
    assert cache.hits > hits
    evaluate(11)
    x[:, 0] *= -2.
    hits = cache.hits
    evaluate(5)
    assert cache.hits == hits
    monkeypatch.setattr(rt, "_device_room", lambda *_: 0)
    evaluate(5)
    assert not cache.entries


@cuda
@pytest.mark.parametrize("window", [1, 7, 32, 47, 195])
@pytest.mark.parametrize("dynamic", [False, True])
def test_decay_carries_compensation_through_partial_blocks(window, dynamic):
    gen = torch.Generator(device="cuda").manual_seed(322)
    x = torch.randn(169, 81, device="cuda", dtype=torch.float64, generator=gen)
    x[2::11, 3:6] *= 2**42
    x[1::12, 3:6] *= 2**-42
    x[46, 0] = float("nan")
    x[80, 2] = float("inf")
    expr = sdv.decay_linear(x + sdv.param("offset") if dynamic else x, window)
    params = {"offset": [-.5, .75]} if dynamic else {"combination": [0]}
    actual = _stream(expr, params)
    expected = _dense(expr, params)
    _exact(actual if dynamic else actual[0], expected)


@cuda
def test_scale_retains_sub_float32_distinctions():
    x = torch.tensor([[1., 1. + 2**-40, 0.], [0., 0., 0.]], device="cuda", dtype=torch.float64)
    scaled = _dense(sdv.cs_scale(x), {"combination": [0]})
    assert scaled.dtype == torch.float64
    assert scaled[0, 1] > scaled[0, 0]
    assert scaled[1].isnan().all()


@cuda
@pytest.mark.parametrize("op", ["rolling_sum", "rolling_mean", "rolling_std", "rolling_corr", "rolling_cov", "ts_rank",
                                 "ts_argmin", "ts_argmax", "rolling_min", "rolling_max"])
def test_window_prefix_is_exact_across_gaps_reversal_and_changed_panels(op):
    gen = torch.Generator(device="cuda").manual_seed(132)
    x, y = torch.randn(2, 113, 73, dtype=torch.float64, device="cuda", generator=gen)
    x[4:6, ::7] *= 2**34
    y[9:24, 2] += 2**30
    x[13, 7] = torch.nan
    x[30, 8], x[50, 8] = torch.inf, -torch.inf
    y[58, ::5] = torch.nan
    cache = FixedRanks()
    params = {"combination": [0]}
    for i, period in enumerate([7, 8, 12, 51, 51, 13, 17, 18, 63]):
        if i == 7:
            x[::5, 0] += 1
        args = [x, y] if op in ("rolling_corr", "rolling_cov") else [x]
        expr = sdv.delay(getattr(sdv, op)(*args, period) / period, 1)
        _exact(_stream(expr, params, cache)[0], _dense(expr, params))
    assert cache.prefixes.hits == 5
    cache.clear()
    assert cache.prefixes.bytes == 0


@cuda
@pytest.mark.parametrize("mode", ["top_k", "long_short"])
@pytest.mark.parametrize("period", [1, 2, 5, 33, 100])
def test_split_portfolio_keeps_exact_masked_reductions(mode, period):
    gen = torch.Generator(device="cuda").manual_seed(713)
    n, days, batch = 4101, 73, 3
    fwd = torch.randn(days, n, device="cuda", dtype=torch.float64, generator=gen) * .012
    fwd[10, ::23] = float("nan")
    mask = torch.rand(days, n, device="cuda", generator=gen) > .25
    mask[5] = False
    mask[2:42, ::7] = False
    scores = torch.randint(-4, 5, (batch, days, n), device="cuda", generator=gen).double()
    scores[:, 4:8, ::13] = float("nan")
    config = sdv.PortfolioConfig(mode=mode, rebalance_every=period)
    a, b = (grid_scores._Portfolio(fwd, mask, config, batch) for _ in range(2))
    for first, stop in day_blocks(days, 0):
        day = first + (-first % a.period)
        if day >= stop:
            continue
        _, counts, ranks = _rank_tile(scores[:, day:stop:a.period], mask[day:stop:a.period], mode == "top_k")
        a.apply(first, counts, ranks)
        _wide_masked_tile(ranks, counts, fwd, mask, b.state, b.gross, b.turnover, day, b.period, config, b.parameters)
    _exact(a.state, b.state)
    _exact(a.gross, b.gross)
    _exact(a.turnover, b.turnover)


def test_date_expansion_checks_capacity_before_upload(monkeypatch):
    from sandevistan import _remote_plan, _remote_tiles

    worker = SimpleNamespace(supports_pipeline=True)
    plan = SimpleNamespace(param_slots=())
    resident = SimpleNamespace(worker=worker, order_slots=0)
    checks = []
    monkeypatch.setattr(rt, "_grid_plan", lambda *a, **kw: (plan, None, ((741, 5951),)))
    monkeypatch.setattr(_remote_plan, "split_plan", lambda *a, **kw: ([], {}))
    monkeypatch.setattr(_remote_tiles, "build_tiled_program", lambda *a, **kw: (kw["day_block"], {}, ()))

    def fits(block, count=1):
        checks.append((block, count))
        return block <= 121

    resident.fits = fits
    args = resident, None, [0], {}, None, ("ic",), 257, sdv.PortfolioConfig()
    (built, _, _), = remote_package._programs(*args)
    assert built[0] == 121
    assert checks[:3] == [(484, 16), (242, 16), (121, 16)]
    checks.clear()
    worker.supports_pipeline = False
    (built, _, _), = remote_package._programs(*args)
    assert built[0] == 32
    assert checks == [(32, 1)]


@sync.NATIVE
def test_fixed_rolling_grid_stays_on_native_worker(fixture, monkeypatch):
    from sandevistan._remote_cuda import _Channel
    from sandevistan._remote_program import ResidentPrograms

    def forbidden(*args):
        pytest.fail("An eligible fixed window was evaluated on the controller")

    monkeypatch.setattr(_Channel, "upload_tile", forbidden)
    gen = torch.Generator(device="cuda").manual_seed(971)
    close, low, fwd = torch.randn(3, 119, 131, device="cuda", dtype=torch.float64, generator=gen)
    close[23, :3] = torch.nan
    low[8, 5] = torch.inf
    fwd[65, ::7] = torch.nan
    mask = close.isfinite()
    start = 41
    portfolio = sdv.PortfolioConfig(mode="long_short", rebalance_every=7)
    metrics = ("ic", "rank_ic", portfolio.mode)
    local = grid_scores.WindowScores(fwd, mask, start, portfolio)
    inputs = [
        sdv.rolling_corr(close, low, 19) + sdv.rolling_cov(close, low, 19),
        sdv.rolling_corr(close, close, 8),
        sdv.rolling_max(close, 11) - sdv.rolling_min(close, 11),
        sdv.ts_rank(low, 7) + sdv.ts_argmax(close, 11) + sdv.ts_argmin(close, 11),
        sdv.cs_scale(sdv.rolling_sum(low, 15)) * sdv.decay_linear(close, 19),
        sdv.rolling_prod(close, 5),
    ]
    node, _ = fixture
    with remote_package.session(sync.package_for(node)) as worker:
        resident = ResidentPrograms(worker, {})
        try:
            for index, expr in enumerate(inputs):
                tasks = [(sdv.delay(expr, 1), [index], {})]
                expected = local.run(tasks, metrics)
                (ids, actual), = remote_package.run_batches(
                    worker, tasks, fwd, mask, start, portfolio, resident=resident, fixed_windows=True,
                )
                assert ids == [index]
                _exact(expected.daily_ic, actual.daily_ic)
                _exact(expected.daily_rank_ic, actual.daily_rank_ic)
                _exact(expected.portfolio.daily_returns, actual.portfolio.daily_returns)
                _exact(expected.portfolio.daily_turnover, actual.portfolio.daily_turnover)
        finally:
            resident.close()


@sync.NATIVE
def test_native_prefix_follows_the_previous_computation_only(fixture):
    from sandevistan._remote_program import ResidentPrograms

    gen = torch.Generator(device="cuda").manual_seed(1012)
    a, b, fwd = torch.randn(3, 95, 83, device="cuda", dtype=torch.float64, generator=gen)
    a[18:21, 1], b[36:43, 4] = torch.nan, torch.inf
    mask = a.isfinite()
    start = 34
    portfolio = sdv.PortfolioConfig(mode="long_short", rebalance_every=3)
    metrics = ("ic", "rank_ic", portfolio.mode)
    node, _ = fixture
    with remote_package.session(sync.package_for(node)) as worker:
        stats = {}
        resident = ResidentPrograms(worker, stats)
        try:
            for turn in range(2):
                if turn:
                    a[:, ::4] *= -2.
                # Revisit a cached shorter period and vary a producer. Neither
                # allows the next window to trust the abandoned raw moments.
                periods = [(2, 7), (2, 15), (2, 7), (2, 8), (6, 13), (6, 20), (6, 25)]
                tasks = [(sdv.delay(sdv.rolling_corr(sdv.delay(a, lag), b, w) / w, 1), [i], {})
                         for i, (lag, w) in enumerate(periods)]
                expected = grid_scores.WindowScores(fwd, mask, start, portfolio).run(tasks, metrics)
                replies = list(remote_package.run_batches(
                    worker, tasks, fwd, mask, start, portfolio, resident=resident, fixed_windows=True,
                ))
                assert [i for ids, _ in replies for i in ids] == list(range(len(tasks)))
                _exact(expected.daily_ic, torch.cat([r.daily_ic for _, r in replies]))
                _exact(expected.daily_rank_ic, torch.cat([r.daily_rank_ic for _, r in replies]))
                _exact(expected.portfolio.daily_returns, torch.cat([r.portfolio.daily_returns for _, r in replies]))
            assert stats["windowExtensions"] >= 2
        finally:
            resident.close()


@pytest.mark.parametrize("ties", ["first", "average"])
@cuda
def test_common_fp64_rank_epilogues_preserve_full_precision(monkeypatch, ties):
    from sandevistan import cross_triton
    from sandevistan.epilogue import ABSOLUTE, MULTIPLY, Epilogue

    gen = torch.Generator(device="cuda").manual_seed(6666)
    x = torch.randint(-12, 13, (13, 5951), device="cuda", generator=gen).double()
    x[:, :7] = x.new_tensor([-0., 0., 1., 1. + 2**-52, torch.nan, torch.inf, -torch.inf])
    for args, negate in ((Epilogue(-1., 0., MULTIPLY), 1), (Epilogue(1., 0., MULTIPLY), 0),
                         (Epilogue(1., 0., ABSOLUTE), 0)):
        assert shared.factor_options(ties == "average", args, fp64=True) == (int(ties == "average"), negate)
        monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "bitonic")
        expected = cross_triton.rank(x, ties=ties, epilogue=args)
        monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "auto")
        _exact(cross_triton.rank(x, ties=ties, epilogue=args), expected)
    assert shared.factor_options(False, Epilogue(-1.00001, 0., MULTIPLY), fp64=True) is None


@cuda
def test_long_shift_reuses_only_unchanged_operands():
    gen = torch.Generator(device="cuda").manual_seed(74)
    x, y = torch.randn(2, 177, 83, device="cuda", dtype=torch.float64, generator=gen)
    x[16, :5] = torch.nan
    params = {"index": [0]}
    cache = FixedRanks()
    for i, period in enumerate((34, 35, 72, 6, 107, 111)):
        if i == 4:
            x[::3, :13] += 7
        source = sdv.abs(sdv.abs(x) - y) / (sdv.abs(y) + 1.)
        expr = sdv.delay(source - sdv.delay(source, period), 1)
        _exact(_stream(expr, params, cache)[0], _dense(expr, params))
    assert cache.hits >= 3


@sync.NATIVE
def test_grid_reuses_a_layout_across_intermediate_lags(fixture):
    from sandevistan._remote_program import ResidentPrograms

    gen = torch.Generator(device="cuda").manual_seed(223)
    x, y, labels = torch.randn(3, 192, 125, device="cuda", dtype=torch.float64, generator=gen)
    x[8, ::7] = torch.nan
    mask = x.isfinite()
    portfolio = sdv.PortfolioConfig(mode="long_short", rebalance_every=5)
    metrics = ("ic", "rank_ic", portfolio.mode)
    start = 131
    node, _ = fixture
    with remote_package.session(sync.package_for(node)) as worker:
        stats = {}
        resident = ResidentPrograms(worker, stats)
        try:
            source = sdv.abs(sdv.abs(x) - y) / (sdv.abs(y) + 1.)
            tasks = [(sdv.delay(source - sdv.delay(source, lag), 1), [i], {})
                     for i, lag in enumerate([3, 68, 120, 65, 104, 3, 17])]
            expected = grid_scores.WindowScores(labels, mask, start, portfolio).run(tasks, metrics)
            replies = list(remote_package.run_batches(
                worker, tasks, labels, mask, start, portfolio, resident=resident, fixed_windows=True,
            ))
            assert [i for ids, _ in replies for i in ids] == list(range(len(tasks)))
            _exact(expected.daily_ic, torch.cat([r.daily_ic for _, r in replies]))
            _exact(expected.daily_rank_ic, torch.cat([r.daily_rank_ic for _, r in replies]))
            _exact(expected.portfolio.daily_returns, torch.cat([r.portfolio.daily_returns for _, r in replies]))
            assert stats["fixedStagesReused"] >= len(tasks) - 1
        finally:
            resident.close()
