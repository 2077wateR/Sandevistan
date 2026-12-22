"""Dispatch order, original IDs and bounded state for wide Studio grids."""

import tracemalloc
from itertools import islice, pairwise, product
from types import SimpleNamespace

import pytest

from studio.formula import Combinations


@pytest.mark.parametrize("widths", [(3, 7, 20), (3, 1), (1, 4, 3, 4), (4, 3, 2, 2, 2, 2, 2)])
@pytest.mark.parametrize("interleaved", [True, False])
def test_native_groups_all_period_layouts(widths, interleaved):
    fixed = {f"p{i}": list(range(n, 0, -1)) for i, n in enumerate(widths)}
    axes = {}
    for name, values in fixed.items():
        axes[name] = values
        if interleaved and name == "p0" and len(widths) < 7:
            axes["coef"] = [1, 3]
    axes["weight"] = [1, .4, .6, .8]
    grid = Combinations(axes, fixed)
    ids = list(grid.blocks(separate_layouts=True))
    assert sorted(ids) == list(range(len(grid)))
    assert all(ids[i:i + 4] == list(range(ids[i], ids[i] + 4)) and ids[i] % 4 == 0
               for i in range(0, len(ids), 4))
    layouts = [tuple(grid[i][name] == 1 for name in fixed) for i in ids[::4]]
    assert sum(x != y for x, y in pairwise(layouts)) == len(set(layouts)) - 1
    assert [tuple(grid[i].values()) for i in sorted(ids)] == list(product(*axes.values()))


def test_large_grid_tiles_share_inner_periods_without_storing_the_product():
    axes = {"a": range(2, 102), "b": range(2, 102), "c": range(2, 102)}
    grid = Combinations(axes, axes)
    tracemalloc.start()
    try:
        head = [grid[i] for i in islice(grid.blocks(separate_layouts=True), 1024)]
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 2 << 20
    assert len({p["a"] for p in head}) > 1
    assert sum(len({p[k] for p in head}) for k in ("b", "c")) <= 16


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("group", [9, 16, 20, 32])
def test_long_weights_realign_after_late_probe_and_during_prefetch(adaptive, group):
    from studio.parallel import REMOTE_CLAIM, Guided

    width = 1024 * group
    queue = Guided(width, 1, 3, pending=[width], adaptive=adaptive, group=group)
    assert queue.probe == 8
    assert queue.claim(0, 0, 0.) == list(range(8))
    for i in (1, 2):
        chunk = queue.claim(0, 0, i * .1, bulk=True)
        assert chunk and (chunk[-1] + 1) % group == 0
        assert len(chunk) <= (32 if i == 1 else REMOTE_CLAIM)
        assert len(queue.claim(i, 0, i * .1)) == 8
    assert 0 < queue.reserve_next(0, 0) <= REMOTE_CLAIM
    assert queue.remaining % group == 0
    assert queue.left == [queue.remaining]


def test_sparse_checkpoints_and_small_grids_keep_individual_claims():
    from studio.parallel import Guided

    assert Guided(16000, 1, 3, pending=[15999], group=16).group == 1
    assert Guided(64, 1, 3, pending=[64], group=16).group == 1
    assert Guided(16000, 1, 3, pending=[16000], group=64).group == 1


def test_native_radix_workspace_is_fixed_and_has_an_explicit_fallback(monkeypatch):
    from sandevistan import _remote_plan as plan
    from sandevistan._remote_program import Program, ResidentPrograms

    def reserve(days, width, sms=1024):
        worker = ResidentPrograms(SimpleNamespace(sm=75, sms=sms), {})
        program = Program(worker)
        workspace = plan._rank_workspace(program, days, width)
        fixed, variable = program.buffer_sizes()
        assert not variable
        if workspace is None:
            assert not fixed
        else:
            assert fixed == sum(b.size for b in workspace.buffers) <= 32 << 20
        return workspace

    monkeypatch.delenv("SANDEVISTAN_RANK_ALGO", raising=False)
    monkeypatch.setattr(plan.cross, "_HAS_GLUON_RANK", True)
    assert reserve(64, 4097, sms=24).slots == 48
    assert reserve(5000, 8192).slots == 256
    assert reserve(64, 4096) is None
    assert reserve(63, 8192) is None
    assert reserve(64, 8192, sms=0) is None
    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "bitonic")
    assert reserve(64, 8192) is None
    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "auto")
    monkeypatch.setattr(plan.cross, "_HAS_GLUON_RANK", False)
    assert reserve(64, 8192) is None


def _cuda():
    torch = pytest.importorskip("torch")
    from sandevistan import cross_triton

    if (not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0)
            or not cross_triton._HAS_GLUON_RANK):
        pytest.skip("Requires CUDA SM80+ and Gluon rank")
    return torch


def _panels(n):
    torch = _cuda()
    generator = torch.Generator(device="cuda").manual_seed(217)
    cases = torch.tensor([-torch.inf, -3., -0., 0., .05, 1., 1., torch.nan, torch.inf], device="cuda")
    factor = cases[torch.randint(len(cases), (5, 72, n), device="cuda", generator=generator)]
    labels = cases[torch.randint(len(cases), (72, n), device="cuda", generator=generator)]
    factor[0, 7] = torch.nan
    factor[1, 11] = .5
    labels[8] = torch.inf
    labels[12] = 1.
    factor[2, 14] = torch.arange(n, device="cuda")
    labels[14] = -factor[2, 14]
    factor[3, 15] = 0
    factor[3, 15, 1] = -0.
    return factor, labels


@pytest.mark.parametrize("n", [4097, 5718, 8192])
@pytest.mark.parametrize("algo", ["bitonic", "radix"])
def test_batched_rank_ic_exact_for_strided_factor_and_ties(n, algo, monkeypatch):
    torch = _cuda()
    from sandevistan import _factor_metrics as metrics
    from sandevistan import eval as ev
    from sandevistan._remote_kernels import _rank, _return_order, _return_order_radix
    from sandevistan.epilogue import IDENTITY_EPILOGUE

    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", algo)
    x, y = _panels(n)
    b, t, _ = x.shape
    days = t - 7
    tmp = [torch.empty_like(x) for _ in range(2)]
    for reverse, buffer in enumerate(tmp):
        _rank[(days, b)](y if reverse else x, x if reverse else y, buffer, t, n, *IDENTITY_EPILOGUE,
                         BLOCK=8192, AVERAGE=True, PAIR=True, RETURNS=bool(reverse), num_warps=16,
                         enable_fp_fusion=False)
    expected = x.new_empty((b, days))
    ev._daily_pearson(tmp[0][:, 7:], tmp[1][:, 7:], expected)
    actual = torch.empty_like(expected)
    order = metrics.prepare_wide_return_order(y[7:])
    metrics.daily_wide_factor_spearman(x[:, 7:], y[7:], actual, order)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    if algo == "radix":
        bounds = torch.empty_like(order.indices)
        _return_order[(days,)](y[7:], order.indices, bounds, n, BLOCK=8192, num_warps=16)
        radix_bounds = torch.empty_like(bounds)
        radix_order = torch.empty_like(order.indices)
        keys = torch.empty((3, 2, 8192), device="cuda", dtype=torch.uint32)
        cols = torch.empty_like(keys, dtype=torch.uint16)
        _return_order_radix[(3,)](y[7:], radix_order, radix_bounds, days, n, keys, cols, BLOCK=8192, num_warps=16)
        assert torch.equal(order.indices, radix_order)
        assert torch.equal(bounds, radix_bounds)
        actual.fill_(3.)
        native = metrics.WideReturnOrder(order.values, radix_order, radix_bounds)
        metrics.daily_wide_factor_spearman(x[:, 7:], y[7:], actual, native)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("n,masked,top", list(product([4097, 5718, 8192], [True, False], [True, False])))
def test_radix_portfolio_matches_stable_targets(n, masked, top):
    torch = _cuda()
    from sandevistan._remote_kernels import _targets, _targets_radix

    factor, labels = _panels(n)
    mask = torch.isfinite(labels)
    b, t, _ = factor.shape
    rows, slots = 13, 3
    buffers = [torch.empty((slots, 2, 8192), device="cuda", dtype=dt) for dt in (torch.uint32, torch.uint16)]

    def evaluate(radix):
        counts = torch.empty((b, rows), device="cuda", dtype=torch.int32)
        ranks = torch.empty((b, rows, n), device="cuda", dtype=torch.int32)
        indices = ranks if masked else torch.empty_like(ranks)
        args = (factor, mask, indices, ranks, counts, t, n, 7, 5, rows)
        kwargs = {"BLOCK": 8192, "MASKED": masked, "TOP": top, "num_warps": 16, "enable_fp_fusion": False}
        if radix:
            _targets_radix[(slots,)](*args, b, *buffers, **kwargs)
        else:
            _targets[(rows * b,)](*args, **kwargs)
        return counts, ranks, indices

    for old, new in zip(evaluate(False), evaluate(True), strict=True):
        assert torch.equal(new, old)


@pytest.mark.parametrize("average", [True, False])
def test_radix_rank_respects_batch_width_and_scalar_epilogue(average):
    torch = _cuda()
    from sandevistan._remote_kernels import _rank, _rank_radix
    from sandevistan.epilogue import ADD, MULTIPLY

    x, _ = _panels(5718)
    b, t, n = x.shape
    keys = torch.empty((5, 2, 8192), device="cuda", dtype=torch.uint32)
    cols = torch.empty_like(keys, dtype=torch.uint16)
    expected = torch.empty_like(x)
    epilogue = (-.37, .125, MULTIPLY | ADD)
    _rank[(b * t,)](x, x, expected, t, n, *epilogue, BLOCK=8192, AVERAGE=average, PAIR=False, RETURNS=False,
                    num_warps=16, enable_fp_fusion=False)
    for width in (1, 3, b):
        result = torch.full_like(x, -7.)
        _rank_radix[(5,)](x, result, t, n, width, *epilogue, keys, cols,
                          BLOCK=8192, AVERAGE=average, num_warps=16, enable_fp_fusion=False)
        torch.testing.assert_close(result[:width], expected[:width], rtol=0, atol=0, equal_nan=True)
        assert (result[width:] == -7.).all()
