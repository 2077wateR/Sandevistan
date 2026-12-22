"""Parity of the optional block-local Studio ranker, score tiles and parallel storage."""

import math
import sys
import zlib
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest


def test_rank_dispatch_is_bounded_and_can_be_disabled(monkeypatch):
    from sandevistan import _shared_rank as shared

    monkeypatch.delenv("SANDEVISTAN_RANK_ALGO", raising=False)
    monkeypatch.setattr(shared, "_kernel", lambda *args: args)
    assert shared.shared_rank(75, 4096) is None
    assert shared.shared_rank(70, 5718) is None
    assert shared.shared_rank(89, 8193) is None
    assert shared.shared_rank(70, 2048, "factor_rank64") is None
    assert shared.shared_rank(89, 0, "factor_rank64") is None
    assert shared.shared_rank(89, 1, "factor_rank64") == (89, 1, 12, "factor_rank64")
    assert shared.shared_rank(89, 8192, "factor_rank64") is None
    assert shared.shared_rank(89, 8193, "factor_rank64") is None
    tiles = set()
    for width in range(4097, 8193):
        arch, warps, items, name = shared.shared_rank(75, width, "portfolio_order")
        assert arch == 75 and name == "portfolio_order"
        assert width <= warps * 32 * items <= 8192
        assert 0 < warps <= 16 and items in (12, 16)
        tiles.add((warps, items))
    assert len(tiles) == 10
    for algo in ("bitonic", "radix"):
        monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", algo)
        assert shared.shared_rank(89, 5718) is None


def test_optional_compiler_missing_or_target_unsupported(monkeypatch):
    from sandevistan import _shared_rank as shared

    # Test uncached probes without invalidating live CUDA modules.
    probe = shared._kernel.__wrapped__
    monkeypatch.setitem(sys.modules, "cuda.bindings", None)
    assert probe(89, 15, 12, "ordered_spearman") is None
    api = SimpleNamespace(nvrtcGetSupportedArchs=lambda: (0, [75, 86]))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvrtc=api))
    assert probe(89, 15, 12, "portfolio_order") is None


def test_bad_native_launch_is_rejected_before_any_upload():
    from sandevistan import _shared_rank as shared
    from sandevistan._remote_program import Program, ResidentPrograms

    worker = ResidentPrograms(SimpleNamespace(sm=89), {})
    program = Program(worker)
    kernel = shared._Kernel(b"image", "ordered_spearman", 15, 34560)
    args = [program.array(1) for _ in range(5)]
    for scalars in ((65, 5718), (65, 5718, -1), (65, 5718, 2**63), (65, 5718, 1.25)):
        with pytest.raises(ValueError, match="Unexpected arguments"):
            program.add_shared(kernel, (65, 2), *args, *scalars)
    assert not worker.pending
    for size in (1, 2):
        program.add_shared(kernel, (65, size), *args, 65, 5718, 65 * 5718)
    assert len(worker.pending) == 1
    assert [op.grid for op in program._launches] == [(65, 1, 1), (65, 2, 1)]


def _cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 5):
        pytest.skip("SM75+ required")
    return torch


def _compiled(n, name="ordered_spearman"):
    torch = _cuda()
    nvrtc = pytest.importorskip("cuda.bindings.nvrtc")
    from sandevistan import _shared_rank as shared

    major, minor = torch.cuda.get_device_capability()
    arch = 10 * major + minor
    try:
        supported = shared._check(nvrtc.nvrtcGetSupportedArchs())
    except (RuntimeError, OSError):
        pytest.skip("NVRTC unavailable")
    if arch not in supported:
        pytest.skip("NVRTC does not support this device")
    kernel = shared.shared_rank(arch, n, name)
    assert kernel is not None and kernel.image.startswith(b"\x7fELF")
    assert kernel.shared <= 49152
    return kernel


def _inputs(n, days=64):
    torch = _cuda()
    g = torch.Generator(device="cuda").manual_seed(731)
    x = torch.randn((3, days + 7, n), device="cuda", generator=g)
    y = torch.randn((days, n), device="cuda", generator=g)
    x[0].round_()
    x[1, 7, :] = 1.
    x[2, 7, :] = torch.nan
    x[0, 8, :] = torch.inf
    x[0, 8, 0] = 1.
    x[:, 9, :2] = torch.tensor([-0., 0.], device="cuda")
    x[1, 10, 1::7] = -torch.inf
    x[2, 11, :n - 1] = .25
    x[1, 12] = torch.linspace(-1., 1., n, device="cuda")
    x[2, 13] = 1. + x[2, 13] * 1e-7
    x[:, 16::3, ::9] = torch.nan
    y[2] = 1.
    y[3] = torch.nan
    y[4::2].round_()
    y[5::4, ::11] = torch.inf
    y[6::4, ::7] = torch.nan
    return x, y


@pytest.mark.parametrize(("width", "start", "period"), [(4097, 0, 1), (5951, 2, 5), (8191, 1, 5)])
def test_shared_fp64_portfolio_and_pair_order_reuse_is_exact(width, start, period):
    from sandevistan import _shared_rank as shared

    torch = _cuda()
    factor, returns = _inputs(width, days=16)
    factor = factor[:, 7:].double().contiguous()
    returns = returns.double()
    factor[0, 1, :2] = torch.tensor([1., math.nextafter(1., 2.)], dtype=torch.float64, device="cuda")
    mask = torch.ones_like(returns, dtype=torch.bool)
    mask[::2, ::7] = False
    mask[3] = False
    combinations, days, _ = factor.shape
    rows = len(range(start, days, period))
    expected_pair = torch.empty_like(factor)
    actual_pair = torch.empty_like(factor)
    expected_rank = torch.empty((combinations, rows, width), dtype=torch.int32, device="cuda")
    actual_rank = torch.empty_like(expected_rank)
    expected_count = expected_rank.new_empty((combinations, rows))
    actual_count = torch.empty_like(expected_count)

    for name, launches, args, dims in (
        ("pair_rank64", days, (factor, returns, expected_pair), (days, width, 0)),
        ("portfolio_order64", rows, (factor, mask, expected_rank, expected_count),
         (days, width, start, period, rows, 0)),
        ("pair_portfolio_order64", days, (factor, returns, mask, actual_pair, actual_rank, actual_count),
         (days, width, start, period, rows)),
    ):
        _compiled(width, name)
        compiled = shared._local_kernel(factor, name)
        assert compiled is not None
        shared._launch(compiled, launches, args, dims)

    assert torch.equal(actual_pair.view(torch.int64), expected_pair.view(torch.int64))
    assert torch.equal(actual_rank, expected_rank)
    assert torch.equal(actual_count, expected_count)


@pytest.mark.parametrize("n", [4097, 4224, 4225, 4609, 4993, 5121, 5377, 5718, 6144, 6145, 6657, 7169, 7681, 8192])
def test_shared_spearman_matches_paired_gluon_ranks(n, monkeypatch):
    torch = _cuda()
    from sandevistan import _factor_metrics as fm
    from sandevistan import _shared_rank as shared

    monkeypatch.delenv("SANDEVISTAN_RANK_ALGO", raising=False)
    _compiled(n)
    if not fm._HAS_GLUON_RANK or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Gluon radix reference requires SM80+")
    x, y = _inputs(n)
    order = fm.cache_tie_bounds(fm.prepare_wide_return_order(y))
    x = x[:, 7:]
    ref = x.new_empty(x.shape[:2])
    result = torch.full_like(ref, 42.)
    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "radix")
    fm.daily_wide_factor_spearman(x, y, ref, order)
    assert not shared.try_spearman(x, y, order.bounds, order.indices, result)
    monkeypatch.delenv("SANDEVISTAN_RANK_ALGO")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        assert shared.try_spearman(x, y, order.bounds, order.indices, result)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(result, ref, atol=0, rtol=0, equal_nan=True)
    assert not shared.try_spearman(x.double(), y, order.bounds, order.indices, result)
    assert not shared.try_spearman(x, y, None, order.indices, result)
    assert not shared.try_spearman(x, y, order.bounds, order.indices.long(), result)
    assert not shared.try_spearman(x, y, order.bounds, order.indices, result[:, :-1])


@pytest.mark.parametrize("n", [4096, 4097, 5120, 5121, 5718, 6144, 6145, 7168, 7169, 8192, 8193])
@pytest.mark.parametrize("paired", [True, False])
def test_unrolled_pearson_preserves_reduction(n, paired):
    torch = _cuda()
    from sandevistan import eval as ev

    x, y = _inputs(n)
    x = x[:, 7:]
    if paired:
        y = torch.stack((y, y.flip(0), y.flip(1)))
    b, d = x.shape[:2]
    ref = x.new_empty((b, d))
    out = torch.full_like(ref, 42.)
    ev._pearson_kernel[(d, b)](x, y, ref, d, n, x.stride(0), y.stride(0) if paired else 0,
                               num_warps=8, enable_fp_fusion=False)
    ev._daily_pearson(x, y, out)
    torch.testing.assert_close(out, ref, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("n", [4097, 5718, 6144, 6145, 8192])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("top", [False, True])
def test_shared_portfolio_stable_sort(n, masked, top, monkeypatch):
    torch = _cuda()
    from sandevistan import _shared_rank as shared

    monkeypatch.delenv("SANDEVISTAN_RANK_ALGO", raising=False)
    _compiled(n, "portfolio_order")
    x, y = _inputs(n)
    mask = torch.ones_like(x[0], dtype=torch.bool)
    mask[7:] = torch.isfinite(y)
    mask[17] = False
    mask[22, 1:] = False
    period, start = 5, 7
    b, d, _ = x.shape
    signal = x[:, start::period]
    keep = signal.isfinite()
    if masked:
        keep &= mask[start::period]
    sorted_ids = torch.argsort(signal.masked_fill(~keep, -torch.inf if top else torch.inf),
                               dim=-1, descending=top, stable=True)
    ref = sorted_ids.argsort(dim=-1).masked_fill_(~keep, -1).int()
    rows = signal.shape[1]
    compiled = shared.masked_kernel(x, mask)
    assert compiled is not None
    counts = ref.new_full((b, rows), -2)
    ranks = torch.full_like(ref, -2)
    indices = ranks if masked else torch.empty_like(ref)
    shared._launch(compiled, rows, (x, mask, indices, ranks, counts), (d, n, start, period, rows, int(masked), int(top)))
    assert torch.equal(counts, keep.sum(-1).int())
    assert torch.equal(ranks, ref)
    if not masked:
        assert torch.equal(indices, sorted_ids.int())


@pytest.mark.parametrize("period", [1, 5, 31])
@pytest.mark.parametrize("top", [False, True])
def test_shared_masked_series_preserves_tiled_state(period, top, monkeypatch):
    torch = _cuda()
    from sandevistan.backtest import PortfolioConfig, _portfolio_series

    monkeypatch.delenv("SANDEVISTAN_RANK_ALGO", raising=False)
    n = 5718
    _compiled(n, "portfolio_order")
    x, y = _inputs(n, days=267)
    mask = y.isfinite()
    mask[30:141, 1::2] = False
    mask[240:262, ::4] = False
    config = PortfolioConfig(mode="top_k" if top else "long_short", rebalance_every=period)
    args = (x[:, 7:], y, config, mask)
    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", "radix")
    expected = _portfolio_series(*args, tile_scale=4)
    monkeypatch.delenv("SANDEVISTAN_RANK_ALGO")
    actual = _portfolio_series(*args, tile_scale=4)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=True)


def test_parallel_compression_is_lossless_and_failure_is_atomic(tmp_path):
    from studio import stream_store as store
    from studio.templates import default_config

    days = 256
    dates = [(date(2024, 1, 3) + timedelta(days=i)).isoformat() for i in range(days)]
    cfg = default_config("demo") | {"start": "2024-01-02", "end": dates[-1]}
    params = [{"weight": float(i)} for i in range(8)]
    calendar = {
        "baseDate": "2024-01-02", "dates": dates, "fingerprint": "a" * 64,
        "source": {"id": "demo", "count": 8},
        "benchmark": {k: [0.] * days for k in ("gain", "draw", "daily")},
    }
    rng = np.random.default_rng(105)
    values = rng.normal(size=(8, 6, days)).astype("<f8")
    values[:, 4, 1::9] = np.nan
    periods = {day[:end]: 0. for day in dates for end in (4, 7)}
    rows = [
        {"id": i, "params": p, "periods": periods, "metrics": dict.fromkeys(store.FIELDS, 0.),
         "curves": dict(zip(store.CURVES, values[i], strict=True))}
        for i, p in enumerate(params)
    ]
    report = store.Store(tmp_path / "test.sqlite", "4" * 32, cfg, params, resume=False)
    try:
        report.register(0, calendar)
        values[5, 1, 7] = math.inf
        with pytest.raises(ValueError, match="逐日结果无效"):
            report.append(0, rows)
        assert report.counts == [0]
        assert report.db.execute("SELECT count(*) FROM ranking").fetchone() == (0,)
        assert report.db.execute("SELECT count(*) FROM details").fetchone() == (0,)
        values[5, 1, 7] = 1.0000000000000002
        report.append(0, rows)
        assert report.counts == [len(rows)]
        assert report._compressors is not None
        saved = report.db.execute("SELECT curves FROM details ORDER BY i").fetchall()
        assert [blob for blob, in saved] == [zlib.compress(row.tobytes(), 1) for row in values]
    finally:
        report.close()


@pytest.mark.parametrize("n", [4097, 5718, 6144, 6145, 8192])
@pytest.mark.parametrize("average", [False, True])
@pytest.mark.parametrize("negate", [False, True])
def test_shared_factor_ranking_and_simple_epilogues(n, average, negate, monkeypatch):
    torch = _cuda()
    from sandevistan import _shared_rank as shared
    from sandevistan.epilogue import ADD, FP32, NEGATE, Epilogue

    monkeypatch.delenv("SANDEVISTAN_RANK_ALGO", raising=False)
    _compiled(n, "factor_rank")
    x, _ = _inputs(n)
    x[0, :, 0] = torch.inf
    x[0, :, 1] = torch.nan
    x[0, :, 2] = -torch.inf
    x[0, :, 3:5] = torch.tensor([0., -0.], device="cuda")
    x[1, 2] = 7.
    x[2, 3] = torch.nan
    x[1, 4, 1:] = torch.nan
    x[1, 5, 1:-1] = 2.
    x[1, 5, :1] = 1.
    x[1, 5, -1:] = 3.
    x[2, 13, 0] = torch.nextafter(x[2, 13, 3], x.new_tensor(2.))
    b, d, _ = x.shape
    flags = NEGATE | FP32 if negate else 0
    options = shared.factor_options(average, Epilogue(flags=flags))
    assert options == (int(average), int(negate))
    assert shared.factor_options(average, Epilogue(bias=.1, flags=ADD)) is None
    from sandevistan._remote_kernels import _rank

    expected = torch.empty_like(x)
    _rank[(b * d,)](x, x, expected, d, n, 1., 0., flags, BLOCK=8192, AVERAGE=average, PAIR=False, RETURNS=False,
                    num_warps=16, enable_fp_fusion=False)
    out = torch.full_like(x, 5.)
    compiled = shared._local_kernel(x, "factor_rank")
    assert compiled is not None
    shared._launch(compiled, d, (x, out), (d, n, *options))
    torch.testing.assert_close(out, expected, atol=0, rtol=0, equal_nan=True)
    out.fill_(5.)
    assert shared.try_factor_rank(x[0], out[0], average, Epilogue(flags=flags))
    torch.testing.assert_close(out[0], expected[0], atol=0, rtol=0, equal_nan=True)
    assert not shared.try_factor_rank(x[0, ::2], out[0, ::2], average, Epilogue())
