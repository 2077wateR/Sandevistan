"""Exact wide-panel FP64 ranking, independent of the CUDA sort implementation."""

import numpy as np
import pytest
import torch

from sandevistan._shared_rank import _check, _launch, shared_rank


def _reference(values, keep):
    # Place exclusions last, including when +inf is a valid ordinal key.
    valid = np.flatnonzero(keep)
    order = valid[np.argsort(values[valid], kind="stable")]
    count = len(order)
    starts = np.flatnonzero(np.r_[True, values[order[1:]] != values[order[:-1]], True]) if count else np.array([0])
    lengths = np.diff(starts)
    lo = np.repeat(starts[:-1], lengths)
    hi = np.repeat(starts[1:] - 1, lengths)
    bounds = np.full(len(values), (count << 16) | 8191, dtype=np.int32)
    bounds[:count] = (lo << 16) | hi
    ranks = np.full(len(values), np.nan)
    ranks[order] = (lo + hi + 2) * .5
    return np.r_[order, np.flatnonzero(~keep)], bounds, ranks, count


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [1, 160, 1024, 2048, 4096, 4097, 5951, 6144, 6145, 8191])
def test_wide_double_radix_matches_stable_cpu_sort(width, monkeypatch):
    driver = pytest.importorskip("cuda.bindings.driver")
    nvrtc = pytest.importorskip("cuda.bindings.nvrtc")
    major, minor = torch.cuda.get_device_capability()
    sm = major * 10 + minor
    try:
        supported = _check(nvrtc.nvrtcGetSupportedArchs())
    except (RuntimeError, OSError):
        pytest.skip("NVRTC unavailable")
    if sm < 75 or sm not in supported:
        pytest.skip("NVRTC cannot target this GPU")
    monkeypatch.delenv("SANDEVISTAN_RANK_ALGO", raising=False)
    rng = np.random.default_rng(119)
    batch, days = 2, 7
    data = rng.normal(size=(batch, days, width))
    data[:, 0] = np.nan
    data[:, 1] = 1.
    data[:, 2] = rng.integers(-3, 4, size=(batch, width))
    data[:, 3] = 1 + np.spacing(1.) * rng.integers(-1000, 1000, size=(batch, width))
    data[:, 4] = rng.integers(0, 2**64, size=(batch, width), dtype=np.uint64).view(np.float64)
    edge_values = [0., -0., np.inf, -np.inf, np.nan, 1., np.nextafter(1., 2.), -1.e-310]
    data[:, 5, :len(edge_values)] = edge_values[:width]
    labels = data[1].copy()
    labels[1, ::3] = np.nan
    mask = rng.random(labels.shape) > .2
    mask[3] = False
    x, y, m = [torch.as_tensor(a, device="cuda") for a in (data, labels, mask)]
    out = torch.empty_like(x)

    def launch(name, rows, panels, args):
        kernel = shared_rank(sm, width, name)
        assert kernel is not None and kernel.shared <= 48 * 1024
        _launch((driver, kernel), rows, panels, args)

    order = torch.empty_like(y, dtype=torch.int32)
    bounds = torch.empty_like(order)
    launch("return_order64", days, (y[None], order, bounds), (width,))
    for d, row in enumerate(labels):
        ids, edges, _, _ = _reference(row, np.isfinite(row))
        np.testing.assert_array_equal(order[d].cpu(), ids)
        np.testing.assert_array_equal(bounds[d].cpu(), edges)

    for reverse in (0, 1):
        launch("pair_rank64", days, (x, y, out), (days, width, reverse))
        actual = out.cpu().numpy()
        for b, d in np.ndindex(batch, days):
            a, z = data[b, d], labels[d]
            expected = _reference(z if reverse else a, np.isfinite(a) & np.isfinite(z))[2]
            np.testing.assert_array_equal(actual[b, d], expected)

    for average in (0, 1):
        launch("factor_rank64", days, (x, out), (days, width, average, 1))
        actual = out.cpu().numpy()
        for b, d in np.ndindex(batch, days):
            a = data[b, d]
            ids, _, expected, count = _reference(a, np.isfinite(a) if average else ~np.isnan(a))
            if not average:
                expected[ids[:count]] = np.arange(1, count + 1)
            np.testing.assert_array_equal(actual[b, d], -expected / max(count, 1))

    rows = 3
    ranks = torch.empty((batch, rows, width), device="cuda", dtype=torch.int32)
    counts = torch.empty((batch, rows), device="cuda", dtype=torch.int32)
    for top in (0, 1):
        launch("portfolio_order64", rows, (x, m, ranks, counts), (days, width, 1, 2, rows, top))
        for b, r in np.ndindex(batch, rows):
            day = 1 + r * 2
            a = data[b, day]
            ids, _, _, count = _reference(-a if top else a, np.isfinite(a) & mask[day])
            expected = np.full(width, -1)
            expected[ids[:count]] = np.arange(count)
            assert counts[b, r].item() == count
            np.testing.assert_array_equal(ranks[b, r].cpu(), expected)


@pytest.mark.parametrize("width,algo", [
    (160, "auto"), (1024, "auto"), (2048, "auto"), (4096, "bitonic"),
    (5951, "radix"), (8191, "auto"), (8192, "auto"), (160, "unavailable"),
])
@pytest.mark.parametrize("mode", ["long_short", "top_k"])
def test_studio_fp64_tiles_require_cuda_sort(width, algo, mode, monkeypatch):
    from types import SimpleNamespace

    from sandevistan import _shared_rank
    from sandevistan._remote_plan import _standalone
    from sandevistan._remote_program import Program, ResidentPrograms
    from sandevistan._remote_tiles import _Scores
    from sandevistan.backtest import PortfolioConfig
    from sandevistan.epilogue import ADD, MULTIPLY, Epilogue

    monkeypatch.setenv("SANDEVISTAN_RANK_ALGO", algo)

    def compile_rank(sm, warps, items, name):
        if algo != "unavailable":
            return _shared_rank._Kernel(b"", name, warps, 0)

    monkeypatch.setattr(_shared_rank, "_kernel", compile_rank)
    worker = ResidentPrograms(SimpleNamespace(sm=75), {})
    program = Program(worker)
    triton_ops = []
    monkeypatch.setattr(program, "add", lambda fn, *args, **kw: triton_ops.append(fn.__name__))
    data = SimpleNamespace(fwd_ret=torch.empty((35, width), dtype=torch.float64),
                           tradable_mask=torch.empty((35, width), dtype=torch.bool))
    portfolio = PortfolioConfig(mode=mode, rebalance_every=5)
    if width == 8192 or algo == "unavailable":
        message = "8,192" if width == 8192 else "CUDA FP64 排序不可用"
        with pytest.raises(ValueError, match=message):
            _Scores(program, data, 2, portfolio, True, 0)
        assert not worker.pending and not triton_ops
        return

    scores = _Scores(program, data, 2, portfolio, True, 0)
    stage = SimpleNamespace(is_batched=True, op="cs_rank", attrs={},
                            epilogues=(Epilogue(2.25, -0.3, ADD | MULTIPLY),))
    x, y = (program.array(32 * width, np.float64) for _ in range(2))
    _standalone(program, stage, [x], [y], (32, width), None, shared_only=True)
    scores.block(y, 0, 32)
    names = {args[1] for args in worker.pending}
    rankers = {"portfolio_order64", "pair_rank64"}
    if getattr(scores, "pair_portfolio", None):
        rankers = {"pair_portfolio_order64"}
    assert names == {"factor_rank64", "return_order64"} | rankers
    assert "_rank_epilogue" in triton_ops
    assert {"_rank", "_targets", "_return_order"}.isdisjoint(triton_ops)
