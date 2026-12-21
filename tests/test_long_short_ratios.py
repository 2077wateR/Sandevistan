"""Independent checks of configurable long/short rank cutoffs."""

import numpy as np
import pytest
import torch

import sandevistan as sdv


@pytest.mark.parametrize("long,short", [
    (None, .2), (.1, None), (True, .1), (.2, "0.2"), (.1, 0), (-.1, .1),
    (.2, np.nan), (np.inf, .1), (.5, .5001), (.00001, .2), (.12, .12345),
])
def test_reject_invalid_fractions(long, short):
    with pytest.raises(ValueError, match="long_pct|short_pct"):
        sdv.PortfolioConfig(mode="long_short", long_pct=long, short_pct=short)


@pytest.mark.parametrize("mode", ["top_k", "quantiles"])
def test_other_modes_do_not_silently_ignore_fractions(mode):
    with pytest.raises(ValueError, match="long_short"):
        sdv.PortfolioConfig(mode=mode, long_pct=.1, short_pct=.2)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


@cuda
@pytest.mark.parametrize("masked", [True, False])
def test_default_matches_fifths_including_ties_and_sparse_days(masked):
    rng = np.random.default_rng(815)
    scores = rng.integers(0, 4, size=(2, 77, 77)).astype(float)
    scores[:, np.triu_indices(77)[0], np.triu_indices(77)[1]] = np.nan
    labels = rng.normal(0, .01, scores.shape[1:])
    mask = rng.random(labels.shape) > .1 if masked else None
    options = {"mode": "long_short", "tradable_mask": mask}
    old = sdv.backtest(scores, labels, quantiles=5, **options)
    new = sdv.backtest(scores, labels, long_pct=.2, short_pct=.2, **options)
    for field in ("daily_returns", "daily_turnover", "equity_curve"):
        torch.testing.assert_close(getattr(old, field), getattr(new, field), rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("width,masked", [(80, False), (80, True), (515, True), (1260, True), (5718, True)])
@pytest.mark.parametrize("upper,lower", [(1250, 2225), (1, 9999), (6700, 3300)])
def test_tail_sizes_turnover_and_locked_positions(width, masked, upper, lower):
    rng = np.random.default_rng(1216)
    scores = rng.integers(-8, 8, (13, width)).astype(float)
    scores[::4, ::13] = np.nan
    scores[6, 1:] = np.inf
    scores[8] = np.nan
    labels = rng.normal(0, .01, size=scores.shape)
    tradable = rng.random(scores.shape) > .15 if masked else np.ones_like(scores, dtype=bool)
    actual = sdv.backtest(
        scores, labels, mode="long_short", long_pct=upper / 10000, short_pct=lower / 10000,
        tradable_mask=tradable if masked else None, rebalance_every=2, fee_rate=.0003,
    )
    held = np.zeros((2, width))
    returns, turnover = [], []
    for day, signal in enumerate(scores):
        cost = 0
        if day % 2 == 0:
            eligible = np.flatnonzero(np.isfinite(signal) & tradable[day])
            ordered = eligible[np.argsort(signal[eligible], kind="stable")]
            n = len(ordered)
            cut = max(0, min(n - 1, -(-(10000 - upper) * n // 10000)))
            end = min(cut, -(-lower * n // 10000))
            target = held * ~tradable[day]
            for weights, names in zip(target, (ordered[cut:], ordered[:end]), strict=True):
                if len(names):
                    weights[names] = max(0., 1 - weights.sum()) / len(names)
            cost = np.abs(target - held).sum()
            held = target
        returns.append((held[0] - held[1]) @ labels[day] - cost * .0003)
        turnover.append(cost)
    np.testing.assert_allclose(actual.daily_returns.cpu(), returns, atol=1e-13, rtol=0)
    np.testing.assert_allclose(actual.daily_turnover.cpu(), turnover, atol=1e-13, rtol=0)


@cuda
@pytest.mark.parametrize("width", [80, 1024, 1025, 4096, 4097])
@pytest.mark.parametrize("strided", ["mask", "returns", "both"])
def test_strided_columns_and_tiled_signed_weights(monkeypatch, width, strided):
    from importlib import import_module

    rng = np.random.default_rng(402)
    scores = rng.normal(size=(3, 9, width))
    scores[:, 3, ::7] = np.nan
    labels = torch.as_tensor(rng.normal(0, .01, (9, width * 2)), device="cuda")[:, ::2]
    mask = torch.as_tensor(rng.random((9, width * 2)) > .3, device="cuda")[:, ::2]
    assert mask.stride(1) == labels.stride(1) == 2
    rules = {"mode": "long_short", "long_pct": .1234, "short_pct": .2541, "fee_rate": .0003}
    reference = sdv.backtest(scores, labels.contiguous(), tradable_mask=mask.contiguous(), **rules)
    monkeypatch.setattr(import_module("sandevistan.backtest"), "_REBALANCE_TILE_ROWS", 2)
    for dense in (False, True):
        results = sdv.backtest(
            scores, labels.contiguous() if dense or strided == "mask" else labels,
            tradable_mask=mask.contiguous() if dense or strided == "returns" else mask, **rules,
        )
        for field in ("daily_returns", "daily_turnover", "equity_curve"):
            torch.testing.assert_close(
                getattr(results, field), getattr(reference, field), rtol=0, atol=0 if dense else 1e-13,
            )
