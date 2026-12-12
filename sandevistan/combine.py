"""Lagged information-coefficient weighting for daily factor panels."""

from collections.abc import Mapping, Sequence

import torch

from ._labels import label_of
from .eval import _validate_ic_panel, cs_ic
from .ir import Expr, _check_int, _finite_real


def _factor_panels(factors):
    from .runtime import compute

    if isinstance(factors, Mapping):
        panels = list(factors.values())
    elif isinstance(factors, Sequence) and not isinstance(factors, (str, bytes)):
        panels = list(factors)
    else:
        raise TypeError("factors must be a sequence or mapping of tensors or expressions")
    if not panels:
        raise ValueError("factors must contain at least one factor")
    expressions = [i for i, panel in enumerate(panels) if isinstance(panel, Expr)]
    if expressions:
        computed = compute([panels[i] for i in expressions])
        for i, value in zip(expressions, computed):
            panels[i] = value
    for panel in panels:
        _validate_ic_panel(panel, "factor", dims=(2,))
        if panel.shape != panels[0].shape or panel.device != panels[0].device:
            raise ValueError("All factors must share one [T, N] shape and CUDA device")
    return torch.stack(panels)


def _max_icir(values, valid, mean, eligible, minimum, shrinkage):
    # Pairwise-complete sample covariance. A pair with too little shared
    # history contributes zero covariance, and an ineligible factor stays out.
    flags = valid.double()
    observations = flags @ flags.mT
    sums = values @ flags.mT
    products = values @ values.mT
    center = sums * sums.mT / observations.clamp_min(1)
    covariance = (products - center) / (observations - 1).clamp_min(1)
    pairs = (observations >= minimum) & eligible[:, :, None] & eligible[:, None, :]
    covariance = covariance.masked_fill(~pairs, 0.0)
    diagonal = covariance.diagonal(dim1=-2, dim2=-1)
    shrunk = covariance * (1 - shrinkage)
    shrunk.diagonal(dim1=-2, dim2=-1).add_(diagonal.clamp_min(0) * shrinkage + 1e-6)
    beta, info = torch.linalg.solve_ex(shrunk, mean.unsqueeze(-1), check_errors=False)
    beta = beta.squeeze(-1)
    good = (info == 0) & beta.isfinite().all(dim=-1)
    return beta.masked_fill(~(eligible & good[:, None]), 0.0)


def _weights(ic, win, minimum, method, shrinkage):
    # Each row ends at exactly one known IC observation. Initial padding
    # permits a partial history only when min_periods explicitly allows it.
    days, m = ic.shape
    width = min(win, days)
    pad = ic.new_full((width - 1, m), torch.nan)
    windows = torch.cat((pad, ic)).unfold(0, width, 1)
    weights = torch.empty_like(ic)
    tile = max(1, min(days, (4 * 1024 * 1024) // (m * max(m, width))))
    required = max(minimum, 1 if method == "ic" else 2)
    for start in range(0, days, tile):
        stop = min(start + tile, days)
        window = windows[start:stop]
        valid = window.isfinite()
        values = window.masked_fill(~valid, 0.0)
        count = valid.sum(-1)
        eligible = count >= required
        mean = values.sum(-1) / count.clamp_min(1)
        raw = mean.masked_fill(~eligible, 0.0)
        if method == "icir":
            delta = (values - mean[..., None]).masked_fill(~valid, 0.0)
            deviation = (delta.square().sum(-1) / (count - 1).clamp_min(1)).sqrt()
            nonzero = eligible & (deviation > 0.0)
            raw = torch.where(nonzero, raw / deviation, 0.0)
        elif method == "max_icir":
            raw = _max_icir(values, valid, raw, eligible, required, shrinkage)
        norm = raw.abs().sum(-1, keepdim=True)
        weights[start:stop] = raw / torch.where(norm > 0.0, norm, 1.0)
    return weights


def _mix(panels, weights=None):
    m, t, n = panels.shape
    result = panels.new_empty((t, n))
    rows = max(1, (4 * 1024 * 1024) // (m * n))
    for start in range(0, t, rows):
        stop = min(start + rows, t)
        values = panels[:, start:stop].double()
        valid = values.isfinite()
        if weights is None:
            count = valid.sum(dim=0)
            total = values.masked_fill_(~valid, 0).sum(dim=0)
            result[start:stop] = total / count
        else:
            w = weights[start:stop].T.unsqueeze(-1)
            active = valid & (w != 0)
            total = (values.masked_fill_(~active, 0) * w).sum(dim=0)
            result[start:stop] = total.masked_fill_(~active.any(dim=0), torch.nan)
    return result


@torch.no_grad()
def combine_factors(factors, fwd_ret=None, *, method="icir", win=60, lag=None, shrinkage=0.1,
                    min_periods=None) -> torch.Tensor:
    """Combine factor panels with equal or strictly lagged historical Spearman IC weights.

    A missing factor contributes zero under IC weighting. A stock with no
    available nonzero-weight factor is missing. Equal weighting averages the
    finite factors available for each stock.

    For an unmodified load(...).fwd_ret, the default and minimum lag are
    h for close-to-close and h+1 for next-open returns. Raw or transformed
    tensors default to one bar. Supply their actual availability lag explicitly.
    """
    if not isinstance(method, str) or method not in ("equal", "ic", "icir", "max_icir"):
        raise ValueError("method must be equal, ic, icir, or max_icir")
    _check_int("win", win, 1)
    delay = 1 if method == "equal" else label_of(fwd_ret).delay
    if lag is None:
        lag = delay
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
        raise ValueError("lag must be a positive integer")
    if lag < delay:
        raise ValueError(f"lag must be at least {delay} for these forward returns to be observable")
    minimum = win if min_periods is None else min_periods
    _check_int("min_periods", minimum, 1)
    if minimum > win:
        raise ValueError("min_periods must be at most win")
    shrinkage = _finite_real("shrinkage", shrinkage)
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be within [0, 1]")
    panels = _factor_panels(factors)
    if method == "equal":
        return _mix(panels)
    _validate_ic_panel(fwd_ret, "fwd_ret", dims=(2,))
    if fwd_ret.device != panels.device or fwd_ret.shape != panels.shape[-2:]:
        raise ValueError("fwd_ret must share the factor [T, N] shape and CUDA device")
    remaining = panels.shape[1] - lag
    if remaining < max(minimum, 1 if method == "ic" else 2):
        return torch.full_like(panels[0], torch.nan)
    historical = cs_ic(panels[:, :remaining], fwd_ret[:remaining]).T.double()
    weights = _weights(historical, win, minimum, method, shrinkage)
    result = torch.full_like(panels[0], torch.nan)
    result[lag:] = _mix(panels[:, lag:], weights)
    return result
