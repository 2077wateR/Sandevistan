"""Standalone CUDA operations built from PyTorch primitives."""

import torch


def _prepend_nan(x: torch.Tensor, rows: int) -> torch.Tensor:
    if rows == 0:
        return x
    return torch.cat((x.new_full((rows, x.shape[1]), float("nan")), x), dim=0)


def shift(x: torch.Tensor, periods: int) -> torch.Tensor:
    if periods == 0:
        return x
    if periods >= x.shape[-2]:
        return torch.full_like(x, float("nan"))
    if x.ndim == 3:
        out = torch.empty_like(x)
        out[:, :periods].fill_(float("nan"))
        out[:, periods:].copy_(x[:, :-periods])
        return out
    return _prepend_nan(x[:-periods], periods)


def rolling_mean(x: torch.Tensor, window: int) -> torch.Tensor:
    if window == 1:
        return x
    if window > x.shape[0]:
        return torch.full_like(x, float("nan"))
    return _prepend_nan(x.unfold(0, window, 1).mean(dim=-1), window - 1)


def rolling_std(x: torch.Tensor, window: int, ddof: int) -> torch.Tensor:
    if window > x.shape[0]:
        return torch.full_like(x, float("nan"))
    return _prepend_nan(x.unfold(0, window, 1).std(dim=-1, correction=ddof), window - 1)


def cs_demean(x: torch.Tensor) -> torch.Tensor:
    return x - x.nanmean(dim=1, keepdim=True)


def cs_zscore(x: torch.Tensor) -> torch.Tensor:
    valid = ~x.isnan()
    count = valid.sum(dim=1, keepdim=True)
    # Shift by an actual row value so rounding in the mean cannot give
    # a constant row a positive variance.
    anchor = x.masked_fill(~valid, -torch.inf).amax(dim=1, keepdim=True)
    centered = cs_demean(x - anchor)
    variance = centered.square().nansum(dim=1, keepdim=True) / (count - 1).clamp_min(1)
    std = variance.sqrt()
    return centered / std.masked_fill((count < 2) | (std == 0), torch.nan)


def cs_rank(x: torch.Tensor) -> torch.Tensor:
    """Rank ascending, with stable ties in original column order."""
    order = x.argsort(dim=1, stable=True)
    valid = ~x.isnan()
    sorted_valid = valid.gather(1, order)
    ranks = sorted_valid.cumsum(dim=1, dtype=torch.int32).to(x.dtype)
    ranks = ranks / ranks[:, -1:].clamp_min(1)
    return torch.empty_like(x).scatter_(1, order, ranks).masked_fill_(~valid, torch.nan)


STANDALONE_OPS = {
    "shift": shift,
    "rolling_mean": rolling_mean,
    "rolling_std": rolling_std,
    "cs_demean": cs_demean,
    "cs_zscore": cs_zscore,
    "cs_rank": cs_rank,
}
