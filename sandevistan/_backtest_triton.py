"""CUDA reductions for stateless and suspension-aware portfolio weights."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _daily_moments(Values, Turnover, Count, Moments, Days: tl.int64, WIDTH: tl.constexpr):
    # A single program per parameter keeps the FP64 reductions independent
    # of the number and order of the other portfolios in the grid.
    p = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, WIDTH)
    offset = p * Days + cols
    sums = tl.full((WIDTH,), 0., tl.float64)
    volumes = tl.full((WIDTH,), 0., tl.float64)
    low = tl.full((WIDTH,), float("inf"), tl.float64)
    high = tl.full((WIDTH,), -float("inf"), tl.float64)
    for base in range(0, Days, WIDTH):
        valid = base + cols < Days
        value = tl.load(Values + offset + base, valid, 0.)
        if Count is not None:
            # A correlation can be missing on a day with too few valid prices.
            valid = valid & (tl.abs(value) < float("inf"))
            value = tl.where(valid, value, 0.)
        else:
            volumes += tl.load(Turnover + offset + base, valid, 0.)
        sums += value
        low = tl.minimum(low, tl.where(valid, value, float("inf")))
        high = tl.maximum(high, tl.where(valid, value, -float("inf")))
    if Count is not None:
        n = tl.maximum(1, tl.load(Count + p))
    else:
        n = Days
    # A rounded sum of identical returns can otherwise produce a nonzero
    # volatility and an arbitrarily large Sharpe ratio.
    minimum = tl.min(low, 0)
    mean = tl.where(minimum == tl.max(high, 0), minimum, tl.sum(sums, 0) / n)
    squares = tl.full((WIDTH,), 0., tl.float64)
    for base in range(0, Days, WIDTH):
        valid = base + cols < Days
        value = tl.load(Values + offset + base, valid, mean)
        if Count is not None:
            value = tl.where(tl.abs(value) < float("inf"), value, mean)
        delta = value - mean
        squares += delta * delta
    tl.store(Moments + 3 * p, tl.sqrt(tl.sum(squares, 0) / tl.maximum(1, n - 1)))
    tl.store(Moments + 3 * p + 1, mean)
    tl.store(Moments + 3 * p + 2, tl.sum(volumes, 0) / Days)


@triton.jit(
    do_not_specialize=("width",),
    do_not_specialize_on_alignment=("indices", "counts", "ranks"),
)
def _inverse_ranks(indices, counts, ranks, width: tl.int64, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    ordinal = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = row * width
    original = tl.load(indices + offset + ordinal, ordinal < width, other=0)
    count = tl.load(counts + row)
    tl.store(ranks + offset + original, tl.where(ordinal < count, ordinal, -1), ordinal < width)


@triton.jit
def _rank_ranges(count, group, rules, COMBINED: tl.constexpr):
    quantiles, top_k, pct, long_bps, short_bps = rules
    if COMBINED:
        # Match the original quantile boundaries: floor the upper tail, ceil
        # the lower one. A singleton goes to the long side, never to both.
        if long_bps > 0:
            n = count.to(tl.int64)
            longs = (n * long_bps // 10000).to(tl.int32)
            shorts = ((n * short_bps + 9999) // 10000).to(tl.int32)
        else:
            longs = count // quantiles
            shorts = (count + quantiles - 1) // quantiles
        cut = tl.maximum(0, count - tl.maximum(1, longs))
        return cut, count, tl.minimum(cut, shorts)
    if top_k != 0:
        start, stop = 0, tl.minimum(top_k, count)
    elif pct > 0.0:
        start, stop = 0, libdevice.ceil(count.to(tl.float64) * pct).to(tl.int32)
    elif count >= quantiles:
        start = (group * count + quantiles - 1) // quantiles
        stop = ((group + 1) * count + quantiles - 1) // quantiles
    elif count > 1:
        start = (group * (count - 1) + quantiles - 2) // (quantiles - 1)
        occupied = (start * (quantiles - 1)) // (count - 1) == group
        stop = start + occupied.to(tl.int32)
    else:
        start = 0
        stop = count * (group == quantiles - 1).to(tl.int32)
    return start, stop, 0


@triton.jit
def _steady_leg(
    indices, ranks, returns, width, row, day, start, stop, previous_start, previous_stop,
    previous, rebalance, r_stride_t, r_stride_n, BLOCK: tl.constexpr,
):
    inverse = libdevice.rcp_rn(tl.maximum(stop - start, 1).to(tl.float64))
    lanes = tl.arange(0, BLOCK)
    gross = tl.zeros((BLOCK,), tl.float64)
    overlap = tl.zeros((BLOCK,), tl.int32)
    for first in range(start, stop, BLOCK):
        ordinal = first + lanes
        selected = ordinal < stop
        asset = tl.load(indices + row * width + ordinal, selected, other=0)
        value = tl.load(returns + day * r_stride_t + asset * r_stride_n, selected, other=0.0).to(tl.float64)
        gross += tl.where(tl.abs(value) < float("inf"), value, 0.0)
        if rebalance & previous:
            previous_rank = tl.load(ranks + (row - 1) * width + asset, selected, other=-1)
            overlap += ((previous_rank >= previous_start) & (previous_rank < previous_stop)).to(tl.int32)
    turnover = tl.full((), 0.0, tl.float64)
    if rebalance:
        previous_size = previous_stop - previous_start
        current_size = stop - start
        denominator = tl.maximum(tl.maximum(previous_size, current_size), 1).to(tl.float64)
        common_weight = libdevice.div_rn(tl.sum(overlap, 0).to(tl.float64), denominator)
        traded = ((current_size > 0).to(tl.float64) + (previous_size > 0).to(tl.float64)
                  - 2.0 * common_weight)
        turnover = tl.maximum(traded, 0.0)
    return tl.sum(gross, 0) * inverse, turnover


@triton.jit(
    do_not_specialize=(
        "width", "time", "period", "first_day", "has_halo", "rank_rows", "out_groups",
        "quantiles", "top_k", "pct", "long_bps", "short_bps", "sparse_returns", "r_stride_t", "r_stride_n",
    ),
    do_not_specialize_on_alignment=("indices", "counts", "ranks", "returns", "gross", "turnover"),
)
def _steady_portfolio(
    indices, counts, ranks, returns, gross, turnover,
    width: tl.int64, time: tl.int64, period: tl.int64, first_day: tl.int64, has_halo: tl.int32,
    rank_rows: tl.int64, out_groups: tl.int64, quantiles: tl.int32, top_k: tl.int32, pct: tl.float64,
    long_bps: tl.int32, short_bps: tl.int32, sparse_returns: tl.int32, r_stride_t: tl.int64, r_stride_n: tl.int64,
    COMBINED: tl.constexpr, BLOCK: tl.constexpr,
):
    rules = (quantiles, top_k, pct, long_bps, short_bps)
    local_day = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    day = first_day + local_day
    rebalance = (local_day % period) == 0
    result, traded = tl.full((), 0.0, tl.float64), tl.full((), 0.0, tl.float64)
    if (sparse_returns == 0) | rebalance:
        row = batch * rank_rows + has_halo + local_day // period
        previous = day >= period
        start, stop, short_stop = _rank_ranges(tl.load(counts + row), group, rules, COMBINED)
        prev_start, prev_stop, prev_short_stop = 0, 0, 0
        if rebalance & previous:
            prev_start, prev_stop, prev_short_stop = _rank_ranges(tl.load(counts + row - 1), group, rules, COMBINED)
        result, traded = _steady_leg(
            indices, ranks, returns, width, row, day, start, stop, prev_start, prev_stop,
            previous, rebalance, r_stride_t, r_stride_n, BLOCK,
        )
        if COMBINED:
            bottom, bottom_traded = _steady_leg(
                indices, ranks, returns, width, row, day, 0, short_stop, 0, prev_short_stop,
                previous, rebalance, r_stride_t, r_stride_n, BLOCK,
            )
            result -= bottom
            traded += bottom_traded
    out = (batch * out_groups + (0 if COMBINED else group)) * time + day
    tl.store(gross + out, result)
    tl.store(turnover + out, traded)


@triton.jit
def _mask_rebalance(weight, tradable, ranks, lo, hi):
    selected = (ranks >= lo) & (ranks < hi)
    locked = tl.where(tradable, 0.0, weight)
    available = tl.maximum(0.0, 1.0 - tl.sum(locked, 0))
    new_weight = libdevice.div_rn(available, tl.maximum(hi - lo, 1).to(tl.float64))
    updated = tl.where(selected, new_weight, locked)
    return updated, tl.sum(tl.abs(updated - weight), 0)


@triton.jit
def _masked_tile(
    ranks, counts, returns, mask, state, gross, turnover, width, time, period,
    first_day, rank_rows, out_groups, rules, sparse_returns, r_stride_t,
    r_stride_n, m_stride_t, m_stride_n, group, batch, COMBINED: tl.constexpr, BLOCK: tl.constexpr,
):
    asset = tl.arange(0, BLOCK).to(tl.int64)
    valid = asset < width
    # Each group owns its previous weights for the entire time tile.
    state_group = batch * out_groups + group
    state_ptr = state + state_group * width + asset
    # Disjoint legs allow one signed weight per asset while keeping
    # locked capital and turnover reductions independent on either side.
    weight = tl.load(state_ptr, valid, other=0.0)
    out = (batch * out_groups + (0 if COMBINED else group)) * time
    for step in range(rank_rows):
        day = first_day + step * period
        row = batch * rank_rows + step
        tradable = tl.load(mask + day * m_stride_t + asset * m_stride_n, valid, other=True)
        ordinal = tl.load(ranks + row * width + asset, valid, other=-1)
        count = tl.load(counts + row)
        lo, hi, short_stop = _rank_ranges(count, group, rules, COMBINED)
        if COMBINED:
            top, traded = _mask_rebalance(tl.maximum(weight, 0.0), tradable, ordinal, lo, hi)
            bottom, bottom_traded = _mask_rebalance(tl.maximum(-weight, 0.0), tradable, ordinal, 0, short_stop)
            weight = top - bottom
            traded += bottom_traded
        else:
            weight, traded = _mask_rebalance(weight, tradable, ordinal, lo, hi)
        stop = tl.minimum(day + period, time)
        for current in range(day, stop):
            result = tl.full((), 0.0, tl.float64)
            if (sparse_returns == 0) | (current == day):
                value = tl.load(returns + current * r_stride_t + asset * r_stride_n, valid, other=0.0).to(tl.float64)
                result = tl.sum(weight * tl.where(tl.abs(value) < float("inf"), value, 0.0), 0)
            tl.store(gross + out + current, result)
            tl.store(turnover + out + current, tl.where(current == day, traded, 0.0))
    tl.store(state_ptr, weight, valid)


@triton.jit(
    do_not_specialize=(
        "width", "time", "period", "first_day", "rank_rows", "out_groups", "quantiles",
        "top_k", "pct", "long_bps", "short_bps", "sparse_returns", "r_stride_t", "r_stride_n", "m_stride_t", "m_stride_n",
    ),
    do_not_specialize_on_alignment=("ranks", "counts", "returns", "mask", "state", "gross", "turnover"),
)
def _masked_portfolio(
    ranks, counts, returns, mask, state, gross, turnover,
    width: tl.int64, time: tl.int64, period: tl.int64, first_day: tl.int64, rank_rows: tl.int64,
    out_groups: tl.int64, quantiles: tl.int32, top_k: tl.int32, pct: tl.float64,
    long_bps: tl.int32, short_bps: tl.int32, sparse_returns: tl.int32,
    r_stride_t: tl.int64, r_stride_n: tl.int64, m_stride_t: tl.int64, m_stride_n: tl.int64,
    COMBINED: tl.constexpr,
):
    rules = (quantiles, top_k, pct, long_bps, short_bps)
    group = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    if width <= 128:
        _masked_tile(
            ranks, counts, returns, mask, state, gross, turnover, width, time, period,
            first_day, rank_rows, out_groups, rules, sparse_returns, r_stride_t,
            r_stride_n, m_stride_t, m_stride_n, group, batch, COMBINED, 128,
        )
    elif width <= 1024:
        _masked_tile(
            ranks, counts, returns, mask, state, gross, turnover, width, time, period,
            first_day, rank_rows, out_groups, rules, sparse_returns, r_stride_t,
            r_stride_n, m_stride_t, m_stride_n, group, batch, COMBINED, 1024,
        )
    else:
        # The host routes strided long/short panels through the wide kernel.
        # Unit column strides keep the 4096-name reduction register-resident.
        _masked_tile(
            ranks, counts, returns, mask, state, gross, turnover, width, time, period,
            first_day, rank_rows, out_groups, rules, sparse_returns, r_stride_t,
            1 if COMBINED else r_stride_n, m_stride_t, 1 if COMBINED else m_stride_n,
            group, batch, COMBINED, 4096,
        )


@triton.jit
def _wide_masked_steps(
    ranks, counts, returns, mask, state, gross, turnover, weights,
    width, time, period, first_day, rank_rows, out_groups, state_groups,
    quantiles, top_k, pct, long_bps, short_bps, sparse_returns,
    r_stride_t, r_stride_n, m_stride_t, m_stride_n, COMBINED: tl.constexpr, BLOCK: tl.constexpr,
):
    rules = (quantiles, top_k, pct, long_bps, short_bps)
    group = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    state_group = batch * state_groups + group
    state_ptr = state + state_group * width
    out = (batch * out_groups + (0 if COMBINED else group)) * time

    for step in range(rank_rows):
        day = first_day + step * period
        row = batch * rank_rows + step
        count = tl.load(counts + row)
        lo_top, hi_top, hi_bot = _rank_ranges(count, group, rules, COMBINED)

        locked_top = tl.zeros((BLOCK,), tl.float64)
        locked_bot = tl.zeros((BLOCK,), tl.float64)
        for col_start in range(0, width, BLOCK):
            asset = col_start + lanes
            valid = asset < width
            tradable = tl.load(mask + day * m_stride_t + asset * m_stride_n, valid, other=True)
            w_top = tl.load(state_ptr + asset, valid, other=0.0)
            locked_top += tl.where(tradable, 0.0, w_top)
            if COMBINED:
                w_bot = tl.load(state_ptr + width + asset, valid, other=0.0)
                locked_bot += tl.where(tradable, 0.0, w_bot)

        avail_top = tl.maximum(0.0, 1.0 - tl.sum(locked_top, 0))
        new_w_top = libdevice.div_rn(avail_top, tl.maximum(hi_top - lo_top, 1).to(tl.float64))
        new_w_bot = tl.full((), 0.0, tl.float64)
        if COMBINED:
            avail_bot = tl.maximum(0.0, 1.0 - tl.sum(locked_bot, 0))
            new_w_bot = libdevice.div_rn(avail_bot, tl.maximum(hi_bot, 1).to(tl.float64))

        traded_acc = tl.zeros((BLOCK,), tl.float64)
        gross_day_acc = tl.zeros((BLOCK,), tl.float64)
        for col_start in range(0, width, BLOCK):
            asset = col_start + lanes
            valid = asset < width
            tradable = tl.load(mask + day * m_stride_t + asset * m_stride_n, valid, other=True)
            ordinal = tl.load(ranks + row * width + asset, valid, other=-1)
            old_top = tl.load(state_ptr + asset, valid, other=0.0)
            sel_top = (ordinal >= lo_top) & (ordinal < hi_top)
            upd_top = tl.where(sel_top, new_w_top, tl.where(tradable, 0.0, old_top))
            tl.store(state_ptr + asset, upd_top, valid)
            traded_acc += tl.abs(upd_top - old_top)
            weight = upd_top
            if COMBINED:
                old_bot = tl.load(state_ptr + width + asset, valid, other=0.0)
                sel_bot = (ordinal >= 0) & (ordinal < hi_bot)
                upd_bot = tl.where(sel_bot, new_w_bot, tl.where(tradable, 0.0, old_bot))
                tl.store(state_ptr + width + asset, upd_bot, valid)
                traded_acc += tl.abs(upd_bot - old_bot)
                weight = upd_top - upd_bot
            if weights is not None:
                tl.store(weights + row * width + asset, weight, valid)
            else:
                value = tl.load(returns + day * r_stride_t + asset * r_stride_n, valid, other=0.).to(tl.float64)
                gross_day_acc += weight * tl.where(tl.abs(value) < float("inf"), value, 0.)

        if weights is None:
            tl.store(gross + out + day, tl.sum(gross_day_acc, 0))
        tl.store(turnover + out + day, tl.sum(traded_acc, 0))

        if weights is None:
            stop = tl.minimum(day + period, time)
            for current in range(day + 1, stop):
                result = tl.full((), 0.0, tl.float64)
                if sparse_returns == 0:
                    acc = tl.zeros((BLOCK,), tl.float64)
                    for col_start in range(0, width, BLOCK):
                        asset = col_start + lanes
                        valid = asset < width
                        weight = tl.load(state_ptr + asset, valid, other=0.0)
                        if COMBINED:
                            weight = weight - tl.load(state_ptr + width + asset, valid, other=0.0)
                        ret_val = tl.load(returns + current * r_stride_t + asset * r_stride_n, valid, other=0.0).to(tl.float64)
                        acc += weight * tl.where(tl.abs(ret_val) < float("inf"), ret_val, 0.0)
                    result = tl.sum(acc, 0)
                tl.store(gross + out + current, result)
                tl.store(turnover + out + current, 0.0)


@triton.jit(
    do_not_specialize=(
        "width", "time", "period", "first_day", "rank_rows", "out_groups", "state_groups",
        "quantiles", "top_k", "pct", "long_bps", "short_bps", "sparse_returns", "r_stride_t", "r_stride_n", "m_stride_t", "m_stride_n",
    ),
    do_not_specialize_on_alignment=("ranks", "counts", "returns", "mask", "state", "gross", "turnover"),
)
def _wide_masked_portfolio(
    ranks, counts, returns, mask, state, gross, turnover,
    width: tl.int64, time: tl.int64, period: tl.int64, first_day: tl.int64, rank_rows: tl.int64,
    out_groups: tl.int64, state_groups: tl.int64, quantiles: tl.int32, top_k: tl.int32, pct: tl.float64,
    long_bps: tl.int32, short_bps: tl.int32, sparse_returns: tl.int32,
    r_stride_t: tl.int64, r_stride_n: tl.int64, m_stride_t: tl.int64, m_stride_n: tl.int64,
    COMBINED: tl.constexpr, BLOCK: tl.constexpr,
):
    _wide_masked_steps(
        ranks, counts, returns, mask, state, gross, turnover, None,
        width, time, period, first_day, rank_rows, out_groups, state_groups,
        quantiles, top_k, pct, long_bps, short_bps, sparse_returns,
        r_stride_t, r_stride_n, m_stride_t, m_stride_n, COMBINED, BLOCK,
    )


@triton.jit(
    do_not_specialize=("width", "time", "period", "first_day", "rank_rows", "quantiles", "top_k",
                       "pct", "long_bps", "short_bps", "m_stride_t", "m_stride_n"),
    do_not_specialize_on_alignment=("ranks", "counts", "mask", "state", "weights", "turnover"),
)
def _wide_weights(
    ranks, counts, mask, state, weights, turnover,
    width: tl.int64, time: tl.int64, period: tl.int64, first_day: tl.int64, rank_rows: tl.int64,
    quantiles: tl.int32, top_k: tl.int32, pct: tl.float64, long_bps: tl.int32, short_bps: tl.int32,
    m_stride_t: tl.int64, m_stride_n: tl.int64, COMBINED: tl.constexpr, BLOCK: tl.constexpr,
):
    # Only rebalance decisions depend on previous holdings, including locks.
    _wide_masked_steps(
        ranks, counts, None, mask, state, None, turnover, weights,
        width, time, period, first_day, rank_rows, 1, 2 if COMBINED else 1,
        quantiles, top_k, pct, long_bps, short_bps, 0,
        0, 0, m_stride_t, m_stride_n, COMBINED, BLOCK,
    )


@triton.jit(
    do_not_specialize=("width", "time", "period", "first_day", "rank_rows", "r_stride_t", "r_stride_n"),
    do_not_specialize_on_alignment=("weights", "returns", "gross", "turnover"),
)
def _wide_daily_returns(
    weights, returns, gross, turnover,
    width: tl.int64, time: tl.int64, period: tl.int64, first_day: tl.int64, rank_rows: tl.int64,
    r_stride_t: tl.int64, r_stride_n: tl.int64, BLOCK: tl.constexpr,
):
    # One program per holding day. Keep the original column order and sum tree.
    offset = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    day = first_day + offset
    row = batch * rank_rows + offset // period
    lanes = tl.arange(0, BLOCK).to(tl.int64)
    acc = tl.zeros((BLOCK,), tl.float64)
    for col_start in range(0, width, BLOCK):
        asset = col_start + lanes
        valid = asset < width
        weight = tl.load(weights + row * width + asset, valid, other=0.)
        value = tl.load(returns + day * r_stride_t + asset * r_stride_n, valid, other=0.).to(tl.float64)
        acc += weight * tl.where(tl.abs(value) < float("inf"), value, 0.)
    tl.store(gross + batch * time + day, tl.sum(acc, 0))
    if offset % period != 0:
        tl.store(turnover + batch * time + day, 0.)


KERNELS = (_inverse_ranks, _steady_portfolio, _masked_portfolio)
WIDE_KERNELS = (_wide_masked_portfolio,)
