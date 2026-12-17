"""Long-only close-to-close execution. One independent account per asset and grid row."""

import triton
import triton.language as tl


@triton.jit
def _execute_signals(
    Signal, Close, Terminal, Mask, Rules, Partials, Events,
    T: tl.int32, N: tl.int32, Start: tl.int32, Lag: tl.int32, Tiles: tl.int32, Stride: tl.int64,
    BLOCK: tl.constexpr, CAPTURE: tl.constexpr,
):
    tile = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    n = tile * BLOCK + tl.arange(0, BLOCK)
    live = n < N
    days = T - Start
    rules = Rules + batch * 4
    loss = tl.load(rules)
    take = tl.load(rules + 1)
    limit = tl.load(rules + 2).to(tl.int32)
    fee = tl.load(rules + 3)
    # Each account starts with one unit of cash. The cost basis includes
    # the entry fee, so an all-in buy can never borrow from another account.
    cash = tl.where(live, 1., 0.).to(tl.float64)
    basis = tl.full((BLOCK,), 0., tl.float64)
    entered = tl.full((BLOCK,), 0, tl.int32)
    pending = tl.full((BLOCK,), 0, tl.int32)
    count = tl.full((BLOCK,), 0, tl.int32)
    wins = tl.full((BLOCK,), 0, tl.int32)
    losses = tl.full((BLOCK,), 0, tl.int32)
    gains = tl.full((BLOCK,), 0., tl.float64)
    costs = tl.full((BLOCK,), 0., tl.float64)
    durations = tl.full((BLOCK,), 0, tl.int32)
    dest = Partials + batch * (2 * days + 7) * Tiles + tile
    current = tl.load(Close + Start * N + n, live, 0.).to(tl.float64)
    # No position is imported from the warm-up period.
    mark = tl.full((BLOCK,), 0., tl.float64)
    for day in range(days):
        t = Start + day
        valid = (current > 0) & (current < float("inf"))
        can = tl.load(Mask + t * N + n, live, 0).to(tl.int1) & valid
        action = tl.load(Signal + batch * Stride + (t - Lag) * N + n,
                         live & (t >= Lag), 0.)
        held = basis > 0
        age = day - entered
        # Price-triggered orders observe the same information lag as the
        # formula. An expiry is known at entry and needs no extra lag.
        observed = tl.where(Lag == 0, current, mark)
        change = (observed - basis) / tl.where(held, basis, 1.)
        stop = (loss > 0.) & (change <= -loss) & (observed > 0.)
        target = (take > 0.) & (change >= take) & (observed < float("inf"))
        expiry = (limit > 0) & (age >= limit)
        reason = tl.where(stop, 3, tl.where(target, 4, tl.where(expiry, 5, tl.where(action < 0, 2, 0))))
        # Preserve the first blocked exit. A blocked entry is never queued.
        reason = tl.where(held, tl.where(pending != 0, pending, reason), 0)
        sell = (reason != 0) & can
        buy = (~held) & (action > 0) & can
        pending = tl.where(can, 0, reason)
        if CAPTURE:
            event = tl.where(buy, 1, tl.where(sell, reason, 0))
            tl.store(Events + (batch * days + day) * N + n, event, live)

        lots = cash / (1. + fee)
        proceeds = lots * current / tl.where(held, basis, 1.)
        traded = tl.where(buy, lots, tl.where(sell, proceeds, 0.))
        net = tl.where(sell, (current * (1. - fee)) / (tl.where(held, basis, 1.) * (1. + fee)) - 1., 0.)
        count += sell.to(tl.int32)
        wins += (net > 0.).to(tl.int32)
        losses += (net < 0.).to(tl.int32)
        gains += tl.maximum(net, 0.)
        costs += tl.maximum(-net, 0.)
        durations += tl.where(sell, age, 0)
        cash = tl.where(sell, proceeds * (1. - fee), cash)
        basis = tl.where(buy, current, tl.where(sell, 0., basis))
        entered = tl.where(buy, day, entered)
        # Carry the last quote across gaps. The first fresh quote marks
        # the entire move since that price, even on resumption of trading.
        mark = tl.where(valid, current, mark)
        nxt = tl.load(Close + (t + 1) * N + n, live & (t + 1 < T), 0.).to(tl.float64)
        if t + 1 == T:
            nxt = tl.load(Terminal + n, live, 0.).to(tl.float64)
        settle = tl.where((nxt > 0.) & (nxt < float("inf")), nxt, mark)
        equity = tl.where(basis > 0., lots * settle / tl.where(basis > 0., basis, 1.), cash)
        tl.store(dest + day * Tiles, tl.sum(equity, 0))
        tl.store(dest + (days + day) * Tiles, tl.sum(traded, 0))
        current = nxt
    stats = dest + 2 * days * Tiles
    tl.store(stats, tl.sum(count, 0))
    tl.store(stats + Tiles, tl.sum(wins, 0))
    tl.store(stats + 2 * Tiles, tl.sum(losses, 0))
    tl.store(stats + 3 * Tiles, tl.sum(gains, 0))
    tl.store(stats + 4 * Tiles, tl.sum(costs, 0))
    tl.store(stats + 5 * Tiles, tl.sum(durations, 0))
    tl.store(stats + 6 * Tiles, tl.sum((basis > 0.).to(tl.int32), 0))


@triton.jit
def _signal_totals(Partials, Totals, Tiles, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, WIDTH)
    value = tl.load(Partials + row * Tiles + i, i < Tiles, 0.)
    tl.store(Totals + row, tl.sum(value, 0))


@triton.jit
def _signal_moments(Returns, Turnover, Moments, Days: tl.int32, WIDTH: tl.constexpr):
    # One fixed reduction tree per combination, independent of grid batch
    # size. The single-combination trade replay uses the very same tree.
    p = tl.program_id(0)
    offset = p.to(tl.int64) * Days + tl.arange(0, WIDTH)
    sums = tl.full((WIDTH,), 0., tl.float64)
    volumes = tl.full((WIDTH,), 0., tl.float64)
    for base in range(0, Days, WIDTH):
        valid = base + tl.arange(0, WIDTH) < Days
        sums += tl.load(Returns + offset + base, valid, 0.)
        volumes += tl.load(Turnover + offset + base, valid, 0.)
    mean = tl.sum(sums, 0) / Days
    squares = tl.full((WIDTH,), 0., tl.float64)
    for base in range(0, Days, WIDTH):
        valid = base + tl.arange(0, WIDTH) < Days
        delta = tl.load(Returns + offset + base, valid, mean) - mean
        squares += delta * delta
    tl.store(Moments + 3 * p, tl.sqrt(tl.sum(squares, 0) / tl.maximum(1, Days - 1)))
    tl.store(Moments + 3 * p + 1, mean)
    tl.store(Moments + 3 * p + 2, tl.sum(volumes, 0) / Days)
