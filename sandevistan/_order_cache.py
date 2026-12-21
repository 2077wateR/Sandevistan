"""Lossless, device-local factor statistics and masked ordinal ranks for Studio."""

import triton
import triton.language as tl


def order_bytes(count, days, width):
    # uint16 ordinal + 1 (zero denotes ineligible), FP64 IC, Rank IC and eligible count.
    return count * days * (2 * width + 24)


def fits(count, days, width, available):
    return (0 < count <= 4096 and 0 < days and 1 < width <= 8192
            and order_bytes(count, days, width) <= min(3 << 30, available // 2))


@triton.jit
def save_orders(ids, saved, stats, ranks, counts, ic, ric, days: tl.int64, width: tl.int64,
                first: tl.int64, BLOCK: tl.constexpr):
    day = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    src = group * tl.num_programs(0) + day
    dst = tl.load(ids + group).to(tl.int64) * days + first + day
    tl.store(stats + 3 * dst, tl.load(counts + src))
    tl.store(stats + 3 * dst + 1, tl.load(ic + src))
    tl.store(stats + 3 * dst + 2, tl.load(ric + src))
    for col in range(0, width, BLOCK):
        i = col + tl.arange(0, BLOCK)
        ordinal = tl.load(ranks + src * width + i, i < width, other=-1)
        tl.store(saved + dst * width + i, ordinal + 1, i < width)


@triton.jit
def load_orders(ids, saved, stats, ranks, counts, ic, ric, days: tl.int64, width: tl.int64,
                period: tl.int64, rows: tl.int64, first: tl.int64, BLOCK: tl.constexpr):
    day = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    src = tl.load(ids + group).to(tl.int64) * days + first + day
    dst = group * tl.num_programs(0) + day
    tl.store(ic + dst, tl.load(stats + 3 * src + 1))
    tl.store(ric + dst, tl.load(stats + 3 * src + 2))
    if (day + first) % period == 0:
        row = group * rows + day // period
        tl.store(counts + row, tl.load(stats + 3 * src).to(tl.int32))
        for col in range(0, width, BLOCK):
            i = col + tl.arange(0, BLOCK)
            code = tl.load(saved + src * width + i, i < width, other=0)
            tl.store(ranks + row * width + i, code.to(tl.int32) - 1, i < width)
