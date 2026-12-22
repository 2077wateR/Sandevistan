"""FP64 cross-sectional reductions and bounded CUDA ridge regressions."""

from dataclasses import dataclass
from os import getenv
from threading import Lock

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .epilogue import EPILOGUE_ARGS, IDENTITY_EPILOGUE, _finish, _finish_as


# Gluon renamed its CTA barrier in Triton 3.7. Both defaults synchronize one CTA.
_cta_barrier = getattr(gl, "barrier", None) or getattr(gl, "thread_barrier", None)
_HAS_GLUON_RANK = _cta_barrier is not None and hasattr(gl, "num_warps") and hasattr(gl, "gather")

# An 8192-element rank block can spill registers with 16 warps on Triton 3.7–3.9.
# Keep the original geometry for smaller blocks and for Spearman.
_NEW_RANK_LAYOUT = triton.__version__.startswith(("3.7.", "3.8.", "3.9."))

# Keep wide average-tie bitonic rank spill-free on the 3.8 compiler.
_AVERAGE_GROUP = gl.constexpr(8 if triton.__version__.startswith("3.8.") else 4)

_ROW_LOCK = Lock()
_ROW_TILE = tl.constexpr(4096)
_COMPACT_ROW_TILE = tl.constexpr(256)
_OLS_ELEMENTS = 4 * 1024 * 1024
_GROUP_ELEMENTS = 512 * 1024
_RANK_TILE_LIMIT = tl.constexpr(8192)
_RANK_RADIX_MIN_WIDTH = 1025
# Bound the temporary sort and scan buffers on backends without Gluon rank.
_FALLBACK_RANK_ELEMENTS = 64 * 1024
_RANK_RADIX_WORKSPACE_LIMIT = 32 * 1024**2
_RANK_RADIX_LOCK = Lock()
_RANK_RADIX_WORKSPACES = {}


@triton.jit
def _median(values, count, cols):
    ordered = tl.sort(values, descending=False)
    lower = tl.maximum((count - 1) // 2, 0)
    upper = count // 2
    lo = tl.sum(tl.where(cols == lower, ordered, 0.0), axis=0).to(tl.float64)
    hi = tl.sum(tl.where(cols == upper, ordered, 0.0), axis=0).to(tl.float64)
    return tl.where(count > 0, (lo + hi) * 0.5, 0.0)


@triton.jit
def _mad_row(src, dst, N, n, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(src + cols.to(tl.int64), mask, other=float("inf"))
    valid = tl.abs(x) < float("inf")
    count = tl.sum(valid.to(tl.int32), 0)
    middle = _median(tl.where(valid, x, float("inf")), count, cols)
    x64 = x.to(tl.float64)
    deviations = tl.where(valid, tl.abs(x64 - middle), float("inf"))
    mad = _median(deviations, count, cols)
    clipped = tl.clamp(x64, middle - n * mad, middle + n * mad)
    value = tl.where(valid, tl.where(mad > 0.0, clipped, x64), float("nan"))
    tl.store(dst + cols.to(tl.int64), value.to(tl.float32), mask)


@triton.jit(do_not_specialize=("N", "n"), do_not_specialize_on_alignment=("x", "out"))
def _cs_mad_kernel(x, out, N: tl.int64, n: tl.float64):
    offset = tl.program_id(0).to(tl.int64) * N
    if N <= _COMPACT_ROW_TILE:
        _mad_row(x + offset, out + offset, N, n, _COMPACT_ROW_TILE)
    else:
        _mad_row(x + offset, out + offset, N, n, _ROW_TILE)


@triton.jit(do_not_specialize=("N", "n"), do_not_specialize_on_alignment=("x", "out"))
def _cs_sigma_kernel(x, out, N: tl.int64, n: tl.float64, BLOCK: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * N
    cols = tl.arange(0, BLOCK).to(tl.int64)
    fsum = tl.zeros((BLOCK,), tl.float64)
    count = tl.zeros((BLOCK,), tl.int32)
    for start in range(0, N, BLOCK):
        lane = start + cols
        value = tl.load(x + offset + lane, lane < N, other=float("nan")).to(tl.float64)
        valid = tl.abs(value) < float("inf")
        fsum += tl.where(valid, value, 0.0)
        count += valid.to(tl.int32)
    divisor = tl.maximum(tl.sum(count, 0), 1).to(tl.float64)
    mean = tl.sum(fsum, 0) / divisor
    squares = tl.zeros((BLOCK,), tl.float64)
    for start in range(0, N, BLOCK):
        lane = start + cols
        value = tl.load(x + offset + lane, lane < N, other=float("nan")).to(tl.float64)
        delta = tl.where(tl.abs(value) < float("inf"), value - mean, 0.0)
        squares += delta * delta
    sigma = tl.sqrt(tl.sum(squares, 0) / divisor)
    lower, upper = mean - n * sigma, mean + n * sigma
    for start in range(0, N, BLOCK):
        lane = start + cols
        value = tl.load(x + offset + lane, lane < N, other=float("nan")).to(tl.float64)
        clipped = tl.where(sigma > 0.0, tl.clamp(value, lower, upper), value)
        result = tl.where(tl.abs(value) < float("inf"), clipped, float("nan"))
        tl.store(out + offset + lane, result.to(tl.float32), lane < N)


@triton.jit(
    do_not_specialize=("N", "T", "a", "x_batch", *EPILOGUE_ARGS),
    do_not_specialize_on_alignment=("x", "coefficients", "out"),
)
def _cs_scale_kernel(x, coefficients, out, N: tl.int64, T: tl.int64, a: tl.float64, x_batch: tl.int64,
                     epilogue_scale: tl.float64, epilogue_bias: tl.float64, epilogue_flags: tl.int32,
                     BLOCK: tl.constexpr, PARAMETER: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    batch, day = row // T, row % T
    src = x + batch * x_batch + day * N
    dst = out + row * N
    if PARAMETER:
        a = tl.load(coefficients + batch)
    cols = tl.arange(0, BLOCK).to(tl.int64)
    totals = tl.zeros((BLOCK,), tl.float64)
    for start in range(0, N, BLOCK):
        lane = start + cols
        item = tl.load(src + lane, lane < N, other=0.0).to(tl.float64)
        magnitude = tl.abs(item)
        totals += tl.where(magnitude < float("inf"), magnitude, 0.0)
    norm = tl.sum(totals, 0)
    inverse = 1.0 / tl.where(norm > 0.0, norm, 1.0)
    for start in range(0, N, BLOCK):
        lane = start + cols
        item = tl.load(src + lane, lane < N, other=0.0).to(tl.float64)
        value = tl.where((norm > 0.0) & (tl.abs(item) < float("inf")), (item * inverse) * a, float("nan"))
        value = _finish_as(value, epilogue_scale, epilogue_bias, epilogue_flags, out.dtype.element_ty)
        tl.store(dst + lane, value, lane < N)


@gluon.jit
def _scan_min(a, b):
    return gl.minimum(a, b)


@gluon.jit
def _scan_max(a, b):
    return gl.maximum(a, b)


@gluon.jit
def _rank_xor(a, b):
    return a ^ b


@gluon.jit
def _compare_swap(data, lanes, descending, BIT: gl.constexpr, LOG: gl.constexpr):
    # Reducing a two-element axis with XOR exchanges each element with its peer.
    peer = data ^ gl.reduce(data, LOG - 1 - BIT, _rank_xor, keep_dims=True)
    right = ((lanes >> BIT) & 1) != 0
    return gl.where((data > peer) != (descending ^ right), peer, data)


@gluon.jit
def _rank_bitonic_sort(keys, cols, LOG: gl.constexpr):
    shape: gl.constexpr = [2] * LOG if LOG else [1]
    data = gl.reshape(keys, shape)
    lanes = gl.reshape(cols, shape)
    for stage in gl.static_range(1, LOG + 1):
        descending = ((lanes >> stage) & 1) != 0
        for step in gl.static_range(stage):
            data = _compare_swap(data, lanes, descending, stage - 1 - step, LOG)
    return gl.reshape(data, (2**LOG,))


@gluon.jit
def _rank_keys(values, eligible):
    # Both signed zeros use the same key, and discarded keys sort last.
    bits = values.to(gl.uint32, bitcast=True)
    bits = gl.where(bits == 0x80000000, 0, bits)
    keys = gl.where(bits < 0x80000000, bits ^ 0x80000000, ~bits)
    return gl.where(eligible, keys, 0xffffffff)


@gluon.jit
def _sort_rank_row(values, eligible, cols, LOG: gl.constexpr):
    # The original column is the secondary key for stable bitonic sorting.
    keys = _rank_keys(values, eligible)
    ordered = _rank_bitonic_sort((keys.to(gl.uint64) << 32) | cols.to(gl.uint64), cols, LOG)
    return (ordered >> 32).to(gl.uint32), ordered.to(gl.int32)


@gluon.jit
def _rank_or_and(or_a, and_a, or_b, and_b):
    return or_a | or_b, and_a & and_b


@gluon.jit
def _rank_add(a, b):
    return a + b


@gluon.jit
def _radix_warp_counts(digit, lane):
    # Ballots give lanes 0..15 the histogram for the warp's 16 buckets.
    return gl.inline_asm_elementwise(
        """
        {
          .reg .pred p;
          .reg .b32 bit, mask;
          .reg .b32 b<4>;
          and.b32 bit, $1, 1;
          setp.ne.u32 p, bit, 0;
          vote.sync.ballot.b32 b0, p, 0xffffffff;
          and.b32 bit, $1, 2;
          setp.ne.u32 p, bit, 0;
          vote.sync.ballot.b32 b1, p, 0xffffffff;
          and.b32 bit, $1, 4;
          setp.ne.u32 p, bit, 0;
          vote.sync.ballot.b32 b2, p, 0xffffffff;
          and.b32 bit, $1, 8;
          setp.ne.u32 p, bit, 0;
          vote.sync.ballot.b32 b3, p, 0xffffffff;
          and.b32 bit, $2, 1;
          setp.eq.u32 p, bit, 0;
          @p not.b32 b0, b0;
          and.b32 bit, $2, 2;
          setp.eq.u32 p, bit, 0;
          @p not.b32 b1, b1;
          and.b32 bit, $2, 4;
          setp.eq.u32 p, bit, 0;
          @p not.b32 b2, b2;
          and.b32 bit, $2, 8;
          setp.eq.u32 p, bit, 0;
          @p not.b32 b3, b3;
          lop3.b32 mask, b0, b1, b2, 0x80;
          and.b32 mask, mask, b3;
          popc.b32 $0, mask;
        }
        """,
        constraints="=r,r,r", args=[digit, lane], dtype=gl.int32, is_pure=True, pack=1,
    )


@gluon.jit
def _radix_warp_shuffle(values, lanes):
    return gl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        constraints="=r,r,r", args=[values, lanes], dtype=gl.int32, is_pure=True, pack=1,
    )


@gluon.jit
def _radix_bucket_bases(totals):
    # Only lanes 0..15 are read, so four steps cover the entire histogram.
    return gl.inline_asm_elementwise(
        """
        {
          .reg .pred p;
          .reg .b32 sum, prev;
          shfl.sync.up.b32 prev|p, $1, 1, 0, 0xffffffff;
          mov.b32 sum, $1;
          @p add.u32 sum, sum, prev;
          shfl.sync.up.b32 prev|p, sum, 2, 0, 0xffffffff;
          @p add.u32 sum, sum, prev;
          shfl.sync.up.b32 prev|p, sum, 4, 0, 0xffffffff;
          @p add.u32 sum, sum, prev;
          shfl.sync.up.b32 prev|p, sum, 8, 0, 0xffffffff;
          @p add.u32 sum, sum, prev;
          sub.u32 $0, sum, $1;
        }
        """,
        constraints="=r,r", args=[totals], dtype=gl.int32, is_pure=True, pack=1,
    )


@gluon.jit
def _radix_stable_destination(digit, preceding_buckets, through_warp):
    # Remove this lane and all later matching lanes from the inclusive count.
    return gl.inline_asm_elementwise(
        """
        {
          .reg .b32 peers, tail, base;
          match.any.sync.b32 peers, $1, 0xffffffff;
          mov.u32 tail, %lanemask_ge;
          and.b32 peers, peers, tail;
          popc.b32 tail, peers;
          add.u32 base, $2, $3;
          sub.u32 $0, base, tail;
        }
        """,
        constraints="=r,r,r,r", args=[digit, preceding_buckets, through_warp],
        dtype=gl.int32, is_pure=True, pack=1,
    )


@gluon.jit
def _radix_positions(digit, cols, BLOCK: gl.constexpr):
    shape: gl.constexpr = (BLOCK // 32, 32)
    grouped_shape: gl.constexpr = (BLOCK // 32, 2, 4, 4)
    scan_layout: gl.constexpr = gl.BlockedLayout([1, 1], [8, 4], [gl.num_warps(), 1], [1, 0])
    digit = gl.reshape(digit, shape)
    lanes = gl.reshape(cols & 31, shape)
    counts = _radix_warp_counts(digit, lanes)
    shift = (lanes & 3) << 4
    packed_with_duplicate = gl.sum(gl.reshape(counts.to(gl.uint64) << shift, grouped_shape), 3)
    packed = gl.max(packed_with_duplicate, 1)
    # Scan the four packed bucket groups across logical warps, instead of
    # scanning every element four times. Counts fit in 16 bits without carries.
    prefix = gl.associative_scan(gl.convert_layout(packed, scan_layout), 0, _rank_add)
    prefix = gl.convert_layout(prefix, packed.type.layout)
    prefix = prefix[:, None, :] + gl.zeros_like(packed_with_duplicate)
    shifted = prefix[:, :, :, None] >> gl.reshape(shift, grouped_shape)
    inclusive = gl.reshape((shifted & 0xffff).to(gl.int32), shape)
    through_warp = _radix_warp_shuffle(inclusive, digit)
    last_warp = gl.reshape(cols >= BLOCK - 32, shape)
    totals = gl.sum(gl.where(last_warp, inclusive, 0), 0)
    bases = _radix_bucket_bases(totals)
    preceding_buckets = _radix_warp_shuffle(bases[None, :], digit)
    return gl.reshape(_radix_stable_destination(digit, preceding_buckets, through_warp), (BLOCK,))


@gluon.jit
def _sort_rank_row_radix(values, eligible, cols, keys_buf, indices_buf, BLOCK: gl.constexpr):
    keys = _rank_keys(values, eligible)
    originals = cols.to(gl.uint16)
    any_bits, all_bits = gl.reduce((keys, keys), 0, _rank_or_and)
    # A uniform digit remains uniform under all previous stable permutations.
    variable_bits = any_bits ^ all_bits
    slot = 0
    for shift in range(0, 32, 4):
        if ((variable_bits >> shift) & 0xf) != 0:
            digit = (keys >> shift) & 0xf
            dst = _radix_positions(digit, cols, BLOCK)
            keys_slot = keys_buf + slot * BLOCK
            indices_slot = indices_buf + slot * BLOCK
            gl.store(keys_slot + dst, keys, cache_modifier=".cg")
            gl.store(indices_slot + dst, originals, cache_modifier=".cg")
            _cta_barrier()
            keys = gl.load(keys_slot + cols, volatile=True)
            originals = gl.load(indices_slot + cols, volatile=True)
            slot ^= 1
    # A later row or the other Spearman operand may reuse the same slots.
    _cta_barrier()
    return keys, originals.to(gl.int32), keys_buf + (slot ^ 1) * BLOCK, variable_bits != 0


@gluon.jit
def _average_rank_twice(keys, cols, BLOCK: gl.constexpr):
    prev = gl.gather(keys, gl.maximum(cols - 1, 0), axis=0)
    following = gl.gather(keys, gl.minimum(cols + 1, BLOCK - 1), axis=0)
    return _average_rank_twice_from_neighbors(keys, prev, following, cols, BLOCK)


@gluon.jit
def _average_rank_twice_from_neighbors(keys, prev, following, cols, BLOCK: gl.constexpr):
    low = gl.associative_scan(gl.where(keys != prev, cols, 0), 0, _scan_max)
    high = gl.associative_scan(
        gl.where((keys != following) | (cols == BLOCK - 1), cols, BLOCK), 0, _scan_min, reverse=True,
    )
    return low + high + 2


@gluon.jit
def _average_rank_twice_radix(keys, sorted_keys, written, cols, BLOCK: gl.constexpr):
    ranks = gl.full(cols.shape, BLOCK + 1, gl.int32, cols.type.layout)
    if written:
        # The last active pass already left sorted keys in the CTA's L2 slot.
        prev = gl.load(sorted_keys + gl.maximum(cols - 1, 0), volatile=True)
        following = gl.load(sorted_keys + gl.minimum(cols + 1, BLOCK - 1), volatile=True)
        ranks = _average_rank_twice_from_neighbors(keys, prev, following, cols, BLOCK)
    return ranks


@gluon.jit
def _store_rank_row(
    dst, N, ranks, keys, original, epilogue_scale, epilogue_bias, epilogue_flags,
):
    eligible = keys != 0xffffffff
    count = gl.maximum(gl.sum(eligible.to(gl.int32), 0), 1).to(gl.float32)
    percentile = gl.where(eligible, gl.div_rn(ranks, count), float("nan"))
    value = _finish(percentile, epilogue_scale, epilogue_bias, epilogue_flags)
    gl.store(dst + original, value, original < N)


@gluon.jit(
    do_not_specialize=("N", "row_stride", "col_stride", *EPILOGUE_ARGS),
    do_not_specialize_on_alignment=("x", "out"),
)
def _cs_rank_kernel(
    x, out, N: gl.int64, row_stride: gl.int64, col_stride: gl.int64,
    epilogue_scale: gl.float64, epilogue_bias: gl.float64, epilogue_flags: gl.int32,
    LOG: gl.constexpr, AVERAGE: gl.constexpr,
):
    BLOCK: gl.constexpr = 2**LOG
    group: gl.constexpr = _AVERAGE_GROUP if AVERAGE and BLOCK == 8192 else 4
    layout: gl.constexpr = gl.BlockedLayout([group], [32], [gl.num_warps()], [0])
    row = gl.program_id(0).to(gl.int64)
    cols = gl.arange(0, BLOCK, layout=layout)
    values = gl.load(x + row * row_stride + cols * col_stride, cols < N, other=float("nan"))
    if AVERAGE:
        valid = gl.abs(values) < float("inf")
    else:
        valid = values == values
    keys, original = _sort_rank_row(values, valid, cols, LOG)
    if AVERAGE:
        ranks = _average_rank_twice(keys, cols, BLOCK).to(gl.float32) * 0.5
    else:
        ranks = (cols + 1).to(gl.float32)
    _store_rank_row(out + row * N, N, ranks, keys, original, epilogue_scale, epilogue_bias, epilogue_flags)


@gluon.jit(
    do_not_specialize=("rows", "N", "row_stride", "col_stride", *EPILOGUE_ARGS),
    do_not_specialize_on_alignment=("x", "out"),
)
def _cs_rank_radix_kernel(
    x, out, rows: gl.int64, N: gl.int64, row_stride: gl.int64, col_stride: gl.int64,
    epilogue_scale: gl.float64, epilogue_bias: gl.float64, epilogue_flags: gl.int32,
    keys_buf, indices_buf, BLOCK: gl.constexpr, AVERAGE: gl.constexpr,
):
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    cols = gl.arange(0, BLOCK, layout=layout)
    for row in range(pid.to(gl.int64), rows, gl.num_programs(0)):
        values = gl.load(x + row * row_stride + cols * col_stride, cols < N, other=float("nan"))
        if AVERAGE:
            valid = gl.abs(values) < float("inf")
        else:
            valid = values == values
        keys, original, sorted_keys, written = _sort_rank_row_radix(
            values, valid, cols, keys_buf + pid * (2 * BLOCK), indices_buf + pid * (2 * BLOCK), BLOCK,
        )
        if AVERAGE:
            ranks = _average_rank_twice_radix(keys, sorted_keys, written, cols, BLOCK).to(gl.float32) * 0.5
        else:
            ranks = (cols + 1).to(gl.float32)
        _store_rank_row(
            out + row * N, N, ranks, keys, original, epilogue_scale, epilogue_bias, epilogue_flags,
        )
        # All neighbor reads must finish before the next row overwrites this slot.
        if AVERAGE:
            _cta_barrier()


@triton.jit(
    do_not_specialize=("N", *EPILOGUE_ARGS),
    do_not_specialize_on_alignment=("ordinals", "indices", "counts", "out"),
)
def _cs_rank_scatter_kernel(
    ordinals, indices, counts, out, N: tl.int64, epilogue_scale: tl.float64, epilogue_bias: tl.float64,
    epilogue_flags: tl.int32, BLOCK: tl.constexpr, AVERAGE: tl.constexpr, CANONICAL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    offset = row * N
    original = tl.load(indices + offset + cols, mask, other=0)
    count = tl.load(counts + row)
    dtype: tl.constexpr = out.dtype.element_ty
    if AVERAGE:
        rank = tl.load(ordinals + offset + cols, mask, other=float("nan")).to(dtype)
    else:
        rank = tl.where(cols < count, (cols + 1).to(dtype), float("nan"))
    divisor = tl.maximum(count, 1).to(dtype)
    if dtype == tl.float64:
        percentile = libdevice.div_rn(rank, divisor)
    else:
        percentile = tl.div_rn(rank, divisor)
    # Match the quiet NaN used by the Gluon store even on pre-3.6 backends.
    if CANONICAL:
        percentile = tl.where(cols < count, percentile, float("nan"))
    result = _finish_as(percentile, epilogue_scale, epilogue_bias, epilogue_flags, dtype)
    tl.store(out + offset + original, result, mask)


@triton.jit
def _combine_segment(sum_a, count_a, id_a, sum_b, count_b, id_b):
    same = id_a == id_b
    return tl.where(same, sum_a + sum_b, sum_b), tl.where(same, count_a + count_b, count_b), id_b


@triton.jit
def _group_row(src, dst, endpoints, indices, N, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK).to(tl.int64)
    mask = lane < N
    end = tl.load(endpoints + lane, mask, other=-1)
    indices = tl.load(indices + lane, mask, other=0).to(tl.int64)
    x = tl.load(src + indices, mask, other=float("nan")).to(tl.float64)
    valid = (end >= 0) & (tl.abs(x) < float("inf"))
    value = tl.where(valid, x, 0.0)
    prefix, counts, _ = tl.associative_scan((value, valid.to(tl.int32), end), 0, _combine_segment)
    last = tl.maximum(end, 0)
    total = tl.gather(prefix, last, axis=0)
    count = tl.gather(counts, last, axis=0)
    mean = total / tl.maximum(count, 1).to(tl.float64)
    tl.store(dst + indices, tl.where(valid, x - mean, float("nan")).to(tl.float32), mask)


@triton.jit(
    do_not_specialize=("N", "T", "start", "tile_rows"),
    do_not_specialize_on_alignment=("x", "out", "endpoints", "indices"),
)
def _cs_group_kernel(x, out, endpoints, indices, N: tl.int64, T: tl.int64, start: tl.int64, tile_rows: tl.int64):
    row = tl.program_id(0).to(tl.int64)
    batch, tile_row = row // tile_rows, row % tile_rows
    offset = (batch * T + start + tile_row) * N
    group_offset = tile_row * N
    if N <= _COMPACT_ROW_TILE:
        _group_row(x + offset, out + offset, endpoints + group_offset, indices + group_offset, N, _COMPACT_ROW_TILE)
    else:
        _group_row(x + offset, out + offset, endpoints + group_offset, indices + group_offset, N, _ROW_TILE)


KERNELS = (_cs_mad_kernel, _cs_sigma_kernel, _cs_scale_kernel, _cs_group_kernel)
RANK_KERNELS = (_cs_rank_kernel, _cs_rank_radix_kernel, _cs_rank_scatter_kernel)


@dataclass
class _RankRadixWorkspace:
    keys: torch.Tensor
    indices: torch.Tensor
    done: torch.cuda.Event
    stream: torch.cuda.Stream | None = None
    ranks: torch.Tensor | None = None


def _use_rank_radix(device, width, rows, *, spearman=False):
    if not _HAS_GLUON_RANK or not _RANK_RADIX_MIN_WIDTH <= width <= _RANK_TILE_LIMIT.value:
        return False
    algo = getenv("SANDEVISTAN_RANK_ALGO", "auto")
    if algo == "bitonic":
        return False
    if algo not in ("auto", "radix"):
        raise ValueError("SANDEVISTAN_RANK_ALGO must be auto, radix or bitonic")
    with torch.cuda.device(device):
        # Captured graphs can outlive the workspace's cross-stream fences.
        if torch.cuda.is_current_stream_capturing():
            return False
        if algo == "radix":
            return torch.cuda.get_device_capability(device) >= (8, 0)
        from ._autotune import prefer_radix

        return prefer_radix(device, width, rows, spearman=spearman)


def _launch_rank_radix(kernel, x, rows, block, *args, spearman=False, num_warps=16, **meta):
    device = x.device
    if _NEW_RANK_LAYOUT and not spearman and block == 8192 and num_warps == 16:
        num_warps = 8
    with _RANK_RADIX_LOCK, torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        width = _RANK_TILE_LIMIT.value
        # Two uint32 keys and two uint16 indices, plus two uint16 ranks for Spearman.
        slots = min(torch.cuda.get_device_properties(device).multi_processor_count * 2,
                    _RANK_RADIX_WORKSPACE_LIMIT // (16 * width))
        workspace = _RANK_RADIX_WORKSPACES.get(device)
        if workspace is None:
            workspace = _RankRadixWorkspace(
                torch.empty((slots, 2, width), device=device, dtype=torch.uint32),
                torch.empty((slots, 2, width), device=device, dtype=torch.uint16),
                torch.cuda.Event(),
            )
            _RANK_RADIX_WORKSPACES[device] = workspace
        buffers = (workspace.keys, workspace.indices)
        if spearman:
            if workspace.ranks is None:
                workspace.ranks = torch.empty((slots, 2, width), device=device, dtype=torch.uint16)
            buffers += (workspace.ranks,)
        if workspace.stream is not None and workspace.stream != stream:
            stream.wait_event(workspace.done)
        compiled = kernel[(min(rows, slots),)](
            x, *args, *buffers, BLOCK=block, num_warps=num_warps, enable_fp_fusion=False, **meta,
        )
        workspace.done.record(stream)
        workspace.stream = stream
        return compiled


def _wide_mad(x, n):
    panel = x.view(-1, x.shape[-1])
    out = torch.empty_like(panel)
    width = panel.shape[-1]
    for start in range(0, len(panel), max(1, _OLS_ELEMENTS // width)):
        stop = min(start + max(1, _OLS_ELEMENTS // width), len(panel))
        rows = panel[start:stop].double()
        valid = rows.isfinite()
        count = valid.sum(-1, keepdim=True)
        lo, hi = (count - 1).clamp_min_(0) // 2, count // 2
        ordered = rows.masked_fill(~valid, torch.inf).sort(dim=-1).values
        median = (ordered.gather(-1, lo) + ordered.gather(-1, hi)) * 0.5
        ordered = (rows - median).abs().masked_fill(~valid, torch.inf).sort(dim=-1).values
        mad = (ordered.gather(-1, lo) + ordered.gather(-1, hi)) * 0.5
        value = torch.where(mad > 0.0, rows.clamp(median - n * mad, median + n * mad), rows)
        out[start:stop] = value.masked_fill(~valid, torch.nan)
    return out.view(x.shape)


def winsorize(x, method, n):
    """Launch the row kernel or use exact GPU sorting for very wide rows."""
    width = x.shape[-1]
    if method == "mad" and width > _ROW_TILE.value:
        return _wide_mad(x, n)
    out = torch.empty_like(x)
    with _ROW_LOCK, torch.cuda.device(x.device):
        grid = (x.numel() // width,)
        if method == "mad":
            _cs_mad_kernel[grid](x, out, width, n, num_warps=16, enable_fp_fusion=False)
        else:
            _cs_sigma_kernel[grid](x, out, width, n, BLOCK=1024, num_warps=8, enable_fp_fusion=False)
    return out


def scale(x, a, *, epilogue=IDENTITY_EPILOGUE):
    t, n = x.shape[-2:]
    dynamic = isinstance(a, torch.Tensor)
    batch = a.numel() if dynamic else x.shape[0] if x.ndim == 3 else 1
    shape = (batch, t, n) if dynamic or x.ndim == 3 else (t, n)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    out = torch.empty(shape, device=x.device, dtype=dtype)
    with _ROW_LOCK, torch.cuda.device(x.device):
        _cs_scale_kernel[(batch * t,)](
            x, a if dynamic else x, out, n, t, 0.0 if dynamic else a, x.stride(0) if x.ndim == 3 else 0,
            *epilogue,
            BLOCK=1024, PARAMETER=dynamic, num_warps=8, enable_fp_fusion=False,
        )
    return out


def rank(x, *, ties, epilogue=IDENTITY_EPILOGUE):
    """Normalize sorted ranks and apply the epilogue at the scattered store."""
    t, n = x.shape
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    average = ties == "average"
    if x.dtype == torch.float64 and 4096 < n <= 8192:
        from ._shared_rank import try_factor_rank

        if try_factor_rank(x, out, average, epilogue):
            return out
    if _HAS_GLUON_RANK and n <= _RANK_TILE_LIMIT.value and x.dtype == torch.float32:
        block = max(128, triton.next_power_of_2(n))
        if t and _use_rank_radix(x.device, n, t):
            if n > 4096 and t >= 64:
                from ._shared_rank import try_factor_rank

                if try_factor_rank(x, out, average, epilogue):
                    return out
            _launch_rank_radix(
                _cs_rank_radix_kernel, x, t, block, out, t, n, *x.stride(), *epilogue, AVERAGE=average,
            )
            return out
        with _ROW_LOCK, torch.cuda.device(x.device):
            _cs_rank_kernel[(t,)](
                x, out, n, *x.stride(), *epilogue, LOG=block.bit_length() - 1, AVERAGE=average,
                num_warps=min(16, max(1, block // 128)), enable_fp_fusion=False,
            )
        return out

    if not _HAS_GLUON_RANK and n <= _RANK_TILE_LIMIT.value:
        tile = max(1, _FALLBACK_RANK_ELEMENTS // max(1, n))
        for start in range(0, t, tile):
            rows = slice(start, start + tile)
            _scatter_ranks(x[rows], out[rows], average, epilogue)
        return out
    return _scatter_ranks(x, out, average, epilogue)


def _scatter_ranks(x, out, average, epilogue):
    t, n = x.shape
    valid = x.isfinite() if average else ~x.isnan()
    if average:
        values, indices = x.masked_fill(~valid, torch.inf).sort(dim=-1)
        # Wide rows use bounded scatter tiles after the tie-boundary scans.
        cols = torch.arange(n, device=x.device, dtype=torch.int32)
        breaks = values[..., 1:] != values[..., :-1]
        edge = torch.ones_like(values[..., :1], dtype=torch.bool)
        starts = torch.where(torch.cat((edge, breaks), dim=-1), cols, 0).cummax(dim=-1).values
        ends = torch.where(torch.cat((breaks, edge), dim=-1), cols, n).flip((-1,)).cummin(dim=-1).values.flip((-1,))
        ordinals = ((starts + ends).to(x.dtype) * 0.5 + 1).masked_fill_(~values.isfinite(), torch.nan).contiguous()
    else:
        indices = x.argsort(dim=-1, stable=True)
        ordinals = None
    counts = valid.sum(dim=-1)
    with _ROW_LOCK, torch.cuda.device(x.device):
        _cs_rank_scatter_kernel[(t, triton.cdiv(n, 1024))](
            ordinals, indices.contiguous(), counts, out, n, *epilogue, BLOCK=1024, AVERAGE=average,
            CANONICAL=not _HAS_GLUON_RANK and n <= _RANK_TILE_LIMIT.value,
            num_warps=8, enable_fp_fusion=False,
        )
    return out


def _wide_group_demean(x, group_id, ordered, indices):
    # Wide rows use contiguous group slots regardless of the size of an ID.
    starts = torch.cat((torch.zeros_like(ordered[:, :1], dtype=torch.bool),
                        ordered[:, 1:] != ordered[:, :-1]), dim=-1)
    slots = starts.cumsum(dim=-1)
    slots = torch.empty_like(slots).scatter_(-1, indices, slots).expand(x.shape)
    valid = x.isfinite() & (group_id >= 0)
    values = x.double().masked_fill(~valid, 0)
    sums = values.new_zeros(values.shape).scatter_add_(-1, slots, values)
    counts = values.new_zeros(values.shape).scatter_add_(-1, slots, valid.double())
    return (values - (sums / counts.clamp_min_(1)).gather(-1, slots)).masked_fill(~valid, torch.nan).float()


def group_demean(x, group_id, *, time_tile=None):
    """Sort group metadata per time tile and reuse it across the input batch."""
    t, n = group_id.shape
    batch = x.shape[0] if x.ndim == 3 else 1
    tile = min(t, max(1, _GROUP_ELEMENTS // n)) if time_tile is None else time_tile
    out = torch.empty_like(x)
    cols = torch.arange(n, dtype=torch.int32, device=x.device)
    for start in range(0, t, tile):
        stop = min(start + tile, t)
        # The compact row kernel flattens sorted labels and permutation indices.
        labels = group_id[start:stop].contiguous()
        ordered, indices = labels.sort(dim=-1, stable=True)
        if n > _ROW_TILE.value:
            out[..., start:stop, :] = _wide_group_demean(x[..., start:stop, :], labels, ordered, indices)
            continue
        breaks = torch.cat((ordered[:, :-1] != ordered[:, 1:],
                            torch.ones_like(ordered[:, :1], dtype=torch.bool)), dim=-1)
        endpoints = torch.where(breaks, cols, n - 1).flip((-1,)).cummin(dim=-1).values.flip((-1,))
        endpoints.masked_fill_(ordered < 0, -1)
        tile_rows = stop - start
        with _ROW_LOCK, torch.cuda.device(x.device):
            _cs_group_kernel[(batch * tile_rows,)](
                x, out, endpoints, indices, n, t, start, tile_rows, num_warps=16, enable_fp_fusion=False,
            )
    return out


@triton.jit(
    do_not_specialize=("N", "K", "splits", "tiles"),
    do_not_specialize_on_alignment=("design", "partials"),
)
def _neutralize_gram_kernel(design, partials, N: tl.int64, K: tl.int64,
                            splits: tl.int64, tiles: tl.int64, BLOCK_K: tl.constexpr,
                            BLOCK_N: tl.constexpr, SPLIT_N: tl.constexpr):
    matrix = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2).to(tl.int64)
    left = tile // tiles * BLOCK_K + tl.arange(0, BLOCK_K)
    right = tile % tiles * BLOCK_K + tl.arange(0, BLOCK_K)
    design += matrix * N * K
    accum = tl.zeros((BLOCK_K, BLOCK_K), tl.float32)
    for offset in tl.static_range(0, SPLIT_N, BLOCK_N):
        samples = split * SPLIT_N + offset + tl.arange(0, BLOCK_N)
        a = tl.load(design + samples[None, :] * K + left[:, None],
                    (samples[None, :] < N) & (left[:, None] < K), other=0)
        b = tl.load(design + samples[:, None] * K + right[None, :],
                    (samples[:, None] < N) & (right[None, :] < K), other=0)
        accum = tl.dot(a, b, accum, input_precision="tf32x3")
    address = ((matrix * splits + split) * K + left[:, None]) * K + right[None, :]
    tl.store(partials + address, accum, (left[:, None] < K) & (right[None, :] < K))


def _neutralize_gram(e):
    n, k = e.shape[-2:]
    split_size, feature_tile = 256, 16
    # Keep the split reduction workspace at roughly the size of the design.
    if (e.dtype != torch.float32 or k > split_size or not e.is_cuda
            or torch.cuda.get_device_capability(e.device)[0] < 8):
        return e.mT @ e
    matrices = e.numel() // (n * k)
    splits, tiles = triton.cdiv(n, split_size), triton.cdiv(k, feature_tile)
    partials = e.new_empty((matrices, splits, k, k))
    # Scope Tensor Core precision to this kernel and keep PyTorch's global policy intact.
    with _ROW_LOCK, torch.cuda.device(e.device):
        _neutralize_gram_kernel[(matrices, splits, tiles * tiles)](
            e.contiguous(), partials, n, k, splits, tiles,
            BLOCK_K=feature_tile, BLOCK_N=32, SPLIT_N=split_size, num_warps=4,
        )
    return partials.sum(dim=1).view(*e.shape[:-2], k, k)


def _residuals(e, y, count, ridge):
    gram = _neutralize_gram(e)
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge)
    chol, info = torch.linalg.cholesky_ex(gram, check_errors=False)
    k = gram.shape[-1]
    enough = count > k
    ready = (info == 0) & enough
    fp32 = e.dtype == torch.float32
    if ridge == 0 or fp32:
        pivots = chol.diagonal(dim1=-2, dim2=-1).square()
        basis = gram.diagonal(dim1=-2, dim2=-1)
        ready &= (pivots > basis * (k * torch.finfo(e.dtype).eps)).all(-1)
    rhs = e.mT @ y
    tmp = torch.linalg.solve_triangular(chol, rhs, upper=False)
    beta = torch.linalg.solve_triangular(chol.mT, tmp, upper=True)
    residual = y - e @ beta
    ready = ready[..., None] & beta.isfinite().all(dim=-2)
    if fp32:
        ready &= residual.isfinite().all(dim=-2)
    retry = enough[..., None] & ~ready if fp32 else None
    return residual.masked_fill(~ready.unsqueeze(-2), torch.nan), retry


def _neutralize_tile(design, values, valid, ridge, *, shared=False):
    y = values.masked_fill(~valid, 0.0)
    if shared:
        mask = valid[0]
        e = design.masked_fill(~mask[..., None], 0.0)
        residual, retry = _residuals(e, y.permute(1, 2, 0), mask.sum(-1), ridge)
        return residual.permute(2, 0, 1).masked_fill(~valid, torch.nan), None if retry is None else retry.mT
    e = design.masked_fill(~valid[..., None], 0.0)
    residual, retry = _residuals(e, y.unsqueeze(-1), valid.sum(-1), ridge)
    return residual.squeeze(-1).masked_fill(~valid, torch.nan), None if retry is None else retry.squeeze(-1)


def _neutralize_shared_rows(rows, exposures, batch_tile, time_tile):
    """Compute eligibility in bounded tiles and transfer all row flags together."""
    batch, t, n = rows.shape
    exposure_ok = torch.empty((t, n), device=rows.device, dtype=torch.bool)
    shared = torch.empty((triton.cdiv(batch, batch_tile), t), device=rows.device, dtype=torch.bool)
    for start in range(0, t, time_tile):
        stop = start + time_tile
        exposure_ok[start:stop] = exposures[start:stop].isfinite().all(-1)
    mask_tile = max(1, _OLS_ELEMENTS // (batch_tile * n))
    for group, b0 in enumerate(range(0, batch, batch_tile)):
        for start in range(0, t, mask_tile):
            stop = start + mask_tile
            valid = rows[b0:b0 + batch_tile, start:stop].isfinite() & exposure_ok[start:stop]
            shared[group, start:stop] = (valid == valid[:1]).all(dim=(0, 2))
    return exposure_ok, shared.cpu()


def _design_with_intercept(design, add_intercept):
    if not add_intercept:
        return design
    intercept = design.new_ones((*design.shape[:2], 1))
    return torch.cat((design, intercept), dim=-1)


def _solve_neutralize_tile(design, values, valid, ridge, shared, target, retry_target):
    if shared is not None and shared.all():
        result, retry = _neutralize_tile(design, values, valid, ridge, shared=True)
    elif shared is not None and shared.any():
        for mask, common in ((shared, True), (~shared, False)):
            index = mask.nonzero().flatten().to(values.device)
            result, retry = _neutralize_tile(design.index_select(0, index), values.index_select(1, index),
                                              valid.index_select(1, index), ridge, shared=common)
            target.index_copy_(1, index, result.to(target.dtype))
            if retry_target is not None:
                retry_target.index_copy_(1, index, retry)
        return
    else:
        result, retry = _neutralize_tile(design, values, valid, ridge)
    target.copy_(result)
    if retry_target is not None:
        retry_target.copy_(retry)


def neutralize(x, exposures, ridge, add_intercept, *, compute_dtype="float64", reuse_gram=True):
    """Solve masked normal equations, sharing each eligible row's factorization."""
    rows = x.unsqueeze(0) if x.ndim == 2 else x
    batch, t, n = rows.shape
    k = exposures.shape[2] + int(add_intercept)
    if n <= k:
        return torch.full_like(x, torch.nan)
    if k == 0 or x.numel() == 0:
        return x.masked_fill(~x.isfinite(), torch.nan)

    fp32 = compute_dtype == "float32"
    dtype = torch.float32 if fp32 else torch.float64
    ridge = max(ridge, 1e-5) if fp32 else ridge
    batch_tile = min(batch, 8, max(1, _OLS_ELEMENTS // (n * k)))
    time_tile = min(t, 128, max(1, _OLS_ELEMENTS // (batch_tile * n * k)))
    exposure_ok, shared_rows = None, None
    if reuse_gram and batch_tile > 1:
        exposure_ok, shared_rows = _neutralize_shared_rows(rows, exposures, batch_tile, time_tile)
    output = torch.empty_like(rows)
    retry_rows = torch.empty((batch, t), dtype=torch.bool, device=x.device) if fp32 else None
    for start in range(0, t, time_tile):
        end = min(start + time_tile, t)
        panel = exposures[start:end]
        valid_exposure = panel.isfinite().all(-1) if exposure_ok is None else exposure_ok[start:end]
        design = _design_with_intercept(panel.to(dtype), add_intercept)
        for group, b0 in enumerate(range(0, batch, batch_tile)):
            b1 = min(batch, b0 + batch_tile)
            values = rows[b0:b1, start:end].to(dtype)
            valid = values.isfinite() & valid_exposure
            shared = None if shared_rows is None or b1 - b0 == 1 else shared_rows[group, start:end]
            retry_target = retry_rows[b0:b1, start:end] if fp32 else None
            _solve_neutralize_tile(design, values, valid, ridge, shared, output[b0:b1, start:end], retry_target)

    if fp32:
        # The absolute ridge can round away near a large pivot. Rebuild only
        # uncertified rows in FP64, using the same effective ridge.
        for selected in retry_rows.cpu().nonzero().split(time_tile):
            if selected.numel() == 0:
                continue
            batch_idx, time_idx = selected.to(x.device).unbind(-1)
            panel = exposures.index_select(0, time_idx).double()
            values = rows[batch_idx, time_idx].double()
            valid = values.isfinite() & panel.isfinite().all(-1)
            design = _design_with_intercept(panel, add_intercept)
            residual, _ = _neutralize_tile(design, values, valid, ridge)
            output[batch_idx, time_idx] = residual.to(output.dtype)
    return output.squeeze(0) if x.ndim == 2 else output
