"""NaN-strict fixed windows with runtime lengths and FP64 accumulation."""

from threading import Lock

import torch
import triton
import triton.language as tl

from .epilogue import EPILOGUE_ARGS, IDENTITY_EPILOGUE, _finish_as
from .ir import _EXTREMA_OPS, _PAIR_WINDOW_OPS
from .ops_triton import _accumulate


_LAUNCH_LOCK = Lock()
_X_SCALARS = ("T", "N", "d", "xb", "xt", "xn")
_EXTREMA_EPILOGUE_ARGS = tuple(f"{name}_{i}" for i in range(4) for name in EPILOGUE_ARGS)
_PAIR_EPILOGUE_ARGS = _EXTREMA_EPILOGUE_ARGS[:6]
_EXTREMA_TILE_ARGS = ("time_begin", "time_end", "lane_offset", "lane_blocks")


@triton.jit
def _add_compensated(total, error, tail, value):
    # Retain rounding in the correction itself when three different price
    # scales overlap across a large observation entering/leaving a window.
    total, low = _accumulate(total, 0.0, value)
    error, tail = _accumulate(error, tail, low)
    return total, error, tail


@triton.jit
def _rolling_sum_pass(x, out, T, N, d, xb, xt, xn, scale, bias, flags, BLOCK: tl.constexpr, WEIGHTED: tl.constexpr,
                      state=None, prefix=0):
    cols = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    batch = tl.program_id(1).to(tl.int64)
    mask = cols < N
    start = batch * xb + cols * xn
    total = tl.full((BLOCK,), 0.0, tl.float64)
    error = tl.full((BLOCK,), 0.0, tl.float64)
    tail = tl.full((BLOCK,), 0.0, tl.float64)
    missing = tl.zeros((BLOCK,), tl.int64)
    if WEIGHTED:
        weighted = tl.full((BLOCK,), 0.0, tl.float64)
        weighted_error = tl.full((BLOCK,), 0.0, tl.float64)
        weighted_tail = tl.full((BLOCK,), 0.0, tl.float64)
        width = d.to(tl.float64)
        normalization = 2.0 / (width * (width + 1.0))
    if state is not None:
        # Keep all low components. Recomputing from only d-1 prior observations
        # would alter the accumulated rounding error at a tile boundary.
        base = state + batch * 7 * N + cols
        total = tl.load(base, mask, 0.0)
        error = tl.load(base + N, mask, 0.0)
        tail = tl.load(base + 2 * N, mask, 0.0)
        missing = tl.load(base + 3 * N, mask, 0.0).to(tl.int64)
        weighted = tl.load(base + 4 * N, mask, 0.0)
        weighted_error = tl.load(base + 5 * N, mask, 0.0)
        weighted_tail = tl.load(base + 6 * N, mask, 0.0)
    for t in range(T):
        row = t.to(tl.int64) + prefix
        incoming = tl.load(x + start + row * xt, mask, other=0.0).to(tl.float64)
        outgoing = tl.load(x + start + (row - d) * xt, mask & (row >= d), other=0.0).to(tl.float64)
        new_valid = tl.abs(incoming) < float("inf")
        old_valid = tl.abs(outgoing) < float("inf")
        missing += (~new_valid).to(tl.int64) - (~old_valid).to(tl.int64)
        incoming = tl.where(new_valid, incoming, 0.0)
        outgoing = tl.where(old_valid, outgoing, 0.0)
        if WEIGHTED:
            # Shift every retained sample down by one weight, then append d*x.
            # Subtract the previous window sum with its low components intact.
            weighted, weighted_error, weighted_tail = _add_compensated(
                weighted, weighted_error, weighted_tail, -total,
            )
            weighted, weighted_error, weighted_tail = _add_compensated(
                weighted, weighted_error, weighted_tail, -error,
            )
            weighted, weighted_error, weighted_tail = _add_compensated(
                weighted, weighted_error, weighted_tail, -tail,
            )
            weighted, weighted_error, weighted_tail = _add_compensated(
                weighted, weighted_error, weighted_tail, width * incoming,
            )
        total, error, tail = _add_compensated(total, error, tail, -outgoing)
        total, error, tail = _add_compensated(total, error, tail, incoming)
        value = (total + error) + tail
        if WEIGHTED:
            value = ((weighted + weighted_error) + weighted_tail) * normalization
        value = tl.where((row >= d - 1) & (missing == 0), value, float("nan"))
        tl.store(out + (batch * T + t) * N + cols, _finish_as(value, scale, bias, flags, out.dtype.element_ty), mask)
    if state is not None:
        tl.store(base, total, mask)
        tl.store(base + N, error, mask)
        tl.store(base + 2 * N, tail, mask)
        tl.store(base + 3 * N, missing, mask)
        tl.store(base + 4 * N, weighted, mask)
        tl.store(base + 5 * N, weighted_error, mask)
        tl.store(base + 6 * N, weighted_tail, mask)


@triton.jit(do_not_specialize=(*_X_SCALARS, *EPILOGUE_ARGS), do_not_specialize_on_alignment=("x", "out"))
def _rolling_sum_kernel(x, out, T: tl.int64, N: tl.int64, d: tl.int64,
                        xb: tl.int64, xt: tl.int64, xn: tl.int64,
                        epilogue_scale: tl.float64, epilogue_bias: tl.float64, epilogue_flags: tl.int32,
                        BLOCK: tl.constexpr):
    _rolling_sum_pass(x, out, T, N, d, xb, xt, xn, epilogue_scale, epilogue_bias, epilogue_flags, BLOCK, False)


@triton.jit(do_not_specialize=(*_X_SCALARS, *EPILOGUE_ARGS), do_not_specialize_on_alignment=("x", "out"))
def _decay_linear_kernel(x, out, T: tl.int64, N: tl.int64, d: tl.int64,
                         xb: tl.int64, xt: tl.int64, xn: tl.int64,
                         epilogue_scale: tl.float64, epilogue_bias: tl.float64, epilogue_flags: tl.int32,
                         BLOCK: tl.constexpr):
    _rolling_sum_pass(x, out, T, N, d, xb, xt, xn, epilogue_scale, epilogue_bias, epilogue_flags, BLOCK, True)


@triton.jit(do_not_specialize=(*_X_SCALARS, *EPILOGUE_ARGS, "prefix"),
            do_not_specialize_on_alignment=("x", "out", "state"))
def _decay_block(x, out, state, prefix: tl.int64, T: tl.int64, N: tl.int64, d: tl.int64,
                 xb: tl.int64, xt: tl.int64, xn: tl.int64,
                 epilogue_scale: tl.float64, epilogue_bias: tl.float64, epilogue_flags: tl.int32,
                 BLOCK: tl.constexpr):
    _rolling_sum_pass(x, out, T, N, d, xb, xt, xn, epilogue_scale, epilogue_bias, epilogue_flags,
                      BLOCK, True, state, prefix)


@triton.jit
def _double_position(T, N, BLOCK: tl.constexpr):
    # T includes the input history. Only materialize this tile's new dates.
    blocks = tl.cdiv(N, BLOCK)
    rows = tl.num_programs(0) // blocks
    index = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    cols = (index % blocks) * BLOCK + tl.arange(0, BLOCK)
    row = index // blocks
    return batch, T - rows + row, cols, (batch * rows + row) * N + cols


@triton.jit
def _double_sum(x, out, T: tl.int64, N: tl.int64, d: tl.int64, xb: tl.int64, xt: tl.int64, xn: tl.int64,
                scale: tl.float64, bias: tl.float64, flags: tl.int32, BLOCK: tl.constexpr):
    _sum_body(x, out, T, N, d, xb, xt, xn, scale, bias, flags, BLOCK)


@triton.jit
def _sum_body(x, out, T, N, d, xb, xt, xn, scale, bias, flags, BLOCK: tl.constexpr, state=None, begin=0):
    batch, row, cols, dest = _double_position(T, N, BLOCK)
    mask = cols < N
    total = tl.zeros((BLOCK,), tl.float64)
    error = tl.zeros((BLOCK,), tl.float64)
    tail = tl.zeros((BLOCK,), tl.float64)
    valid = tl.full((BLOCK,), False, tl.int1)
    if row >= d - 1:
        valid = tl.full((BLOCK,), True, tl.int1)
        start = batch * xb + (row - d + 1) * xt + cols * xn
        if state is not None:
            base = state + start
            stride = T * N
            if begin > 0:
                total = tl.load(base, mask, 0.)
                error = tl.load(base + stride, mask, 0.)
                tail = tl.load(base + 2 * stride, mask, 0.)
                valid = tl.load(base + 3 * stride, mask, 0.) != 0.
        for i in range(begin, d):
            value = tl.load(x + start + i * xt, mask, 0.)
            valid &= tl.abs(value) < float("inf")
            total, error, tail = _add_compensated(total, error, tail, value)
        if state is not None:
            tl.store(base, total, mask)
            tl.store(base + stride, error, mask)
            tl.store(base + 2 * stride, tail, mask)
            tl.store(base + 3 * stride, valid.to(tl.float64), mask)
    result = tl.where(valid, (total + error) + tail, float("nan"))
    tl.store(out + dest, _finish_as(result, scale, bias, flags, tl.float64), mask)


@triton.jit
def _scan_position(T, N, BLOCK: tl.constexpr):
    n_tiles = tl.cdiv(N, BLOCK)
    program = tl.program_id(0).to(tl.int64)
    cols = (program % n_tiles) * BLOCK + tl.arange(0, BLOCK)
    row_batch = program // n_tiles
    batch, row = row_batch // T, row_batch % T
    return batch, row, cols, row_batch * N + cols


@triton.jit(do_not_specialize=(*_X_SCALARS, *EPILOGUE_ARGS), do_not_specialize_on_alignment=("x", "out"))
def _rolling_prod_kernel(x, out, T: tl.int64, N: tl.int64, d: tl.int64,
                         xb: tl.int64, xt: tl.int64, xn: tl.int64,
                         epilogue_scale: tl.float64, epilogue_bias: tl.float64, epilogue_flags: tl.int32,
                         BLOCK: tl.constexpr):
    if x.dtype.element_ty == tl.float64:
        batch, row, cols, dest = _double_position(T, N, BLOCK)
    else:
        batch, row, cols, dest = _scan_position(T, N, BLOCK)
    mask = cols < N
    product = tl.full((BLOCK,), float("nan"), tl.float64)
    if row >= d - 1:
        start = batch * xb + (row - d + 1) * xt + cols * xn
        product = tl.full((BLOCK,), 1.0, tl.float64)
        complete = tl.full((BLOCK,), True, tl.int1)
        for i in range(d):
            sample = tl.load(x + start + i.to(tl.int64) * xt, mask, other=1.0).to(tl.float64)
            product *= sample
            complete &= tl.abs(sample) < float("inf")
        product = tl.where(complete, product, float("nan"))
    tl.store(out + dest, _finish_as(product, epilogue_scale, epilogue_bias, epilogue_flags, out.dtype.element_ty), mask)


@triton.jit(
    do_not_specialize=(*_X_SCALARS, *_EXTREMA_EPILOGUE_ARGS),
    do_not_specialize_on_alignment=("x", "out_max", "out_min", "out_argmax", "out_argmin"),
)
def _rolling_extrema_kernel(x, out_max, out_min, out_argmax, out_argmin,
                            T: tl.int64, N: tl.int64, d: tl.int64,
                            xb: tl.int64, xt: tl.int64, xn: tl.int64,
                            epilogue_scale_0: tl.float64, epilogue_bias_0: tl.float64, epilogue_flags_0: tl.int32,
                            epilogue_scale_1: tl.float64, epilogue_bias_1: tl.float64, epilogue_flags_1: tl.int32,
                            epilogue_scale_2: tl.float64, epilogue_bias_2: tl.float64, epilogue_flags_2: tl.int32,
                            epilogue_scale_3: tl.float64, epilogue_bias_3: tl.float64, epilogue_flags_3: tl.int32,
                            BLOCK: tl.constexpr, OUTPUTS: tl.constexpr):
    if x.dtype.element_ty == tl.float64:
        batch, row, cols, dest = _double_position(T, N, BLOCK)
    else:
        batch, row, cols, dest = _scan_position(T, N, BLOCK)
    mask = cols < N
    valid, maximum, minimum, argmax, argmin = _extrema_values(
        x, T, N, d, xb, xt, xn, batch, row, cols, BLOCK, OUTPUTS,
    )
    if OUTPUTS & 1:
        value = tl.where(valid, maximum, float("nan"))
        tl.store(out_max + dest, _finish_as(value, epilogue_scale_0, epilogue_bias_0, epilogue_flags_0, out_max.dtype.element_ty), mask)
    if OUTPUTS & 2:
        value = tl.where(valid, minimum, float("nan"))
        tl.store(out_min + dest, _finish_as(value, epilogue_scale_1, epilogue_bias_1, epilogue_flags_1, out_min.dtype.element_ty), mask)
    if OUTPUTS & 4:
        value = tl.where(valid, argmax.to(out_argmax.dtype.element_ty), float("nan"))
        tl.store(out_argmax + dest, _finish_as(value, epilogue_scale_2, epilogue_bias_2, epilogue_flags_2, out_argmax.dtype.element_ty), mask)
    if OUTPUTS & 8:
        value = tl.where(valid, argmin.to(out_argmin.dtype.element_ty), float("nan"))
        tl.store(out_argmin + dest, _finish_as(value, epilogue_scale_3, epilogue_bias_3, epilogue_flags_3, out_argmin.dtype.element_ty), mask)


@triton.jit
def _extrema_values(x, T, N, d, xb, xt, xn, batch, row, cols, BLOCK: tl.constexpr, OUTPUTS: tl.constexpr,
                    state=None, begin=0):
    mask = cols < N
    valid = tl.full((BLOCK,), False, tl.int1)
    maximum = tl.full((BLOCK,), -float("inf"), tl.float64)
    minimum = tl.full((BLOCK,), float("inf"), tl.float64)
    argmax = tl.zeros((BLOCK,), tl.int64)
    argmin = tl.zeros((BLOCK,), tl.int64)
    if row >= d - 1:
        valid = tl.full((BLOCK,), True, tl.int1)
        start = batch * xb + (row - d + 1) * xt + cols * xn
        if state is not None:
            base = state + start
            if begin > 0:
                prior = tl.load(base + T * N, mask, 0.).to(tl.int64)
                valid = prior >= 0
                if OUTPUTS & 5:
                    maximum = tl.load(base, mask, 0.)
                    argmax = prior
                else:
                    minimum = tl.load(base, mask, 0.)
                    argmin = prior
        for i in range(begin, d):
            value = tl.load(x + start + i.to(tl.int64) * xt, mask, other=0.0).to(tl.float64)
            valid &= tl.abs(value) < float("inf")
            if OUTPUTS & 5:
                take = value > maximum
                argmax = tl.where(take, i.to(tl.int64), argmax)
                maximum = tl.where(take, value, maximum)
            if OUTPUTS & 10:
                take = value < minimum
                argmin = tl.where(take, i.to(tl.int64), argmin)
                minimum = tl.where(take, value, minimum)
        if state is not None:
            if OUTPUTS & 5:
                tl.store(base, maximum, mask)
                tl.store(base + T * N, tl.where(valid, argmax, -1).to(tl.float64), mask)
            else:
                tl.store(base, minimum, mask)
                tl.store(base + T * N, tl.where(valid, argmin, -1).to(tl.float64), mask)
    return valid, maximum, minimum, argmax, argmin


@triton.jit(do_not_specialize=(*_X_SCALARS, *EPILOGUE_ARGS), do_not_specialize_on_alignment=("x", "out"))
def _ts_rank_kernel(x, out, T: tl.int64, N: tl.int64, d: tl.int64,
                    xb: tl.int64, xt: tl.int64, xn: tl.int64,
                    epilogue_scale: tl.float64, epilogue_bias: tl.float64, epilogue_flags: tl.int32,
                    BLOCK: tl.constexpr):
    _ts_rank_body(x, out, T, N, d, xb, xt, xn, epilogue_scale, epilogue_bias, epilogue_flags, BLOCK)


@triton.jit
def _ts_rank_body(x, out, T, N, d, xb, xt, xn, epilogue_scale, epilogue_bias, epilogue_flags,
                  BLOCK: tl.constexpr, state=None, begin=1):
    if x.dtype.element_ty == tl.float64:
        batch, row, cols, dest = _double_position(T, N, BLOCK)
    else:
        batch, row, cols, dest = _scan_position(T, N, BLOCK)
    mask = cols < N
    value = tl.full((BLOCK,), float("nan"), tl.float64)
    if row >= d - 1:
        end = batch * xb + row * xt + cols * xn
        latest = tl.load(x + end, mask, other=0.0)
        valid = tl.abs(latest) < float("inf")
        less = tl.zeros((BLOCK,), tl.int64)
        equal = tl.full((BLOCK,), 1, tl.int64)
        if state is not None:
            # Time ranks scan backwards, so the stable coordinate is the
            # end of each window. An invalid suffix stays invalid on extension.
            if begin > 0:
                less = tl.load(state + end, mask, 0.).to(tl.int64)
                equal = tl.load(state + T * N + end, mask, 0.).to(tl.int64)
                valid &= less >= 0
            begin = tl.maximum(begin, 1)
        for lag in range(begin, d):
            past = tl.load(x + end - lag.to(tl.int64) * xt, mask, other=0.0)
            valid &= tl.abs(past) < float("inf")
            less += (past < latest).to(tl.int64)
            equal += (past == latest).to(tl.int64)
        if state is not None:
            tl.store(state + end, tl.where(valid, less, -1).to(tl.float64), mask)
            tl.store(state + T * N + end, equal.to(tl.float64), mask)
        rank = (less.to(tl.float64) + 0.5 * (equal + 1).to(tl.float64)) / d.to(tl.float64)
        value = tl.where(valid, rank, float("nan"))
    tl.store(out + dest, _finish_as(value, epilogue_scale, epilogue_bias, epilogue_flags, out.dtype.element_ty), mask)


@triton.jit
def _center_pair_moment(raw_product, sum_x, sum_y, width, inv_width):
    # Subtract the products before dividing. Rounding a mean first can
    # turn exactly orthogonal windows into distinct downstream ranks.
    product = sum_x * sum_y
    product_error = tl.fma(sum_x, sum_y, -product)
    numerator = tl.fma(width, raw_product, -product) - product_error
    return numerator * inv_width


@triton.jit(
    do_not_specialize=(*_X_SCALARS, "ddof", "yb", "yt", "yn", *_PAIR_EPILOGUE_ARGS),
    do_not_specialize_on_alignment=("x", "y", "out_cov", "out_corr"),
)
def _rolling_pair_kernel(x, y, out_cov, out_corr, T: tl.int64, N: tl.int64, d: tl.int64, ddof: tl.int64,
                         xb: tl.int64, xt: tl.int64, xn: tl.int64, yb: tl.int64, yt: tl.int64, yn: tl.int64,
                         epilogue_scale_0: tl.float64, epilogue_bias_0: tl.float64, epilogue_flags_0: tl.int32,
                         epilogue_scale_1: tl.float64, epilogue_bias_1: tl.float64, epilogue_flags_1: tl.int32,
                         BLOCK: tl.constexpr, OUTPUTS: tl.constexpr):
    _pair_body(x, y, out_cov, out_corr, T, N, d, ddof, xb, xt, xn, yb, yt, yn,
               epilogue_scale_0, epilogue_bias_0, epilogue_flags_0,
               epilogue_scale_1, epilogue_bias_1, epilogue_flags_1, BLOCK, OUTPUTS)


@triton.jit
def _pair_body(x, y, out_cov, out_corr, T, N, d, ddof, xb, xt, xn, yb, yt, yn,
               epilogue_scale_0, epilogue_bias_0, epilogue_flags_0,
               epilogue_scale_1, epilogue_bias_1, epilogue_flags_1,
               BLOCK: tl.constexpr, OUTPUTS: tl.constexpr, state=None, begin=1):
    if x.dtype.element_ty == tl.float64:
        batch, row, cols, dest = _double_position(T, N, BLOCK)
    else:
        batch, row, cols, dest = _scan_position(T, N, BLOCK)
    mask = cols < N
    cov = tl.full((BLOCK,), float("nan"), tl.float64)
    corr = tl.full((BLOCK,), float("nan"), tl.float64)
    if row >= d - 1:
        start = row - d + 1
        x0 = batch * xb + start * xt + cols * xn
        y0 = batch * yb + start * yt + cols * yn
        anchor_x = tl.load(x + x0, mask, other=0.0).to(tl.float64)
        anchor_y = tl.load(y + y0, mask, other=0.0).to(tl.float64)
        valid = (tl.abs(anchor_x) < float("inf")) & (tl.abs(anchor_y) < float("inf"))
        sx = tl.zeros((BLOCK,), tl.float64)
        sy = tl.zeros((BLOCK,), tl.float64)
        sxx = tl.zeros((BLOCK,), tl.float64)
        syy = tl.zeros((BLOCK,), tl.float64)
        sxy = tl.zeros((BLOCK,), tl.float64)
        if state is not None:
            base = state + x0
            stride = T * N
            if begin > 0:
                sx = tl.load(base, mask, 0.)
                sy = tl.load(base + stride, mask, 0.)
                sxy = tl.load(base + 2 * stride, mask, 0.)
                valid = tl.load(base + 3 * stride, mask, 0.) != 0.
                if OUTPUTS & 2:
                    sxx = tl.load(base + 4 * stride, mask, 0.)
                    syy = tl.load(base + 5 * stride, mask, 0.)
            begin = tl.maximum(begin, 1)
        for i in range(begin, d):
            a = tl.load(x + x0 + i.to(tl.int64) * xt, mask, other=0.0).to(tl.float64)
            b = tl.load(y + y0 + i.to(tl.int64) * yt, mask, other=0.0).to(tl.float64)
            valid &= (tl.abs(a) < float("inf")) & (tl.abs(b) < float("inf"))
            dx = a - anchor_x
            dy = b - anchor_y
            sx += dx
            sy += dy
            sxy = tl.fma(dx, dy, sxy)
            if OUTPUTS & 2:
                sxx = tl.fma(dx, dx, sxx)
                syy = tl.fma(dy, dy, syy)
        if state is not None:
            tl.store(base, sx, mask)
            tl.store(base + stride, sy, mask)
            tl.store(base + 2 * stride, sxy, mask)
            tl.store(base + 3 * stride, valid.to(tl.float64), mask)
            if OUTPUTS & 2:
                tl.store(base + 4 * stride, sxx, mask)
                tl.store(base + 5 * stride, syy, mask)
        width = d.to(tl.float64)
        inv_d = 1.0 / width
        xy = _center_pair_moment(sxy, sx, sy, width, inv_d)
        if OUTPUTS & 1:
            cov = tl.where(valid, xy / (d - ddof).to(tl.float64), float("nan"))
        if OUTPUTS & 2:
            xx = tl.fma(-sx, sx * inv_d, sxx)
            yy = tl.fma(-sy, sy * inv_d, syy)
            ready = valid & (xx > width * 1e-15) & (yy > width * 1e-15)
            rho = xy / tl.sqrt(tl.where(ready, xx * yy, 1.0))
            corr = tl.where(ready, tl.minimum(tl.maximum(rho, -1.0), 1.0), float("nan"))
    if OUTPUTS & 1:
        tl.store(out_cov + dest, _finish_as(cov, epilogue_scale_0, epilogue_bias_0, epilogue_flags_0, out_cov.dtype.element_ty), mask)
    if OUTPUTS & 2:
        tl.store(out_corr + dest, _finish_as(corr, epilogue_scale_1, epilogue_bias_1, epilogue_flags_1, out_corr.dtype.element_ty), mask)


@triton.jit
def _time_tile(T, N, width, BLOCK: tl.constexpr):
    program = tl.program_id(0)
    n_blocks = tl.cdiv(N, BLOCK).to(tl.int32)
    t_blocks = tl.cdiv(T, width).to(tl.int32)
    tile = program // n_blocks
    cols = (program % n_blocks).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    begin = (tile % t_blocks).to(tl.int64) * width
    batch = (tile // t_blocks).to(tl.int64)
    return batch, cols, begin, tl.minimum(begin + width, T)


@triton.jit
def _pair_reanchor(x, y, x_base, y_base, mask, row, d, xt, yt, inv_d, lanes, BLOCK: tl.constexpr):
    start = row - d + 1
    xa = tl.load(x + x_base + start * xt, mask & lanes, other=0.0).to(tl.float64)
    ya = tl.load(y + y_base + start * yt, mask & lanes, other=0.0).to(tl.float64)
    valid = (tl.abs(xa) < float("inf")) & (tl.abs(ya) < float("inf"))
    xa, ya = tl.where(valid, xa, 0.0), tl.where(valid, ya, 0.0)
    missing = (~valid).to(tl.int32)
    sx = tl.zeros((BLOCK,), tl.float64)
    sy = tl.zeros((BLOCK,), tl.float64)
    xx = tl.zeros((BLOCK,), tl.float64)
    yy = tl.zeros((BLOCK,), tl.float64)
    xy = tl.zeros((BLOCK,), tl.float64)
    for i in range(1, d):
        offset = start + i.to(tl.int64)
        a = tl.load(x + x_base + offset * xt, mask & lanes, other=0.0).to(tl.float64)
        b = tl.load(y + y_base + offset * yt, mask & lanes, other=0.0).to(tl.float64)
        valid = (tl.abs(a) < float("inf")) & (tl.abs(b) < float("inf"))
        dx = tl.where(valid, a - xa, 0.0)
        dy = tl.where(valid, b - ya, 0.0)
        missing += (~valid).to(tl.int32)
        sx += dx
        sy += dy
        xx = tl.fma(dx, dx, xx)
        yy = tl.fma(dy, dy, yy)
        xy = tl.fma(dx, dy, xy)
    mx, my = sx * inv_d, sy * inv_d
    xy = _center_pair_moment(xy, sx, sy, d.to(tl.float64), inv_d)
    return xa, ya, missing, mx, my, tl.fma(-sx, mx, xx), tl.fma(-sy, my, yy), xy


@triton.jit
def _store_pair_moments(cov_ptr, corr_ptr, dest, mask, valid, xx, yy, xy, min_variance, inv_cov,
                        s0, b0, f0, s1, b1, f1, OUTPUTS: tl.constexpr):
    if OUTPUTS & 1:
        cov = tl.where(valid, xy * inv_cov, float("nan"))
        tl.store(cov_ptr + dest, _finish_as(cov, s0, b0, f0, cov_ptr.dtype.element_ty), mask)
    if OUTPUTS & 2:
        ready = valid & (xx > min_variance) & (yy > min_variance)
        rho = xy / tl.sqrt(tl.where(ready, xx * yy, 1.0))
        corr = tl.where(ready, tl.minimum(tl.maximum(rho, -1.0), 1.0), float("nan"))
        tl.store(corr_ptr + dest, _finish_as(corr, s1, b1, f1, corr_ptr.dtype.element_ty), mask)


@triton.jit(
    do_not_specialize=(*_X_SCALARS, "ddof", "yb", "yt", "yn", *_PAIR_EPILOGUE_ARGS),
    do_not_specialize_on_alignment=("x", "y", "out_cov", "out_corr"),
)
def _rolling_pair_incremental_kernel(
    x, y, out_cov, out_corr, T: tl.int64, N: tl.int64, d: tl.int64, ddof: tl.int64,
    xb: tl.int64, xt: tl.int64, xn: tl.int64, yb: tl.int64, yt: tl.int64, yn: tl.int64,
    epilogue_scale_0: tl.float64, epilogue_bias_0: tl.float64, epilogue_flags_0: tl.int32,
    epilogue_scale_1: tl.float64, epilogue_bias_1: tl.float64, epilogue_flags_1: tl.int32,
    BLOCK: tl.constexpr, TILE: tl.constexpr, OUTPUTS: tl.constexpr,
):
    batch, cols, begin, end = _time_tile(T, N, TILE, BLOCK)
    mask = cols < N
    out_base = batch * T * N + cols
    first = tl.maximum(begin, d - 1)
    for row in range(begin, tl.minimum(end, first)):
        if OUTPUTS & 1:
            tl.store(out_cov + out_base + row * N, float("nan"), mask)
        if OUTPUTS & 2:
            tl.store(out_corr + out_base + row * N, float("nan"), mask)
    if first < end:
        x_base = batch * xb + cols * xn
        y_base = batch * yb + cols * yn
        width = d.to(tl.float64)
        inv_d = 1.0 / width
        inv_cov = 1.0 / (d - ddof).to(tl.float64)
        min_variance = width * 1e-15
        ax, ay, missing, mx, my, xx, yy, xy = _pair_reanchor(
            x, y, x_base, y_base, mask, first, d, xt, yt, inv_d, mask, BLOCK,
        )
        _store_pair_moments(
            out_cov, out_corr, out_base + first * N, mask, missing == 0, xx, yy, xy, min_variance, inv_cov,
            epilogue_scale_0, epilogue_bias_0, epilogue_flags_0,
            epilogue_scale_1, epilogue_bias_1, epilogue_flags_1, OUTPUTS,
        )
        for row in range(first + 1, end):
            ai = tl.load(x + x_base + row * xt, mask, other=0.0).to(tl.float64)
            bi = tl.load(y + y_base + row * yt, mask, other=0.0).to(tl.float64)
            ao = tl.load(x + x_base + (row - d) * xt, mask, other=0.0).to(tl.float64)
            bo = tl.load(y + y_base + (row - d) * yt, mask, other=0.0).to(tl.float64)
            incoming = (tl.abs(ai) < float("inf")) & (tl.abs(bi) < float("inf"))
            outgoing = (tl.abs(ao) < float("inf")) & (tl.abs(bo) < float("inf"))
            previous_missing = missing
            missing += (~incoming).to(tl.int32) - (~outgoing).to(tl.int32)

            # Reversible updates of the two anchored means and three centered
            # second moments. Impute the anchor while tracking invalid pairs.
            ai, bi = tl.where(incoming, ai - ax, 0.0), tl.where(incoming, bi - ay, 0.0)
            ao, bo = tl.where(outgoing, ao - ax, 0.0), tl.where(outgoing, bo - ay, 0.0)
            dx, dy = ai - ao, bi - bo
            mx_next, my_next = tl.fma(dx, inv_d, mx), tl.fma(dy, inv_d, my)
            previous_xx, previous_yy, previous_xy = xx, yy, xy
            xx = tl.fma(dx, (ai - mx_next) + (ao - mx), xx)
            yy = tl.fma(dy, (bi - my_next) + (bo - my), yy)
            xy = tl.fma(dx, bi - my, tl.fma(dy, ao - mx_next, xy))
            mx, my = mx_next, my_next

            # A large outgoing sample can erase low bits of the retained
            # moments. A window far from the old anchor can do the same.
            # Recompute only affected lanes, including when an invalid pair
            # leaves the last gap in a window.
            guard_x = 1e-8 * tl.maximum(previous_xx, width * mx * mx)
            guard_y = 1e-8 * tl.maximum(previous_yy, width * my * my)
            guard_xy = 1e-8 * tl.abs(previous_xy)
            # Below one FP32 epsilon of correlation, tiny cancellations can
            # affect an exact downstream rank. Use the current window's
            # first observation and direct accumulation order in that band.
            near_orthogonal = (xx > min_variance) & (yy > min_variance) & (
                xy * xy <= 1.4210854715202004e-14 * xx * yy
            )
            unstable = (xx < guard_x) | (yy < guard_y) | (tl.abs(xy) < guard_xy) | near_orthogonal
            recalibrate = mask & (missing == 0) & ((previous_missing != 0) | unstable)
            if tl.sum(recalibrate.to(tl.int32), axis=0) != 0:
                a, b, _, mean_x, mean_y, moment_xx, moment_yy, moment_xy = _pair_reanchor(
                    x, y, x_base, y_base, mask, row, d, xt, yt, inv_d, recalibrate, BLOCK,
                )
                ax, ay = tl.where(recalibrate, a, ax), tl.where(recalibrate, b, ay)
                mx, my = tl.where(recalibrate, mean_x, mx), tl.where(recalibrate, mean_y, my)
                xx, yy = tl.where(recalibrate, moment_xx, xx), tl.where(recalibrate, moment_yy, yy)
                xy = tl.where(recalibrate, moment_xy, xy)
            _store_pair_moments(
                out_cov, out_corr, out_base + row * N, mask, missing == 0, xx, yy, xy, min_variance, inv_cov,
                epilogue_scale_0, epilogue_bias_0, epilogue_flags_0,
                epilogue_scale_1, epilogue_bias_1, epilogue_flags_1, OUTPUTS,
            )


@triton.jit(
    do_not_specialize=(*_X_SCALARS, *_EXTREMA_TILE_ARGS, *_EXTREMA_EPILOGUE_ARGS),
    do_not_specialize_on_alignment=(
        "x", "out_max", "out_min", "out_argmax", "out_argmin",
        "suffix_max", "suffix_min", "suffix_argmax", "suffix_argmin", "suffix_missing",
    ),
)
def _rolling_extrema_van_herk_kernel(
    x, out_max, out_min, out_argmax, out_argmin, suffix_max, suffix_min, suffix_argmax, suffix_argmin, suffix_missing,
    T: tl.int64, N: tl.int64, d: tl.int64, xb: tl.int64, xt: tl.int64, xn: tl.int64,
    time_begin: tl.int64, time_end: tl.int64, lane_offset: tl.int64, lane_blocks: tl.int32,
    epilogue_scale_0: tl.float64, epilogue_bias_0: tl.float64, epilogue_flags_0: tl.int32,
    epilogue_scale_1: tl.float64, epilogue_bias_1: tl.float64, epilogue_flags_1: tl.int32,
    epilogue_scale_2: tl.float64, epilogue_bias_2: tl.float64, epilogue_flags_2: tl.int32,
    epilogue_scale_3: tl.float64, epilogue_bias_3: tl.float64, epilogue_flags_3: tl.int32,
    BLOCK: tl.constexpr, OUTPUTS: tl.constexpr,
):
    program = tl.program_id(0)
    time_block, lane = program // lane_blocks, program % lane_blocks
    n_blocks = tl.cdiv(N, BLOCK)
    panel_lane = lane_offset + lane
    batch = panel_lane // n_blocks
    cols = (panel_lane % n_blocks) * BLOCK + tl.arange(0, BLOCK)
    begin = time_begin + time_block.to(tl.int64) * d
    end = tl.minimum(begin + d, time_end)
    mask = cols < N
    x_base = batch * xb + cols * xn
    dest_base = batch * T * N + cols
    # The first block has no predecessor. Other blocks store their suffixes
    # relative to this launch, including the predecessor of its first block.
    slot = tl.maximum(time_block - (time_begin == 0).to(tl.int32), 0).to(tl.int64)
    scratch_base = (slot * lane_blocks + lane) * (d - 1) * BLOCK + tl.arange(0, BLOCK)
    predecessor = begin - d + 1
    VALUE: tl.constexpr = suffix_max.dtype.element_ty if OUTPUTS & 5 else suffix_min.dtype.element_ty
    # One program owns both sides of a boundary. Compute suffixes on the
    # preceding block, then merge them while advancing prefixes on this block.
    # Scratch intervals are disjoint between programs, so one launch suffices.
    if begin != 0:
        maximum = tl.full((BLOCK,), -float("inf"), VALUE)
        minimum = tl.full((BLOCK,), float("inf"), VALUE)
        argmax = tl.zeros((BLOCK,), tl.int64)
        argmin = tl.zeros((BLOCK,), tl.int64)
        missing = tl.zeros((BLOCK,), tl.int32)
        for i in range(d - 1):
            row = begin - 1 - i.to(tl.int64)
            value = tl.load(x + x_base + row * xt, mask, other=0.0).to(VALUE)
            finite = tl.abs(value) < float("inf")
            missing += (~finite).to(tl.int32)
            dest = scratch_base + (row - predecessor) * BLOCK
            if OUTPUTS & 5:
                take = finite & (value >= maximum)
                maximum = tl.where(take, value, maximum)
                argmax = tl.where(take, row, argmax)
                tl.store(suffix_max + dest, maximum, mask)
                if OUTPUTS & 4:
                    tl.store(suffix_argmax + dest, argmax, mask)
            if OUTPUTS & 10:
                take = finite & (value <= minimum)
                minimum = tl.where(take, value, minimum)
                argmin = tl.where(take, row, argmin)
                tl.store(suffix_min + dest, minimum, mask)
                if OUTPUTS & 8:
                    tl.store(suffix_argmin + dest, argmin, mask)
            tl.store(suffix_missing + dest, missing != 0, mask)

    maximum = tl.full((BLOCK,), -float("inf"), VALUE)
    minimum = tl.full((BLOCK,), float("inf"), VALUE)
    argmax = tl.zeros((BLOCK,), tl.int64)
    argmin = tl.zeros((BLOCK,), tl.int64)
    missing = tl.zeros((BLOCK,), tl.int32)
    for row in range(begin, end):
        value = tl.load(x + x_base + row * xt, mask, other=0.0).to(VALUE)
        finite = tl.abs(value) < float("inf")
        missing += (~finite).to(tl.int32)
        if OUTPUTS & 5:
            take = finite & (value > maximum)
            maximum = tl.where(take, value, maximum)
            argmax = tl.where(take, row, argmax)
        if OUTPUTS & 10:
            take = finite & (value < minimum)
            minimum = tl.where(take, value, minimum)
            argmin = tl.where(take, row, argmin)
        start = row - d + 1
        valid = (start >= 0) & (missing == 0)
        best_max, best_min = maximum, minimum
        idx_max, idx_min = argmax, argmin
        if (start >= 0) & (start < begin):
            dest_left = scratch_base + (start - predecessor) * BLOCK
            valid &= tl.load(suffix_missing + dest_left, mask, other=0) == 0
            if OUTPUTS & 5:
                left_max = tl.load(suffix_max + dest_left, mask, other=0.0)
                take = left_max >= maximum
                best_max = tl.where(take, left_max, maximum)
                if OUTPUTS & 4:
                    idx_max = tl.where(take, tl.load(suffix_argmax + dest_left, mask, other=0), argmax)
            if OUTPUTS & 10:
                left_min = tl.load(suffix_min + dest_left, mask, other=0.0)
                take = left_min <= minimum
                best_min = tl.where(take, left_min, minimum)
                if OUTPUTS & 8:
                    idx_min = tl.where(take, tl.load(suffix_argmin + dest_left, mask, other=0), argmin)
        dest = dest_base + row * N
        if OUTPUTS & 1:
            value = tl.where(valid, best_max, float("nan"))
            tl.store(out_max + dest, _finish_as(value, epilogue_scale_0, epilogue_bias_0, epilogue_flags_0, out_max.dtype.element_ty), mask)
        if OUTPUTS & 2:
            value = tl.where(valid, best_min, float("nan"))
            tl.store(out_min + dest, _finish_as(value, epilogue_scale_1, epilogue_bias_1, epilogue_flags_1, out_min.dtype.element_ty), mask)
        if OUTPUTS & 4:
            value = tl.where(valid, (idx_max - start).to(tl.float32), float("nan"))
            tl.store(out_argmax + dest, _finish_as(value, epilogue_scale_2, epilogue_bias_2, epilogue_flags_2, out_argmax.dtype.element_ty), mask)
        if OUTPUTS & 8:
            value = tl.where(valid, (idx_min - start).to(tl.float32), float("nan"))
            tl.store(out_argmin + dest, _finish_as(value, epilogue_scale_3, epilogue_bias_3, epilogue_flags_3, out_argmin.dtype.element_ty), mask)


_STREAMING = {"rolling_sum": _rolling_sum_kernel, "decay_linear": _decay_linear_kernel}
_SCANNING = {"ts_rank": _ts_rank_kernel, "rolling_prod": _rolling_prod_kernel}
_LARGE_WINDOW = 16
_LARGE_BLOCK = 32
# Only the incremental pair kernel needs two columns per lane on Triton 3.8.
_PAIR_BLOCK = 64 if triton.__version__.startswith("3.8.") else _LARGE_BLOCK
_EXTREMA_SCRATCH_BUDGET = 64 * 1024**2
_REANCHOR_PERIOD = 256
KERNELS = (
    *_STREAMING.values(), *_SCANNING.values(), _rolling_extrema_kernel, _rolling_pair_kernel,
    _rolling_extrema_van_herk_kernel, _rolling_pair_incremental_kernel,
)


def _strides(x):
    # A zero batch stride lets a shared panel feed each parameter program.
    return (0, *x.stride()) if x.ndim == 2 else x.stride()


def _output_bindings(names, operations, outputs, epilogues):
    requested = dict(zip(operations, zip(outputs, epilogues)))
    flags = sum(1 << idx for idx, name in enumerate(names) if name in requested)
    bindings = tuple(requested.get(name, (outputs[0], IDENTITY_EPILOGUE)) for name in names)
    return flags, tuple(ptr for ptr, _ in bindings), tuple(value for _, epilogue in bindings for value in epilogue)


def _extrema_suffix_dtypes(flags, dtype):
    value_dtype = torch.float32 if dtype.is_floating_point and dtype != torch.float64 else torch.float64
    return tuple(
        field_dtype if flags & requested else None
        for requested, field_dtype in ((5, value_dtype), (10, value_dtype), (4, torch.int64),
                                       (8, torch.int64), (15, torch.bool))
    )


def _extrema_tile_plan(shape, window, dtypes):
    """Size one tile to hold disjoint predecessor suffixes for its programs."""
    t, n = shape[-2:]
    batch = shape[0] if len(shape) == 3 else 1
    if not batch or not n or window > t:
        return 0, 0, 0
    lanes = batch * triton.cdiv(n, _LARGE_BLOCK)
    predecessor_blocks = (t - 1) // window
    if predecessor_blocks == 0:
        return lanes, 1, 0
    slot_size = (window - 1) * _LARGE_BLOCK
    bytes_per_element = sum(dtype.itemsize for dtype in dtypes if dtype is not None)
    capacity = _EXTREMA_SCRATCH_BUDGET // (slot_size * bytes_per_element)
    if not capacity:
        return 0, 0, 0
    lane_group = min(lanes, capacity)
    time_group = min(predecessor_blocks, capacity // lane_group)
    return lane_group, time_group, lane_group * time_group * slot_size


def extrema_scratch_bytes(shape, window, operations, dtype=torch.float32, *, incremental=True):
    """Return the suffix storage payload used by an extrema stage."""
    if not incremental or window < _LARGE_WINDOW or not operations:
        return 0
    flags = sum(1 << idx for idx, name in enumerate(_EXTREMA_OPS) if name in operations)
    if not flags:
        return 0
    dtypes = _extrema_suffix_dtypes(flags, dtype)
    _, _, size = _extrema_tile_plan(shape, window, dtypes)
    return size * sum(field.itemsize for field in dtypes if field is not None)


def _launch_van_herk(x, shape, dimensions, pointers, dtypes, tile, scalars, flags):
    t, n, window = dimensions
    lane_group, time_group, size = tile
    sizes = tuple(size * dtype.itemsize if dtype is not None else 0 for dtype in dtypes)
    storage = torch.empty(sum(sizes), dtype=torch.uint8, device=x.device)
    suffix = tuple(
        field.view(dtype) if dtype is not None else pointers[0]
        for field, dtype in zip(storage.split(sizes), dtypes, strict=True)
    )
    time_blocks = triton.cdiv(t, window)
    lanes = (shape[0] if len(shape) == 3 else 1) * triton.cdiv(n, _LARGE_BLOCK)
    for first in range(0, max(1, time_blocks - 1), time_group):
        # Include the initial output block for free. It needs no suffix.
        begin_block = first + 1 if first else 0
        end_block = min(first + time_group + 1, time_blocks)
        for lane_offset in range(0, lanes, lane_group):
            lane_blocks = min(lane_group, lanes - lane_offset)
            _rolling_extrema_van_herk_kernel[(lane_blocks * (end_block - begin_block),)](
                x, *pointers, *suffix, *dimensions, *_strides(x),
                begin_block * window, min(t, end_block * window), lane_offset, lane_blocks,
                *scalars, BLOCK=_LARGE_BLOCK, OUTPUTS=flags, num_warps=1, enable_fp_fusion=False,
            )


def execute(operations, operands, shape, window, ddof, *, block_n, epilogues=(), incremental=True, dtype=torch.float32,
            output_rows=None, state=None):
    """Launch one non-specialized binary per operation and output layout."""
    x = operands[0]
    t, n = shape[-2:]
    if output_rows is not None:
        if dtype != torch.float64 or (operations[0] == "decay_linear" and state is None) or not 0 < output_rows <= t:
            raise ValueError("Invalid rolling output block")
        shape = (*shape[:-2], output_rows, n)
    if window > t and state is None:
        return tuple(torch.full(shape, torch.nan, dtype=dtype, device=x.device) for _ in operations)
    outputs = tuple(torch.empty(shape, dtype=dtype, device=x.device) for _ in operations)
    epilogues = epilogues or (IDENTITY_EPILOGUE,) * len(outputs)
    batch = shape[0] if len(shape) == 3 else 1
    if not batch or not n:
        return outputs
    blocks = triton.cdiv(n, block_n)
    grid = (blocks * t * batch,)
    op = operations[0]
    dimensions = (t, n, window)
    use_large_window = incremental and window >= _LARGE_WINDOW and dtype != torch.float64
    if dtype == torch.float64:
        grid = (blocks * shape[-2], batch)
    pair_blocks = triton.cdiv(n, _PAIR_BLOCK)
    with _LAUNCH_LOCK, torch.cuda.device(x.device):
        if state is not None:
            _decay_block[(blocks, batch)](x, outputs[0], state, t - output_rows, output_rows, n, window,
                                          *_strides(x), *epilogues[0], BLOCK=block_n, enable_fp_fusion=False)
        elif op == "rolling_sum" and dtype == torch.float64:
            _double_sum[grid](x, outputs[0], *dimensions, *_strides(x), *epilogues[0],
                              BLOCK=block_n, enable_fp_fusion=False)
        elif op in _STREAMING:
            _STREAMING[op][(blocks, batch)](
                x, outputs[0], *dimensions, *_strides(x), *epilogues[0],
                BLOCK=block_n, enable_fp_fusion=False,
            )
        elif op in _SCANNING:
            _SCANNING[op][grid](
                x, outputs[0], *dimensions, *_strides(x), *epilogues[0],
                BLOCK=block_n, enable_fp_fusion=False,
            )
        elif op in _EXTREMA_OPS:
            flags, pointers, scalars = _output_bindings(_EXTREMA_OPS, operations, outputs, epilogues)
            dtypes = _extrema_suffix_dtypes(flags, x.dtype)
            tile = _extrema_tile_plan(shape, window, dtypes) if use_large_window else (0, 0, 0)
            if tile[0]:
                _launch_van_herk(x, shape, dimensions, pointers, dtypes, tile, scalars, flags)
            else:
                _rolling_extrema_kernel[grid](
                    x, *pointers, *dimensions, *_strides(x), *scalars, BLOCK=block_n, OUTPUTS=flags,
                    enable_fp_fusion=False,
                )
        else:
            y = operands[1]
            flags, pointers, scalars = _output_bindings(_PAIR_WINDOW_OPS, operations, outputs, epilogues)
            if use_large_window:
                _rolling_pair_incremental_kernel[(pair_blocks * triton.cdiv(t, _REANCHOR_PERIOD) * batch,)](
                    x, y, *pointers, *dimensions, ddof, *_strides(x), *_strides(y), *scalars,
                    BLOCK=_PAIR_BLOCK, TILE=_REANCHOR_PERIOD, OUTPUTS=flags, num_warps=1, enable_fp_fusion=False,
                )
            else:
                _rolling_pair_kernel[grid](
                    x, y, *pointers, *dimensions, ddof, *_strides(x), *_strides(y), *scalars,
                    BLOCK=block_n, OUTPUTS=flags,
                    enable_fp_fusion=False,
                )
    return outputs
