"""Resume FP64 scans at the same starting observation across increasing periods.

Rows are indexed from the first observation visited in the scan direction.
A longer window only reads rows completed by a shorter window. The
compensation terms and raw moments are saved before division or an epilogue.
"""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from .epilogue import EPILOGUE_ARGS, IDENTITY_EPILOGUE, _finish_as
from .ir import _EXTREMA_OPS
from .ops_triton import _rolling_double
from .partition import RollingWindowStage
from .rolling_triton import (
    _double_position,
    _extrema_values,
    _pair_body,
    _sum_body,
    _ts_rank_body,
)

_OPERATIONS = ("rolling_sum", "rolling_mean", "rolling_std", "rolling_cov", "rolling_corr", "ts_rank", *_EXTREMA_OPS)
# Room for six FP64 correlation planes across ~2,500 days and 6,000
# symbols. The local free-memory bound and remote program budget still apply.
MAX_BYTES = 704 << 20


@triton.jit(
    do_not_specialize=("T", "N", "lag", "d", "ddof", *EPILOGUE_ARGS, "begin"),
    do_not_specialize_on_alignment=("x", "y", "out", "state"),
)
def extend(x, y, out, state, T: tl.int64, N: tl.int64, lag: tl.int64, d: tl.int64, ddof: tl.int64,
           epilogue_scale: tl.float64, epilogue_bias: tl.float64, epilogue_flags: tl.int32,
           begin: tl.int64, KIND: tl.constexpr, BLOCK: tl.constexpr):
    epi = epilogue_scale, epilogue_bias, epilogue_flags
    if KIND == 0:
        _sum_body(x, out, T, N, d, 0, N, 1, *epi, BLOCK, state, begin)
    elif KIND == 1 or KIND == 2:
        _rolling_double(x, out, out, T, N, d, ddof, lag, epi, epi, BLOCK, KIND == 2, False, state, begin)
    elif KIND >= 6:
        batch, row, cols, dest = _double_position(T, N, BLOCK)
        valid, high, low, imax, imin = _extrema_values(
            x, T, N, d, 0, N, 1, batch, row, cols, BLOCK, 1 << (KIND - 6), state, begin,
        )
        if KIND == 6:
            value = high
        elif KIND == 7:
            value = low
        elif KIND == 8:
            value = imax.to(tl.float64)
        else:
            value = imin.to(tl.float64)
        result = tl.where(valid, value, float("nan"))
        tl.store(out + dest, _finish_as(result, *epi, tl.float64), cols < N)
    elif KIND == 5:
        _ts_rank_body(x, out, T, N, d, 0, N, 1, *epi, BLOCK, state, begin)
    else:
        _pair_body(x, y, out, out, T, N, d, ddof, 0, N, 1, 0, N, 1, *epi, *epi,
                   BLOCK, 1 if KIND == 3 else 2, state, begin)


class Scan(NamedTuple):
    kind: int
    gids: tuple
    window: int
    ddof: int
    lag: int
    epilogue: tuple

    @property
    def planes(self):
        return (4, 4, 4, 4, 6, 2, 2, 2, 2, 2)[self.kind]

    def args(self, panels, out, state, t, n):
        x, y = panels[self.gids[0]], panels[self.gids[-1]]
        return x, y, out, state, t, n, self.lag, self.window, self.ddof, *self.epilogue


def describe(stage):
    if isinstance(stage, RollingWindowStage):
        op = stage.operations[0]
        gids = stage.operands
        window, lag, ddof = stage.window, 0, stage.ddof
    elif getattr(stage, "op", None) in ("rolling_mean", "rolling_std"):
        op, gids = stage.op, stage.input_gids
        window = stage.attrs["window"]
        lag = stage.attrs.get("lag", 0)
        ddof = stage.attrs.get("ddof", 0)
    else:
        return None
    if (op not in _OPERATIONS or stage.is_batched or len(stage.output_gids) != 1 or not gids
            or not all(isinstance(gid, int) for gid in gids)):
        return None
    epi = stage.epilogues[0] if stage.epilogues else IDENTITY_EPILOGUE
    return Scan(_OPERATIONS.index(op), gids, window, ddof, lag, epi)


class Prefixes:
    """Bounded, stream-local scratch for static Studio stages."""

    def __init__(self):
        self.slots = {}
        self.hits = 0
        self.bytes = 0

    def clear(self):
        self.slots.clear()
        self.bytes = 0

    def run(self, index, spec, keys, panels, shape, block, room):
        t, n = shape
        if spec.window < 6 or spec.window + spec.lag > t:
            return None
        src = panels[spec.gids[0]]
        if any(not panels[gid].is_contiguous() or panels[gid].dtype != torch.float64
               or panels[gid].shape != shape for gid in spec.gids):
            return None
        layout = index, spec.kind, src.device, shape
        key = spec.lag, tuple(keys[gid] for gid in spec.gids)
        if layout in self.slots:
            previous, end, state = self.slots[layout]
            begin = end if previous == key and end < spec.window else 0
        else:
            size = t * n * spec.planes * 8
            if self.bytes + size > min(MAX_BYTES, room // 4):
                return None
            state = src.new_empty((spec.planes, t, n))
            self.bytes += size
            begin = 0
        out = src.new_empty(shape)
        grid = (t * triton.cdiv(n, block), 1)
        with torch.cuda.device(src.device):
            extend[grid](*spec.args(panels, out, state, t, n), begin, KIND=spec.kind, BLOCK=block,
                         enable_fp_fusion=False)
        self.slots[layout] = key, spec.window, state
        self.hits += int(begin > 0)
        return (out,)
