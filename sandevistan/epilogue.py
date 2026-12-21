"""Runtime scalar epilogues for standalone stores."""

from typing import NamedTuple

import triton
import triton.language as tl


MULTIPLY = 1
ADD = 2
REVERSE_SUBTRACT = 4
ABSOLUTE = 8
SIGN = 16
FP32 = 32
NEGATE = 64

_MULTIPLY = tl.constexpr(MULTIPLY)
_ADD = tl.constexpr(ADD)
_REVERSE_SUBTRACT = tl.constexpr(REVERSE_SUBTRACT)
_ABSOLUTE = tl.constexpr(ABSOLUTE)
_SIGN = tl.constexpr(SIGN)
_FP32 = tl.constexpr(FP32)
_NEGATE = tl.constexpr(NEGATE)


class Epilogue(NamedTuple):
    scale: float = 1.0
    bias: float = 0.0
    flags: int = 0


IDENTITY_EPILOGUE = Epilogue()
EPILOGUE_ARGS = ("epilogue_scale", "epilogue_bias", "epilogue_flags")


@triton.jit
def _transform(value, scale, bias, flags):
    scaled = tl.where((flags & _MULTIPLY) != 0, value * scale, value)
    scaled = tl.where((flags & _NEGATE) != 0, -value, scaled)
    added = tl.where((flags & _ADD) != 0, scaled + bias, scaled)
    affine = tl.where((flags & _REVERSE_SUBTRACT) != 0, bias - scaled, added)
    signed = tl.where(affine > 0.0, 1.0, tl.where(affine < 0.0, -1.0, tl.where(affine == 0.0, 0.0, affine)))
    return tl.where((flags & _ABSOLUTE) != 0, tl.abs(affine), tl.where((flags & _SIGN) != 0, signed, affine))


@triton.jit
def _finish(value, scale, bias, flags):
    # Round at the original standalone store. An absent transform must also
    # preserve the sign of zero and must avoid an artificial multiply or add.
    result = value.to(tl.float32)
    if flags != 0:
        if (flags & _FP32) != 0:
            result = _transform(result, scale.to(tl.float32), bias.to(tl.float32), flags)
        else:
            result = _transform(result.to(tl.float64), scale, bias, flags).to(tl.float32)
    return result


@triton.jit
def _finish_as(value, scale, bias, flags, dtype: tl.constexpr):
    if dtype == tl.float64:
        result = value.to(tl.float64)
        if flags != 0:
            result = _transform(result, scale, bias, flags)
        return result
    else:
        return _finish(value, scale, bias, flags)
