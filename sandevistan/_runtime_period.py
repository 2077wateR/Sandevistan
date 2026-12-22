"""Bounded integer and FP64 launch parameters for the experimental resident grid."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class RuntimePeriod:
    name: str
    minimum: int
    maximum: int

    def __post_init__(self):
        if (not isinstance(self.name, str) or not self.name or type(self.minimum) is not int or type(self.maximum) is not int
                or not 0 <= self.minimum <= self.maximum < 2**63):
            raise ValueError("A runtime period requires a valid name and integer bounds")

    def bind(self, value):
        if type(value) is not int or not self.minimum <= value <= self.maximum:
            raise ValueError(f"{self.name} must be an integer in [{self.minimum}, {self.maximum}]")
        return value


@dataclass(frozen=True)
class RuntimeScalar:
    """A bounded FP64 scalar independent of the launch topology."""

    name: str
    minimum: float
    maximum: float

    def __post_init__(self):
        if (not isinstance(self.name, str) or not self.name
                or not isfinite(self.minimum) or not isfinite(self.maximum) or self.minimum > self.maximum):
            raise ValueError("A runtime scalar requires a name and finite ordered bounds")

    def bind(self, value):
        if type(value) not in (float, int) or not self.minimum <= value <= self.maximum:
            raise ValueError(f"{self.name} must be a finite number in [{self.minimum}, {self.maximum}]")
        return float(value)


RUNTIME_VALUES = (RuntimePeriod, RuntimeScalar)


def period_bound(value):
    return value.maximum if isinstance(value, RuntimePeriod) else value
