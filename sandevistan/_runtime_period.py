"""Bounded integer launch parameters for the experimental resident grid."""

from dataclasses import dataclass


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


def period_bound(value):
    return value.maximum if isinstance(value, RuntimePeriod) else value
