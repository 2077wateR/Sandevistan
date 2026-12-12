"""Availability and holding periods of forward-return labels."""

from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class ReturnLabel:
    horizon: int = 1
    price_mode: str = "close_to_close"

    def __post_init__(self):
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, Integral) or self.horizon < 1:
            raise ValueError("fwd_horizon must be a positive integer")
        if self.price_mode not in ("close_to_close", "next_open_to_open"):
            raise ValueError("price_mode must be 'close_to_close' or 'next_open_to_open'")

    @property
    def delay(self):
        """First row at whose close this return is observable."""
        return int(self.horizon) + (self.price_mode == "next_open_to_open")

    def attach(self, tensor):
        # Only primitives here, so torch.load(weights_only=True) works without
        # a custom allowlist and without importing the project on the reader.
        tensor._sdv_return_label = (int(self.horizon), self.price_mode)

    def check_portfolio(self, return_mode, rebalance_every):
        if self.horizon > 1 and (return_mode != "rebalance" or rebalance_every != self.horizon):
            raise ValueError(
                f"fwd_horizon={self.horizon} would overlap or leave gaps in portfolio returns. "
                f"Use one-bar labels or return_mode='rebalance' with rebalance_every={self.horizon}."
            )


def label_of(tensor):
    # Tensor operations may drop Python attributes. External or transformed
    # labels need an explicit lag in combine_factors if they settle later.
    return ReturnLabel(*getattr(tensor, "_sdv_return_label", ()))
