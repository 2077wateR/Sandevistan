"""Resolve evaluation windows against row numbers or a trading calendar."""

from collections.abc import Mapping

import numpy as np

from .io import _date_bound


def _date_window(index: np.ndarray, start: str | None, end: str | None) -> tuple[int, int]:
    left, right = _date_bound(start), _date_bound(end, end=True)
    if index.dtype.kind == "M":
        left = None if left is None else np.datetime64(left, "ns")
        right = None if right is None else np.datetime64(right, "ns")
    first = 0 if left is None else int(index.searchsorted(left, side="left"))
    stop = len(index) if right is None else int(index.searchsorted(right, side="right"))
    return first, stop


def _resolve_slices(slices, t, dates=None, *, load_dates=None):
    if slices is None:
        return {"all": (0, t)}
    if not isinstance(slices, Mapping):
        raise TypeError("slices must be a mapping from names to (start, end) pairs or slices")
    checked = {}
    calendar = None
    for name, bounds in slices.items():
        date_pair = isinstance(bounds, (tuple, list)) and len(bounds) == 2 and all(
            isinstance(value, str) for value in bounds
        )
        if isinstance(bounds, slice):
            if bounds.step not in (None, 1):
                raise ValueError(f"Invalid slice {name!r}: expected a unit step")
            bounds = (0 if bounds.start is None else bounds.start, t if bounds.stop is None else bounds.stop)
        if not isinstance(name, str) or not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("each slice must have a name and two integer or date string boundaries")
        if date_pair:
            if calendar is None:
                if dates is None and load_dates is not None:
                    dates = load_dates()
                if dates is None:
                    raise ValueError("Date string slices require passing dates=data.dates (or a data_source with dates)")
                calendar = np.asarray(dates)
                if calendar.shape != (t,) or calendar.dtype.kind != "M":
                    raise ValueError(f"dates must be a datetime64 vector with {t} rows")
                if np.isnat(calendar).any() or np.any(calendar[1:] < calendar[:-1]):
                    raise ValueError("dates must be ordered and contain no NaT values")
            start, end = _date_window(calendar, *bounds)
            if start >= end:
                raise ValueError(f"Date slice {name!r} has no bars in the dataset")
        else:
            start, end = bounds
            if any(isinstance(v, bool) or not isinstance(v, int) for v in bounds) or not 0 <= start < end <= t:
                raise ValueError(f"Invalid slice {name!r}: expected 0 <= start < end <= {t}, or two date strings")
        checked[name] = (start, end)
    return checked
