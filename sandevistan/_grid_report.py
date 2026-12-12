"""Shared field access, terminal tables and exports for grid results."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from numbers import Integral
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from ._strategy_report import _METRIC_COLUMNS, _display_width, _format_metric

if TYPE_CHECKING:
    import pandas as pd


_IC_COLUMNS = (
    ("ic_mean", "IC均值", "IC Mean", "f"),
    ("ic_std", "IC标准差", "IC Std", "f"),
    ("icir", "ICIR", "ICIR", "f"),
    ("ic_win_rate", "IC胜率", "IC Win Rate", "%"),
    ("valid_days", "有效天数", "Valid Days", "d"),
)
_RANK_IC_COLUMNS = (
    ("rank_ic_mean", "RankIC均值", "RankIC Mean", "f"),
    ("rank_ic_std", "RankIC标准差", "RankIC Std", "f"),
    ("rank_icir", "RankICIR", "RankICIR", "f"),
    ("rank_ic_win_rate", "RankIC胜率", "RankIC Win Rate", "%"),
    ("rank_valid_days", "Rank有效天数", "Rank Valid Days", "d"),
)
FIELD_LABELS = {key: (zh, en, style) for key, zh, en, style in (*_IC_COLUMNS, *_RANK_IC_COLUMNS, *_METRIC_COLUMNS)}
_FIELD_GROUPS = {
    "ic_slices": _IC_COLUMNS,
    "rank_ic_slices": _RANK_IC_COLUMNS,
    "portfolio": _METRIC_COLUMNS,
}
_FIELD_SOURCES = {
    field[0]: (source, column[0])
    for source, columns in _FIELD_GROUPS.items()
    for field, column in zip(columns, _IC_COLUMNS if source == "rank_ic_slices" else columns, strict=True)
}
FULL_FIELDS = {
    "ic": tuple(column[0] for column in _IC_COLUMNS),
    "rank_ic": tuple(column[0] for column in _RANK_IC_COLUMNS),
    "portfolio": tuple(column[0] for column in _METRIC_COLUMNS),
}
DEFAULT_SORT = ("sharpe", "annual_return", "rank_ic_mean", "ic_mean")


def primary_fields(metrics):
    return tuple(FULL_FIELDS[metric][0] if metric in ("ic", "rank_ic") else "sharpe" for metric in metrics)


def _slice_stats(result, source):
    stats = getattr(result, source)
    return stats.summary if source == "portfolio" and stats is not None else stats


def field_tensor(result, name, slice_name):
    source, attribute = _FIELD_SOURCES[name]
    stats = _slice_stats(result, source)
    if stats is None or slice_name not in stats:
        raise KeyError(f"Field {name!r} is unavailable for slice {slice_name!r}")
    return getattr(stats[slice_name], attribute)


def _metric_value(value, field, digits):
    _, _, style = FIELD_LABELS[field]
    if style == "d" and np.isfinite(value):
        number = int(value)
        return str(number) if digits is not None else number
    if digits is None:
        return float(value)
    return _format_metric(value, digits, "f" if style == "d" else style)


def _check_count(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _selection(values, available, label):
    if values is None:
        return available
    selected = (values,) if isinstance(values, str) else tuple(values)
    for value in selected:
        if value not in available:
            raise KeyError(f"Unknown or unavailable {label} {value!r}. Available: {available}")
    if len(set(selected)) != len(selected):
        raise ValueError(f"{label} selection must not contain duplicates")
    return selected


def _sort_order(scores, ascending, top_n):
    """Stable Top-N with NaNs last, including when the cutoff splits a tie."""
    valid = np.flatnonzero(~np.isnan(scores))
    keys = scores[valid]
    if not ascending:
        keys = -keys
    count = len(scores) if top_n is None else min(top_n, len(scores))
    if 0 < count < len(valid):
        cutoff = keys[np.argpartition(keys, count - 1)[count - 1]]
        below = np.flatnonzero(keys < cutoff)
        tied = np.flatnonzero(keys == cutoff)[:count - len(below)]
        order = np.concatenate((below, tied))
        return valid[order[np.argsort(keys[order], kind="stable")]]
    if count == 0:
        return valid[:0]
    ordered = valid[np.argsort(keys, kind="stable")]
    if count > len(valid):
        ordered = np.concatenate((ordered, np.flatnonzero(np.isnan(scores))[:count - len(valid)]))
    return ordered


class _Table:
    """A selection backed by column views, materialized a block of rows at a time."""

    def __init__(self, result, slice_name, fields, layout):
        if layout not in ("long", "wide"):
            raise ValueError("layout must be 'long' or 'wide'")
        self.result = result
        self.layout = layout
        default_slices, available_slices = result._report_slices()
        self.slices = default_slices if slice_name is None else _selection(slice_name, available_slices, "slice")
        self.fields = _selection(fields, tuple(dict.fromkeys(result._report_field_names())), "field")
        param_names, self.vectors, self.combo_shape, self.cartesian = result._report_params()
        combos = int(np.prod(self.combo_shape, dtype=np.int64))
        self.length = (combos * (len(self.slices) if layout == "long" else 1)) if self.slices else 0
        self.columns = {}
        if layout == "long":
            columns = ("slice", *self.fields)
        else:
            columns = tuple(f"{name}__{field}" for name in self.slices for field in self.fields)
        reserved = set(columns)
        used = reserved.union(param_names)
        self.param_names = []
        for name in param_names:
            if name in reserved:
                name = f"param__{name}"
                while name in used:
                    name = f"param__{name}"
                used.add(name)
            self.param_names.append(name)
        self.headers = (*self.param_names, *columns)

    def column(self, field, name):
        key = (field, name)
        if key not in self.columns:
            self.columns[key] = self.result._report_field(field, name)
        return self.columns[key]

    def order(self, sort_by, ascending, top_n):
        if top_n is not None:
            _check_count(top_n, "top_n", 0)
        if sort_by is None:
            return range(self.length if top_n is None else min(top_n, self.length))
        allowed = self.result._report_field_names()
        name, field = None, sort_by
        if self.layout == "wide" and sort_by not in allowed and "__" in sort_by:
            name, field = sort_by.rsplit("__", 1)
            _selection(name, self.slices, "sort slice")
        _selection(field, allowed, "sort field")
        if not self.length or top_n == 0:
            return range(0)
        scores = np.full(self.length, np.nan)
        if self.layout == "wide":
            name = name if name is not None else "all" if "all" in self.slices else self.slices[-1]
            values = self.column(field, name)
            if values is not None:
                scores[:] = values.flat
        else:
            for index, name in enumerate(self.slices):
                values = self.column(field, name)
                if values is not None:
                    scores[index::len(self.slices)] = values.flat
        return _sort_order(scores, ascending, top_n)

    def rows(self, order, chunk_size, digits):
        for start in range(0, len(order), chunk_size):
            rows = np.asarray(order[start:start + chunk_size], dtype=np.intp)
            if self.layout == "long":
                combos, slices = np.divmod(rows, len(self.slices))
            else:
                combos = rows
            indices = np.unravel_index(combos, self.combo_shape) if self.cartesian else (combos,) * len(self.vectors)
            params = [vector[index] if isinstance(vector, np.ndarray) else [vector[i] for i in index]
                      for vector, index in zip(self.vectors, indices, strict=True)]
            if self.layout == "long":
                columns = [*params, [self.slices[index] for index in slices]]
                for field in self.fields:
                    values = np.full(len(rows), np.nan)
                    for index in np.unique(slices):
                        mask = slices == index
                        column = self.column(field, self.slices[index])
                        if column is not None:
                            values[mask] = column.flat[combos[mask]]
                    columns.append([_metric_value(value, field, digits) for value in values])
            else:
                columns = params
                for name in self.slices:
                    for field in self.fields:
                        column = self.column(field, name)
                        values = column.flat[combos] if column is not None else np.full(len(rows), np.nan)
                        columns.append([_metric_value(value, field, digits) for value in values])
            yield from zip(*columns, strict=True)


def _write_csv(path, table, order, encoding, chunk_size, digits):
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding=encoding, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(table.headers)
        writer.writerows(table.rows(order, chunk_size, digits))
    return path


def _print_table(table, order, digits):
    labels = [
        (key, key) if key != "factor" else ("因子", "Factor")
        for key in table.param_names
    ]
    if table.layout == "long":
        labels.append(("区间", "Period"))
        labels.extend(FIELD_LABELS[key][:2] for key in table.fields)
    else:
        labels.extend((f"{name} {zh}", f"{name} {en}")
                      for name in table.slices for key in table.fields for zh, en, _ in (FIELD_LABELS[key],))
    if not labels:
        print("No grid rows")
        return
    rows = [*zip(*labels, strict=True), *(tuple(map(str, row)) for row in table.rows(order, 10_000, digits))]
    widths = [max(map(_display_width, column)) for column in zip(*rows, strict=True)]
    for index, row in enumerate(rows):
        if index == 2:
            print("  ".join("-" * width for width in widths))
        print("  ".join(" " * (width - _display_width(cell)) + cell
                        for cell, width in zip(row, widths, strict=True)))


class GridReport:
    """Display and export methods shared by paired, named, and Cartesian grids."""

    __slots__ = ()

    def show(
        self, *, slice_name: str | Sequence[str] | None = None, sort_by: str | None = None,
        ascending: bool = False, top_n: int | None = 20, digits: int = 2,
        fields: Sequence[str] | None = None, csv_path: str | PathLike | None = None,
        csv_scope: Literal["all", "filtered", "shown"] = "all",
        layout: Literal["long", "wide"] = "long", encoding: str = "utf-8-sig",
    ) -> Path | None:
        """Print a ranked table and optionally export all, filtered, or shown rows."""
        _check_count(digits, "digits", 0)
        if csv_scope not in ("all", "filtered", "shown"):
            raise ValueError("csv_scope must be 'all', 'filtered', or 'shown'")
        table = _Table(self, slice_name, fields, layout)
        available = self._report_field_names()
        sort_key = sort_by if sort_by is not None else next(
            (name for name in DEFAULT_SORT if name in available), next(iter(available), None),
        )
        order = table.order(sort_key, ascending, top_n)
        _print_table(table, order, int(digits))
        if csv_path is None:
            return None
        if csv_scope == "all":
            table = _Table(self, None, None, layout)
        if csv_scope != "shown":
            order = table.order(sort_by, ascending, None)
        path = _write_csv(csv_path, table, order, encoding, 10_000, None)
        print(f"Exported {len(order):,} rows ({len(table.headers)} cols, scope={csv_scope}) to {path}")
        return path

    def to_csv(
        self, path: str | PathLike, *, slice_name: str | Sequence[str] | None = None,
        sort_by: str | None = None, ascending: bool = False, top_n: int | None = None,
        fields: Sequence[str] | None = None, layout: Literal["long", "wide"] = "long",
        format_values: bool = False, digits: int = 2, encoding: str = "utf-8-sig", chunk_size: int = 10_000,
    ) -> Path:
        """Stream a CSV in input order, or order it by an explicitly selected field."""
        _check_count(chunk_size, "chunk_size", 1)
        _check_count(digits, "digits", 0)
        table = _Table(self, slice_name, fields, layout)
        order = table.order(sort_by, ascending, top_n)
        return _write_csv(path, table, order, encoding, int(chunk_size), int(digits) if format_values else None)

    def to_dataframe(
        self, *, slice_name: str | Sequence[str] | None = None, sort_by: str | None = None,
        ascending: bool = False, top_n: int | None = None, fields: Sequence[str] | None = None,
        layout: Literal["long", "wide"] = "long",
    ) -> pd.DataFrame:
        """Return the selected rows with unrounded values using optional pandas."""
        try:
            import pandas as pd
        except ModuleNotFoundError as exc:
            if exc.name != "pandas":
                raise
            raise ImportError("Grid to_dataframe() requires pandas. Run `pip install pandas`.") from exc
        table = _Table(self, slice_name, fields, layout)
        order = table.order(sort_by, ascending, top_n)
        return pd.DataFrame.from_records(table.rows(order, 10_000, None), columns=table.headers)


class SingleDeviceGridReport(GridReport):
    __slots__ = ()

    @property
    def field_names(self) -> tuple[str, ...]:
        """Fields available from this evaluation's IC and portfolio metrics."""
        return tuple(key for key, (source, _) in _FIELD_SOURCES.items() if getattr(self, source) is not None)

    def field(self, name: str, slice_name: str = "all") -> np.ndarray:
        """Return the selected slice as a host array in parameter or factor order."""
        if name not in self.field_names:
            raise KeyError(f"Field {name!r} is unavailable. Enable its metric to compute it.")
        return field_tensor(self, name, slice_name).detach().cpu().numpy()

    def _report_slices(self):
        available = tuple(dict.fromkeys(
            name for source in _FIELD_GROUPS for name in (_slice_stats(self, source) or {})
        ))
        return (self.slice_names if self.metric_names else available), available

    def _report_params(self):
        if self.param_names:
            return self.param_names, self.param_values, (len(self.param_values[0]),), False
        for series in (self.daily_ic, self.daily_rank_ic, None if self.portfolio is None else self.portfolio.daily_returns):
            if series is not None:
                return ("combination",), (np.arange(len(series)),), (len(series),), False
        return ("combination",), (np.empty(0, dtype=np.intp),), (0,), False

    def _report_field_names(self):
        return self.field_names

    def _report_field(self, field, name):
        try:
            return self.field(field, name)
        except KeyError:
            return None
