"""Console presentation and time series export for a strategy backtest."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from numbers import Integral
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from unicodedata import east_asian_width

import numpy as np
import torch

from .backtest import BacktestMetrics, BacktestResult

if TYPE_CHECKING:
    import pandas as pd


_METRIC_COLUMNS = (
    ("annual_return", "年化收益", "Annual return", "%"),
    ("annual_vol", "年化波动", "Annual vol", "%"),
    ("sharpe", "夏普比率", "Sharpe", "f"),
    ("max_drawdown", "最大回撤", "Max drawdown", "%"),
    ("calmar", "卡玛比率", "Calmar", "f"),
    ("avg_turnover", "期均换手率", "Turnover", "%"),
    ("win_rate", "胜率", "Win rate", "%"),
)
_NAV_COLUMN = ("equity_curve", "期末净值", "Final NAV", "f")


def _format_metric(value: float, digits: int, style: str) -> str:
    if math.isfinite(value) and abs(value) >= 1_000_000:
        scientific = format(value, f".{digits}e")
        if style == "%":
            mantissa, exponent = scientific.split("e")
            return f"{mantissa}e{int(exponent) + 2:+03d}%"
        return scientific
    return format(value, f".{digits}{style}")


def _format_metrics(
    metrics: BacktestMetrics,
    digits: int,
    nav: torch.Tensor | None = None,
) -> list[tuple[str, ...]]:
    columns = [getattr(metrics, key) for key, _, _, _ in _METRIC_COLUMNS]
    styles = [style for _, _, _, style in _METRIC_COLUMNS]
    if nav is not None:
        columns.append(nav)
        styles.append(_NAV_COLUMN[3])
    values = torch.stack(columns, dim=-1).detach().cpu().reshape(-1, len(columns)).tolist()
    return [
        tuple(_format_metric(value, digits, style) for value, style in zip(row, styles, strict=True))
        for row in values
    ]


def _display_width(value: str) -> int:
    return sum(2 if east_asian_width(char) in ("F", "W") else 1 for char in value)


def _print_metrics_table(
    title: str,
    label: tuple[str, str],
    rows: list[tuple[str, ...]],
    *,
    include_nav: bool = False,
) -> None:
    columns = (*_METRIC_COLUMNS, _NAV_COLUMN) if include_nav else _METRIC_COLUMNS
    headings = (label, *((zh, en) for _, zh, en, _ in columns))
    table = [*zip(*headings, strict=True), *rows]
    widths = [max(map(_display_width, column)) for column in zip(*table, strict=True)]
    print(title)
    for row_index, row in enumerate(table):
        if row_index == 2:
            print("  ".join("-" * width for width in widths))
        cells = []
        for index, (cell, width) in enumerate(zip(row, widths, strict=True)):
            padding = " " * (width - _display_width(cell))
            cells.append(cell + padding if index == 0 else padding + cell)
        print("  ".join(cells))


@dataclass(frozen=True)
class StrategyReport:
    """Performance summary and dated return series for an unbatched strategy."""

    raw: BacktestResult
    dates: np.ndarray
    mode: Literal["top_k", "quantiles", "long_short"]

    @property
    def metrics(self) -> BacktestMetrics:
        """Return the underlying full-period metrics."""
        return self.raw.summary["all"]

    def _quantile_labels(self) -> tuple[str, ...]:
        count = self.raw.daily_returns.shape[0] - 1
        labels = tuple(f"Q{rank:02d}" for rank in range(1, count + 1))
        return (*labels, f"{labels[-1]}-{labels[0]}")

    def show(
        self, digits: int = 2, csv_path: str | PathLike | None = None, encoding: str = "utf-8-sig",
    ) -> Path | None:
        """Print the performance tables and optionally export their unrounded metrics."""
        if not isinstance(digits, Integral) or isinstance(digits, bool) or digits < 0:
            raise ValueError("digits must be a nonnegative integer")

        quantiles = self._quantile_labels() if self.mode == "quantiles" else ()
        full_period = _format_metrics(self.metrics, int(digits), self.raw.equity_curve[..., -1])
        _print_metrics_table(
            "策略绩效  Strategy performance",
            ("组合", "Portfolio") if quantiles else ("区间", "Period"),
            [(quantiles[-1] if quantiles else "全区间 / All", *full_period[-1])],
            include_nav=True,
        )

        slice_rows = []
        for name, metrics in self.raw.summary.items():
            if name == "all":
                continue
            values = _format_metrics(metrics, int(digits))
            if quantiles:
                slice_rows.extend(
                    (f"{name} / {portfolio}", *row)
                    for portfolio, row in zip(quantiles, values, strict=True)
                )
            else:
                slice_rows.append((name, *values[0]))
        if slice_rows:
            _print_metrics_table(
                "\n分段对比  Period comparison",
                ("区间 / 组合", "Period / Portfolio") if quantiles else ("区间", "Period"),
                slice_rows,
            )

        if quantiles:
            _print_metrics_table(
                "\n分层单调性  Quantile monotonicity",
                ("组合", "Portfolio"),
                [(portfolio, *row) for portfolio, row in zip(quantiles, full_period, strict=True)],
                include_nav=True,
            )

        if csv_path is None:
            return None
        path = Path(csv_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = tuple(key for key, _, _, _ in _METRIC_COLUMNS)
        with path.open("w", encoding=encoding, newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("slice", "portfolio", *columns, "final_nav"))
            for name, metrics in self.raw.summary.items():
                values = [getattr(metrics, key) for key in columns]
                if name == "all":
                    values.append(self.raw.equity_curve[..., -1])
                rows = torch.stack(values, dim=-1).detach().cpu().reshape(-1, len(values)).tolist()
                for portfolio, row in zip(quantiles or (self.mode,), rows, strict=True):
                    writer.writerow((name, portfolio, *row, *(("",) if name != "all" else ())))
        return path

    def to_dataframe(self) -> pd.DataFrame:
        """Export unrounded values indexed by date and, for quantiles, portfolio."""
        try:
            import pandas as pd
        except ModuleNotFoundError as exc:
            if exc.name != "pandas":
                raise
            raise ImportError("StrategyReport.to_dataframe() requires pandas. Run `pip install pandas`.") from exc

        series = {
            "net_return": self.raw.daily_returns.detach().cpu().numpy(),
            "turnover": self.raw.daily_turnover.detach().cpu().numpy(),
            "nav": self.raw.equity_curve.detach().cpu().numpy(),
            "cum_pnl": self.raw.cum_pnl.detach().cpu().numpy(),
        }
        dates = pd.DatetimeIndex(self.dates, name="date")
        if self.mode == "quantiles":
            index = pd.MultiIndex.from_product(
                (dates, self._quantile_labels()), names=("date", "portfolio"),
            )
            return pd.DataFrame({key: values.T.reshape(-1) for key, values in series.items()}, index=index)
        return pd.DataFrame(series, index=dates)
