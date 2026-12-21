"""Use local sovereign yield curves for Studio's annualized Sharpe ratios."""

from bisect import bisect_right
import csv
from datetime import date
from functools import lru_cache
import math
import os
from pathlib import Path

from . import market, stocks

ANNUAL_PERIODS = 252
_DAYS = {
    "0S": 0, "1M": 30, "1.5M": 45, "2M": 60, "3M": 90, "4M": 120, "6M": 180, "9M": 270,
    **{f"{years}Y": 365 * years for years in (*range(1, 11), 15, 20, 30, 40, 50)},
}
_CURRENCIES = {"CN": "CNY", "US": "USD"}


def directory():
    if os.name == "nt":
        data = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    else:
        data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return Path(os.environ.get("SDV_STUDIO_RISK_FREE", data / "Sandevistan/Studio/risk-free")).expanduser()


def currency(source):
    """Resolve a single supported currency from the dataset's trading market."""
    if source.get("provider") == "Twelve Data":
        return "USD"
    group = source.get("group")
    if group and group != "auto":
        return _CURRENCIES.get(group)
    key = source["id"]
    if key == "daily":
        if source.get("name") == "A 股全市场":
            return "CNY"
        if not (market.DAILY / "codes.npy").is_file():
            return None
        _, _, codes = stocks._daily_index()
        instruments = ({"code": code} for code in codes)
    elif key.startswith("csv-"):
        archive = market.csv_path(key).with_suffix(".bars")
        with market.file_lock:
            if not archive.is_file():
                return None
            stat = archive.stat()
            instruments = stocks._index(archive, (stat.st_ino, stat.st_size, stat.st_mtime_ns))
    else:
        return None
    groups = {stocks._group(source, instrument) for instrument in instruments}
    return _CURRENCIES.get(groups.pop()) if len(groups) == 1 else None


@lru_cache(maxsize=8)
def _read_curve(path, revision):
    days, quotes = [], []
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            records = csv.DictReader(handle)
            columns = records.fieldnames
            if not columns or columns[0] != "date" or len(columns) < 2 or len(columns) != len(set(columns)):
                raise ValueError
            tenors = sorted(columns[1:], key=_DAYS.__getitem__, reverse=True)
            for row in records:
                day = date.fromisoformat(row["date"])
                if (days and day <= days[-1]) or None in row or any(row[tenor] is None for tenor in tenors):
                    raise ValueError
                rates = [(tenor, float(row[tenor])) for tenor in tenors if row[tenor].strip()]
                if any(not math.isfinite(rate) or rate <= -1 for _, rate in rates):
                    raise ValueError
                days.append(day)
                quotes.append(rates)
        if not days:
            raise ValueError
    except (ValueError, TypeError, KeyError, UnicodeError, csv.Error):
        raise ValueError(f"无风险利率文件 {path.name} 格式无效") from None
    return days, quotes


def basis(market_currency, start, end):
    """Use the longest available tenor within the actual backtest span."""
    if market_currency is None:
        return {"annualRate": 0.0, "reason": "market"}
    missing = {"annualRate": 0.0, "currency": market_currency, "reason": "coverage"}
    path = directory() / f"{market_currency}.csv"
    try:
        stat = path.stat()
        days, quotes = _read_curve(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
    except FileNotFoundError:
        return missing
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    index = bisect_right(days, first) - 1
    if index < 0:
        return missing
    quote_date = days[index]
    # U.S. federal holidays can fall on stock exchange trading days. Use
    # the last published observation in that case and cap staleness at a week.
    max_gap = 7 if market_currency == "USD" else 0
    if (first - quote_date).days > max_gap:
        return missing
    span = (last - first).days
    for tenor, rate in quotes[index]:
        if _DAYS[tenor] <= span and rate != 0:
            return {"annualRate": rate, "currency": market_currency, "date": quote_date.isoformat(), "tenor": tenor}
    return missing


def annualized_daily_rate(rate):
    return ANNUAL_PERIODS * ((1 + rate) ** (1 / ANNUAL_PERIODS) - 1)


def adjust_sharpe(metrics, adjustment):
    # Subtracting a constant from daily returns leaves their volatility intact.
    volatility = metrics.get("annual_vol")
    if adjustment and volatility and metrics.get("sharpe") is not None:
        metrics["sharpe"] -= adjustment / volatility


def apply_report(report):
    parts = [part for part in (report, *report.get("extraResults", []))
             if "riskFree" not in part and part.get("baseDate") and part.get("dates")]
    if not parts:
        return False
    selected_currency = currency(report["source"])
    for part in parts:
        rate = basis(selected_currency, part["baseDate"], part["dates"][-1])
        adjustment = annualized_daily_rate(rate["annualRate"])
        for row in part["rows"]:
            adjust_sharpe(row["metrics"], adjustment)
        part["riskFree"] = rate
    return True
