"""Use local yield curves for Studio's annualized Sharpe ratios."""

from bisect import bisect_right
import csv
from datetime import date
from functools import lru_cache
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from . import market, stocks

ANNUAL_PERIODS = 252
MAX_UPLOAD = 2 * 1024**2
DEFAULT_CURVE = "zero"
_DAYS = {
    "0S": 0, "1M": 30, "1.5M": 45, "2M": 60, "3M": 90, "4M": 120, "6M": 180, "9M": 270,
    **{f"{years}Y": 365 * years for years in (*range(1, 11), 15, 20, 30, 40, 50)},
}
_CURRENCIES = {"CN": "CNY", "US": "USD"}
_CUSTOM = re.compile(r"curve-[a-f0-9]{24}")
_SINGLE_RATE = "annual_rate"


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


def _parse_curve(handle, *, custom=False):
    records = csv.DictReader(handle, strict=True)
    columns = records.fieldnames
    if not columns or columns[0] != "date" or len(columns) < 2 or len(columns) != len(set(columns)):
        raise ValueError
    if custom and columns[1:] == [_SINGLE_RATE]:
        tenors = [_SINGLE_RATE]
    else:
        tenors = sorted(columns[1:], key=_DAYS.__getitem__, reverse=True)
    days, quotes = [], []
    for row in records:
        day = date.fromisoformat(row["date"])
        if (
            (days and day <= days[-1]) or None in row or any(row[tenor] is None for tenor in tenors)
            or (custom and row["date"] != day.isoformat())
        ):
            raise ValueError
        rates = [(tenor, float(row[tenor])) for tenor in tenors if row[tenor].strip()]
        if any(not math.isfinite(rate) or rate <= -1 for _, rate in rates):
            raise ValueError
        days.append(day)
        quotes.append(rates)
    if not days or (custom and not any(quotes)):
        raise ValueError
    return days, quotes


@lru_cache(maxsize=8)
def _read_curve(path, revision, *, custom=False):
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return _parse_curve(handle, custom=custom)
    except (ValueError, TypeError, KeyError, csv.Error):
        raise ValueError(f"无风险利率文件 {path.name} 格式无效") from None


def import_curve(payload, filename):
    if not payload or len(payload) > MAX_UPLOAD or not filename.lower().endswith(".csv"):
        raise ValueError("请选择不超过 2 MiB 的曲线 CSV 文件")
    try:
        days, _ = _parse_curve(io.StringIO(payload.decode("utf-8-sig"), newline=""), custom=True)
    except (ValueError, TypeError, KeyError, csv.Error):
        raise ValueError("曲线 CSV 格式无效，请检查表头、日期顺序和利率数值") from None

    key = "curve-" + sha256(payload).hexdigest()[:24]
    stem = filename.replace("\\", "/").split("/")[-1][:-4]
    name = "".join(c for c in stem if c.isprintable()).strip()[:80]
    descriptor = {
        "id": key, "name": name or key, "start": days[0].isoformat(), "end": days[-1].isoformat(),
    }
    root = directory() / "custom"
    base = root / key
    root.mkdir(parents=True, exist_ok=True)
    if not base.is_dir():
        with TemporaryDirectory(dir=root, prefix=".import-") as temp:
            staged = Path(temp)
            (staged / "curve.csv").write_bytes(payload)
            (staged / "info.json").write_text(json.dumps(descriptor), encoding="utf-8")
            try:
                staged.rename(base)
            except OSError:
                # An identical concurrent import may have published the curve.
                if not base.is_dir():
                    raise
    return _descriptor(key)


def _descriptor(key):
    base = directory() / "custom" / key
    try:
        if not (base / "curve.csv").is_file():
            raise FileNotFoundError
        return json.loads((base / "info.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError("本机缺少所选无风险利率曲线，请重新导入 CSV 或选择其他曲线") from None


def catalog():
    root = directory() / "custom"
    curves = [_descriptor(base.name) for base in root.glob("curve-*")
              if _CUSTOM.fullmatch(base.name) and (base / "info.json").is_file()
              and (base / "curve.csv").is_file()]
    return sorted(curves, key=lambda curve: (curve["name"].casefold(), curve["id"]))


def validate_selection(selection):
    if not isinstance(selection, str) or (
        selection not in (DEFAULT_CURVE, "auto", "CNY", "USD") and not _CUSTOM.fullmatch(selection)
    ):
        raise ValueError("年化无风险利率来源无效")


def require_available(cfg):
    selection = cfg.get("riskFreeCurve", DEFAULT_CURVE)
    if _CUSTOM.fullmatch(selection):
        _descriptor(selection)


def configured_curve(cfg):
    selection = cfg.get("riskFreeCurve", DEFAULT_CURVE)
    return DEFAULT_CURVE if selection == "auto" else selection


def select_basis(cfg, source, start, end, *, legacy_auto=False):
    selection = cfg.get("riskFreeCurve", DEFAULT_CURVE) if legacy_auto else configured_curve(cfg)
    if selection == DEFAULT_CURVE:
        return {"annualRate": 0.0, "reason": "zero"}
    if selection == "auto":
        return basis(currency(source), start, end)
    if selection in ("CNY", "USD"):
        return basis(selection, start, end)
    validate_selection(selection)
    descriptor = _descriptor(selection)
    path = directory() / "custom" / selection / "curve.csv"
    stat = path.stat()
    days, quotes = _read_curve(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size), custom=True)
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    missing = {"annualRate": 0.0, "curveName": descriptor["name"], "reason": "coverage"}
    if not days[0] <= first <= days[-1]:
        return missing
    index = bisect_right(days, first) - 1
    span = (last - first).days
    for tenor, rate in quotes[index]:
        if tenor == _SINGLE_RATE or _DAYS[tenor] <= span:
            selected = {"annualRate": rate, "curveName": descriptor["name"], "date": days[index].isoformat()}
            if tenor != _SINGLE_RATE:
                selected["tenor"] = tenor
            return selected
    return missing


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
    for part in parts:
        rate = select_basis(report["config"], report["source"], part["baseDate"], part["dates"][-1])
        adjustment = annualized_daily_rate(rate["annualRate"])
        for row in part["rows"]:
            adjust_sharpe(row["metrics"], adjustment)
        part["riskFree"] = rate
    return True
