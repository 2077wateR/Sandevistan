"""Register a local Twelve Data export with Studio. No API calls or credentials."""

import argparse
import csv
import hashlib
import math
import re
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import market

GROUPS = {
    "Magnificent Seven": "美股七姐妹",
    "US ETF": "美股指数 ETF",
    "Asia ETF": "亚洲市场 ETF",
    "US Stock": "热门美股",
}


def _register(path, name, instruments):
    """Only the local, catalogued import can exceed the HTTP upload's 200,000 rows."""
    # Up to 40 symbols fit in the regular loader even with all 5,000 dates.
    if len(instruments) <= 40:
        return market.import_csv(path.read_bytes(), name, instruments=instruments)
    if len(instruments) > 10_000:
        raise ValueError("对齐后的数据过大，请缩小时间或标的范围")
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    key = "csv-" + digest.hexdigest()[:20]
    codes = {code: i for i, code in enumerate(sorted(instruments))}
    # Use one dense block per observed date instead of millions of Python row dictionaries.
    rows = {}
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        keys = market.csv_fields(reader)
        close = keys.index("close")
        for line, row in enumerate(reader, 2):
            day, code, values = market.csv_observation(row, keys, line)
            if code not in codes:
                raise ValueError("标的清单与行情代码不匹配")
            if day not in rows:
                n = len(rows) + 1
                # A second US snapshot spans nearly 1,600 symbols over 2,514 sessions.
                # Keep this larger allowance local to catalogued offline imports.
                if n > 5000 or n * len(codes) > 4_000_000:
                    raise ValueError("对齐后的数据过大，请缩小时间或标的范围")
                rows[day] = np.full((len(codes), len(keys)), np.nan)
            block = rows[day]
            column = codes[code]
            if not math.isnan(block[column, close]):
                raise ValueError(f"CSV 第 {line} 行日期与代码重复")
            block[column] = tuple(values.values())
            count += 1
    days = sorted(rows)
    dates = np.asarray(days, dtype="datetime64[D]")
    fields = [*keys, "returns"]
    if "amount" in keys and "volume" in keys:
        fields.append("vwap")
    meta = market.dataset_meta(key, name, dates, len(codes), fields)
    meta.update(rows=count, provider="Twelve Data")
    data = np.stack([rows.pop(day) for day in days])
    observed = ~np.isnan(data[:, :, close])
    if not observed.any(axis=0).all():
        raise ValueError("标的清单与行情代码不匹配")
    panels = {k: np.ascontiguousarray(data[:, :, i], dtype=np.float64) for i, k in enumerate(keys)}

    def items():
        # Retain full precision for the daily history. Gaps stay NaN in the backtest panel only.
        for code, col in codes.items():
            bars = []
            for index in np.flatnonzero(observed[:, col]):
                values = dict(zip(keys, data[index, col].tolist()))
                bars.append([days[index], *(values.get(k) for k in market.BASE)])
            yield {**instruments[code], "code": code, "bars": bars}

    return market.store_csv(meta, dates, panels, items())


def install(folder):
    """Read a combined export and derive every basket from the same observed bars."""
    sources = [p for p in folder.glob("all_*.csv") if re.fullmatch(r"all_[0-9]+\.csv", p.name)]
    if len(sources) != 1:
        raise ValueError("目录中应恰有一份 all_数字.csv 格式的日线长表")
    instruments = {}
    baskets = {title: set() for title in GROUPS.values()}
    china = set()
    with (folder / "instruments.csv").open(encoding="utf-8-sig", newline="") as file:
        for item in csv.DictReader(file):
            code, group = item["code"], item["group"]
            if not code or code in instruments or group not in GROUPS or item["currency"] != "USD":
                raise ValueError("标的清单含重复代码、未知分组或非美元标的")
            instruments[code] = {
                "label": item["label"],
                "market": item["exposure"],
                "name": item["instrument"],
                "benchmark": item["benchmark"],
            }
            if item.get("note"):
                instruments[code]["note"] = item["note"]
            baskets[GROUPS[group]].add(code)
            if group == "Asia ETF" and item["exposure"] == "中国 A 股":
                china.add(code)

    # A-shares form a subset of Asia. Keep them once in both Asia and the full export.
    if 2 <= len(china) < len(baskets[GROUPS["Asia ETF"]]):
        baskets["A 股 ETF"] = china
    baskets = {name: codes for name, codes in baskets.items() if codes}
    if not instruments or any(len(codes) < 2 for codes in baskets.values()):
        raise ValueError("每个回测分组至少需要两个标的")
    # A single-group export has just one content ID and must not overwrite its own name.
    if len(baskets) == 1:
        return [_register(sources[0], next(iter(baskets)), instruments)]

    # Spool subsets to disk, so even a full decade of US equities never has to be
    # held in memory as CSV bytes, a decoded string and a nested list at once.
    with tempfile.TemporaryDirectory() as tmp:
        paths = {name: Path(tmp) / f"{n}.csv" for n, name in enumerate(baskets)}
        with ExitStack() as stack:
            source = stack.enter_context(sources[0].open(encoding="utf-8-sig", newline=""))
            reader = csv.reader(source, strict=True)
            header = next(reader, [])
            if "code" not in header:
                raise ValueError("CSV 表头缺少标的代码")
            column = header.index("code")
            writers = {code: [] for code in instruments}
            for name, codes in baskets.items():
                file = stack.enter_context(paths[name].open("w", encoding="utf-8", newline=""))
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(header)
                for code in codes:
                    writers[code].append(writer)
            seen = set()
            for row in reader:
                if not row:
                    continue
                if len(row) != len(header) or row[column] not in instruments:
                    raise ValueError("标的清单与行情代码不匹配或行情字段数有误")
                seen.add(row[column])
                for writer in writers[row[column]]:
                    writer.writerow(row)
            if seen != set(instruments):
                raise ValueError("标的清单与行情代码不匹配")
        result = [_register(sources[0], "Twelve Data 全集", instruments)]
        for name, codes in baskets.items():
            result.append(_register(paths[name], name, {code: instruments[code] for code in codes}))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从本机 combined_N 文件夹导入 Twelve Data 日线")
    parser.add_argument("folder", type=Path)
    for dataset in install(parser.parse_args().folder):
        print(dataset["id"], dataset["name"], dataset["count"], dataset["rows"])
