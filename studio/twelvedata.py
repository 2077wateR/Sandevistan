"""Register a local Twelve Data export with Studio. No API calls or credentials."""

import argparse
import csv
import io
import re
from pathlib import Path

from .market import import_csv

GROUPS = {
    "Magnificent Seven": "美股七姐妹",
    "US ETF": "美股指数 ETF",
    "Asia ETF": "亚洲市场 ETF",
}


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
            if code in instruments or group not in GROUPS or item["currency"] != "USD":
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
    raw = sources[0].read_bytes()
    stream = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    header = next(stream)
    column = header.index("code")
    rows = [row for row in stream if row]
    if any(len(row) != len(header) for row in rows) or {r[column] for r in rows} != set(instruments):
        raise ValueError("标的清单与行情代码不匹配或行情字段数有误")
    if any(len(codes) < 2 for codes in baskets.values()):
        raise ValueError("每个回测分组至少需要两个标的")

    result = [import_csv(raw, "Twelve Data 全集", instruments=instruments)]
    for title, codes in baskets.items():
        buf = io.StringIO(newline="")
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(row for row in rows if row[column] in codes)
        labels = {code: instruments[code] for code in codes}
        result.append(import_csv(buf.getvalue().encode(), title, instruments=labels))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从本机 combined_N 文件夹导入 Twelve Data 日线")
    parser.add_argument("folder", type=Path)
    for dataset in install(parser.parse_args().folder):
        print(dataset["id"], dataset["name"], dataset["count"], dataset["rows"])
