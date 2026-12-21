"""Reproducible Studio comparison. No network or external market files.

Run the same script with each installation's Python 3.12 interpreter:
    python validate_studio.py --root /path/to/kit --output report.json
Use --compare reference.json to compare the complete output of another host.
Pass --csv sample.csv to keep a copy of the synthetic data for the Studio UI.
"""
import argparse
from datetime import date, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def sample():
    # Integer-only input generation keeps CSV bytes independent of CUDA RNG, OS
    # newlines, time zones and math libraries. No real tickers or observations.
    prices = [7800 + 37 * i for i in range(160)]
    rows = ["date,code,close,volume\n"]
    day = date(2023, 10, 2)
    while day <= date(2025, 7, 1):
        if day.weekday() < 5:
            for i, price in enumerate(prices):
                key = f"{day},模拟{i:03d}"
                val = int.from_bytes(sha256(key.encode()).digest()[:8], "big")
                p = price * (9805 + val % 401) // 10000
                prices[i] = p
                volume = 0 if val % 101 == 0 else 7000 + (val >> 32) % 128000
                if i and val % 353 == 0:
                    continue
                rows.append(f"{key},{p // 100}.{p % 100:02d},{volume}\n")
        day += timedelta(days=1)
    return "".join(rows).encode("utf-8-sig")


def run(args, temp):
    os.environ["SDV_STUDIO_HOME"] = temp
    os.environ["SDV_STUDIO_DAILY"] = str(Path(temp) / "nodata")
    sys.path.insert(0, str(args.root.resolve()))
    import torch
    from studio import engine, market, templates

    data = sample()
    if args.csv:
        args.csv.write_bytes(data)
    metadata = market.import_csv(data, "跨平台模拟日线")
    cfg = templates.default_config(metadata["id"])
    cfg.update(start="2024-01-02", end="2024-06-30",
               extraRanges=[{"start": "2025-01-03", "end": "2025-06-30"}])
    print("GPU", torch.cuda.get_device_name(0), "data", metadata["rows"], "records", flush=True)
    results = {}
    for mode in ("long_short", "top_k"):
        result = engine.evaluate(cfg | {"mode": mode}, 0)
        parts = [result, *result["extraResults"]]
        assert [len(p["dates"]) for p in parts] == [128, 126]
        assert [len(p["rows"]) for p in parts] == [12, 12]
        results[mode] = [{"dates": p["dates"], "rows": p["rows"]} for p in parts]
        print("PASS", mode, "2 periods x 12 combinations", flush=True)
    demo = market.demo(torch.device("cuda"))["close"].cpu().numpy()
    return {"gpu": torch.cuda.get_device_name(0), "csv_sha256": sha256(data).hexdigest(),
            "csv_rows": metadata["rows"], "demo_sha256": sha256(demo.tobytes()).hexdigest(),
            "demo_close": demo[100, :8].tolist(), "results": results}


def compare(reference, result):
    import numpy as np

    assert reference["csv_sha256"] == result["csv_sha256"]
    assert reference["results"].keys() == result["results"].keys()
    print("Same built-in demo input:", reference["demo_sha256"] == result["demo_sha256"])
    print("CSV SHA256", result["csv_sha256"])
    summary = {}
    for mode, windows in result["results"].items():
        stats = {}
        for left, right in zip(reference["results"][mode], windows, strict=True):
            assert left["dates"] == right["dates"]
            for a, b in zip(left["rows"], right["rows"], strict=True):
                assert a["id"] == b["id"] and a["params"] == b["params"]
                for group in ("metrics", "curves", "periods"):
                    assert a[group].keys() == b[group].keys()
                    for key in a[group]:
                        x = np.asarray(a[group][key], dtype="d")
                        y = np.asarray(b[group][key], dtype="d")
                        assert x.shape == y.shape
                        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-7, equal_nan=True,
                                                   err_msg=f"{mode} {group} {key}")
                        prev = stats.setdefault(group, {"count": 0, "max_diff": 0})
                        prev["count"] += x.size
                        diff = float(np.nan_to_num(np.abs(x - y)).max())
                        prev["max_diff"] = max(prev["max_diff"], diff)
        print("PASS", mode, stats)
        summary[mode] = stats
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        result = run(args, directory)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    if args.compare:
        compare(json.loads(args.compare.read_bytes()), result)

