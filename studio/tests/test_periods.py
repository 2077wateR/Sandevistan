"""Calendar planning and independent multi-window portfolio regressions."""

import copy

import pytest

from studio import assistant, devices, engine, jobs, market, server
from studio.templates import default_config


def period(start, end):
    return {"start": start, "end": end}


@pytest.mark.parametrize(
    "ranges",
    [
        None,
        {},
        ["2024"],
        [{"start": "2024-01-01"}],
        [period("2023-02-29", "2023-03-07")],
        [period("2024-01-02", "2025-12-31")],
        [period("2023-01-01", "2023-01-01")],
        [period("2023-01-02", "2023-01-01")],
        [period("2023-01-01", "2023-04-01")] * 2,
        [period("2023-01-01", "2023-04-01") | {"dataset": "daily"}],
        [period("2023-01-01", "2023-04-01")] * market.MAX_RANGES,
    ],
)
def test_invalid_windows_rejected(ranges):
    with pytest.raises(ValueError, match="时段"):
        engine.validate(default_config("demo") | {"extraRanges": ranges})


def test_all_periods_checked_before_computing(monkeypatch):
    def no_gpu(*_):
        pytest.fail("calendar checks must not construct GPU data")

    monkeypatch.setattr(market, "demo", no_gpu)
    cfg = default_config("demo")
    for extra, issue in [
        (period("2020-01-01", "2024-02-28"), "超出数据范围"),
        (period("2025-03-01", "2025-03-03"), "不足两个交易日"),
        (period("2022-01-03", "2022-01-12"), "不足两个交易日"),
    ]:
        check = server.post("/api/validate", cfg | {"extraRanges": [extra]})
        assert "时段 2" in check["rangeIssue"] and issue in check["rangeIssue"]
    cfg.update(axes=[{"name": "w", "values": list(range(256))}], code="score = close * w")
    assert (
        "16 万"
        in server.post("/api/validate", cfg | {"extraRanges": [period("2024-01-01", "2024-12-31")]})[
            "rangeIssue"
        ]
    )


@pytest.mark.parametrize("dataset", ["demo", "csv"])
def test_independent_windows_match_standalone_runs(tmp_path, monkeypatch, dataset):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not devices.supports_cuda(torch.cuda.get_device_capability()):
        pytest.skip("requires a supported CUDA GPU")
    for module in (market, jobs):
        monkeypatch.setattr(module, "STATE", tmp_path)
    cfg = default_config("demo") | period("2024-01-02", "2024-04-07")
    extras = [period("2023-12-01", "2024-03-02"), period("2024-03-05", "2024-04-07")]
    if dataset == "csv":
        # Prices vary across regimes. Every period must pay its own opening fee.
        lines = ["date,code,close"]
        for i in range(1, 24):
            lines.extend([f"2024-01-{i:02},A,{100 + i}", f"2024-01-{i:02},B,{120 - i}"])
        source = market.import_csv("\n".join(lines).encode(), "two assets")
        cfg.update(
            dataset=source["id"],
            mode="top_k",
            topK=1,
            start=source["start"],
            end=source["end"],
            code="score = close",
            axes=[],
            lag=0,
            feeBps=10,
            rebalance=4,
        )
        extras = [period("2024-01-13", "2024-01-18"), period("2024-01-03", "2024-01-07")]
    multi = cfg | {"extraRanges": extras}
    expected = [engine.evaluate(cfg | window, 0) for window in [{}, *extras]]
    events = []
    result = engine.evaluate(multi, 0, lambda *args: events.append(args))
    assert result["config"] == multi
    assert server.post("/api/validate", multi)["rangeDays"] == [len(r["dates"]) for r in expected]
    for i, (standalone, part) in enumerate(zip(expected, [result, *result["extraResults"]], strict=True)):
        for key in ("dates", "baseDate", "rows", "benchmark"):
            assert part[key] == standalone[key]
        assert "extraResults" not in standalone
        if i:
            assert part["start"] == extras[i - 1]["start"] and part["end"] == extras[i - 1]["end"]
        if dataset == "csv":
            assert part["rows"][0]["curves"]["turnover"][0] == 1.0
    if dataset == "csv":
        without = multi | {"useBenchmark": False}
        unchecked = engine.evaluate(without, 0)
        jobs.check_result(unchecked, without, engine.validate(without).combos)
        for baseline, part in zip(expected, [unchecked, *unchecked["extraResults"]], strict=True):
            assert part["benchmark"] is None
            assert part["dates"] == baseline["dates"]
            assert part["rows"] == baseline["rows"]
    total = len(result["rows"]) * 3
    assert events[-1][:2] == (total, total)
    assert [e[0] for e in events] == sorted(e[0] for e in events)
    assert all(e[1] == total for e in events)
    assert "时段 3/3" in events[-1][-1]
    combos = engine.validate(multi).combos
    jobs.check_result(result, multi, combos)
    with pytest.raises(ValueError, match="时段"):
        jobs.check_result(result | {"extraResults": []}, multi, combos)
    wrong = copy.deepcopy(result)
    wrong["extraResults"][0]["rows"].pop()
    with pytest.raises(ValueError, match="参数组合"):
        jobs.check_result(wrong, multi, combos)
    wrong = copy.deepcopy(result)
    wrong["rows"][0]["params"] = {"unexpected": 4}
    with pytest.raises(ValueError, match="参数组合"):
        jobs.check_result(wrong, multi, combos)
    wrong = copy.deepcopy(result)
    wrong["extraResults"][1]["rows"][0]["curves"]["gain"].pop()
    with pytest.raises(ValueError, match="时段 3"):
        jobs.check_result(wrong, multi, combos)
    key = "a" * 32
    jobs.persist(result, key)
    summary = jobs.history()[0]
    assert summary["count"] == len(result["rows"]) and summary["config"] == multi
    for i in range(3):
        viewed, row = assistant._context({"runId": key, "rangeIndex": i, "rowId": 0})
        assert viewed["dates"] == expected[i]["dates"]
        assert row == expected[i]["rows"][0]
    with pytest.raises(ValueError, match="时段"):
        assistant._context({"runId": key, "rangeIndex": -1})
