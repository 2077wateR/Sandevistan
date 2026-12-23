"""GPU-only strategy evaluation using the Sandevistan grid engine."""

import ast
import math
import re
import time
from collections import defaultdict
from contextlib import ExitStack
from datetime import date
from functools import partial
from itertools import islice, pairwise

from . import market_sync, parallel, remote_package, risk_free
from .devices import supports_cuda
from .formula import Formula, number
from .market import MAX_RANGES, REPLICA_REQUIRED, load_market, requested_ranges
from .templates import DEFAULT_SELECTION, DEFAULT_TOP_K, VOLUME_REVERSAL_CODE


def _factor_operator(sdv, op, *args):
    if op == "macd":
        return sdv.macd(*args)[2]
    if op == "cs_rank_avg":
        return sdv.cs_rank(*args, ties="average")
    if op in ("finite_or_zero", "finite_or"):
        value = args[0]
        replacement = 0.0 if op == "finite_or_zero" else args[1]
        return sdv.where(sdv.le(sdv.abs(value), float.fromhex("0x1.fffffffffffffp1023")), value, replacement)
    if op == "pow_value":
        return sdv.power(*args)
    return getattr(sdv, op)(*args)


def strategy_config(cfg, formula):
    """Keep saved configurations compatible while using code for execution and reports."""
    if formula.portfolio:
        return {"topK": DEFAULT_TOP_K, **cfg, **formula.portfolio}
    if formula.signals and cfg.get("mode") != "signals":
        return {"topK": DEFAULT_TOP_K, **cfg, "mode": "signals", "rebalance": 1}
    return cfg


def portfolio_patch(cfg, changes):
    """Translate assistant edits to the declaration when code owns the portfolio."""
    if "code" in changes or not changes.keys() & {"mode", "rebalance", "topK", "longPct", "shortPct"}:
        return changes
    if not isinstance(cfg.get("code"), str) or "portfolio" not in cfg["code"]:
        return changes
    formula = Formula(cfg["code"], cfg.get("axes"), stream=True)
    if formula.portfolio_node is None:
        return changes
    selected = strategy_config(cfg, formula) | changes
    mode = selected["mode"]
    if mode not in ("top_k", "long_short"):
        return changes
    score = formula.portfolio_score
    args = [ast.get_source_segment(cfg["code"], score)] if score is not None else []
    if mode == "top_k":
        name = "long_top_k"
        args.append(f"k={selected['topK']}")
    else:
        name = "long_short"
        long_pct, short_pct = selection_percentages(selected)
        args.extend((f"long_pct={long_pct / 100:.4f}", f"short_pct={short_pct / 100:.4f}"))
    args.append(f"rebalance_every={selected['rebalance']}")
    declaration = f"portfolio = {name}({', '.join(args)})"
    lines = cfg["code"].splitlines(keepends=True)
    node = formula.portfolio_node
    before = lines[node.lineno - 1].encode()[:node.col_offset].decode()
    after = lines[node.end_lineno - 1].encode()[node.end_col_offset:].decode()
    code = "".join(lines[:node.lineno - 1]) + before + declaration + after + "".join(lines[node.end_lineno:])
    return changes | {"code": code}


def selection_percentages(cfg):
    """Missing cutoffs in saved strategies mean the original two outer fifths."""
    long_pct = cfg.get("longPct", DEFAULT_SELECTION["longPct"])
    short_pct = cfg.get("shortPct", DEFAULT_SELECTION["shortPct"])
    for value in (long_pct, short_pct):
        if not number(value, 0.01, 99.99) or round(value, 2) != value:
            raise ValueError("做多和做空比例均须在 0.01% 至 99.99% 之间，最多两位小数")
    if round(long_pct * 100) + round(short_pct * 100) > 10000:
        raise ValueError("做多和做空比例之和不能超过 100%")
    return long_pct, short_pct


def custom_selection(cfg):
    """Old workers can echo a config unchanged while still computing fixed fifths."""
    if cfg.get("mode") == "long_short":
        cutoffs = selection_percentages(cfg)
        if cutoffs != (20, 20):
            return list(cutoffs)
    return None


def _validate_ranges(cfg):
    extra = cfg.get("extraRanges", [])
    if not isinstance(extra, list) or len(extra) >= MAX_RANGES:
        raise ValueError(f"请提供有效的时段列表，含主时段最多 {MAX_RANGES} 段")
    seen = {}
    for index, window in enumerate(requested_ranges(cfg), 1):
        label = f"时段 {index} 的" if extra else ""
        if not isinstance(window, dict) or set(window) != {"start", "end"}:
            raise ValueError(f"{label}起止日期格式无效")
        for field in ("start", "end"):
            value = window[field]
            if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d\d-\d\d", value):
                raise ValueError(f"请选择完整的{label}起止日期")
            try:
                date.fromisoformat(value)
            except ValueError:
                raise ValueError(f"{label}日期无效，请重新选择") from None
        key = window["start"], window["end"]
        if key[0] >= key[1]:
            raise ValueError(f"{label}开始日期应早于结束日期")
        if key in seen:
            raise ValueError(f"时段 {index} 与时段 {seen[key]} 重复，请调整或移除")
        seen[key] = index


def _step_signature(steps):
    return tuple((name, ast.dump(node)) for name, node in steps)


_VOLUME_REVERSAL = _step_signature(
    (stmt.targets[0].id, stmt.value) for stmt in ast.parse(VOLUME_REVERSAL_CODE).body
)


def _auto_volume_reversal(formula):
    if (not formula.stream or formula.signals or formula.static != {"window", "period"}
            or formula.params.keys() != {"window", "period", "weight"}
            or any(type(value) is not int for key in formula.static for value in formula.params[key])):
        return False
    steps = formula.steps
    if isinstance(formula.portfolio_score, ast.Name) and formula.portfolio_score.id == "score":
        steps = steps[:-1]
    return _step_signature(steps) == _VOLUME_REVERSAL


def validate(cfg, *, stream=False):
    if (
        not isinstance(cfg, dict)
        or not isinstance(cfg.get("name"), str)
        or not 1 <= len(cfg["name"].strip()) <= 60
    ):
        raise ValueError("策略名称应为 1 到 60 个字符")
    if not isinstance(cfg.get("dataset"), str) or not re.fullmatch(
        r"daily|demo|csv-[a-f0-9]{20}", cfg["dataset"]
    ):
        raise ValueError("请先选择有效的数据集")
    registered = None
    if "strategyId" in cfg:
        from .strategies import get_strategy

        registered = get_strategy(cfg["strategyId"])
        if cfg.get("code") != registered.code or cfg.get("mode") == "signals":
            raise ValueError("策略库条目需要使用登记的公式和组合回测模式")
    formula = Formula(cfg.get("code"), cfg.get("axes"), stream=stream, signals=cfg.get("mode") == "signals",
                      infer_strategy=True, registered=registered is not None)
    if registered is not None:
        registered.check_grid(formula.params)
    cfg = strategy_config(cfg, formula)
    if cfg.get("mode") not in ("top_k", "long_short", "signals"):
        raise ValueError("请选择 Top K 多头、按比例多空或条件交易")
    if type(cfg.get("useBenchmark", True)) is not bool:
        raise ValueError("对照基准设置无效")
    if type(cfg.get("runtimePeriods", False)) is not bool:
        raise ValueError("运行时周期设置无效")
    formula.auto_runtime_periods = "runtimePeriods" not in cfg and _auto_volume_reversal(formula)
    enabled = cfg.get("runtimePeriods", formula.auto_runtime_periods)
    formula.period_slots = formula.runtime_periods() if enabled else None
    history = cfg.get("warmupBars", 0)
    if type(history) is not int or not 0 <= history <= 4096:
        raise ValueError("预热交易日应为 0 至 4096 之间的整数")
    risk_free.validate_selection(cfg.get("riskFreeCurve", risk_free.DEFAULT_CURVE))
    if cfg["mode"] == "long_short" or (not formula.portfolio and ("longPct" in cfg or "shortPct" in cfg)):
        selection_percentages(cfg)
    for key, low, high, label in (
        ("rebalance", 1, 252, "调仓周期"),
        ("lag", 0, 1, "信号滞后"),
    ):
        if type(cfg.get(key)) is not int or not low <= cfg[key] <= high:
            raise ValueError(f"{label}应为 {low} 至 {high} 之间的整数")
    if (cfg["mode"] == "top_k" or not formula.portfolio) and (
        type(cfg.get("topK")) is not int or not 1 <= cfg["topK"] <= 10000
    ):
        raise ValueError("持仓数应为 1 至 10000 之间的整数")
    if not number(cfg.get("feeBps"), 0, 500):
        raise ValueError("单边费率应为 0 到 500 个基点")
    _validate_ranges(cfg)
    return formula


def batches(formula, assigned=None):
    """Group fixed rolling windows, then batch the remaining axes on device."""
    if assigned is None:
        assigned = range(len(formula.combos))
    it = iter(assigned)
    while block := list(islice(it, 32 if formula.stream else 256)):
        yield from _groups(formula, block)


def _groups(formula, assigned):
    from sandevistan._grid_tiles import PARAM_BATCH

    groups = defaultdict(list)
    for i in assigned:
        params = formula.combos[i]
        key = tuple((k, v) for k, v in params.items() if k in formula.static)
        groups[key].append(i)
    for key, group in groups.items():
        for i in range(0, len(group), PARAM_BATCH):
            indices = group[i : i + PARAM_BATCH]
            vectors = {
                name: [formula.combos[j][name] for j in indices]
                for name in formula.params
                if name not in formula.static
            }
            yield dict(key), indices, vectors


def _panels(torch, market, formula, device, *, use_benchmark=True):
    raw = {
        k: torch.as_tensor(v, device=device, dtype=torch.bool if k == "tradable_mask" else torch.float64)
        for k, v in market["panels"].items()
    }
    close = raw["close"]
    fwd = torch.as_tensor(market["nextClose"], device=device, dtype=torch.float64) / close - 1
    fwd.masked_fill_(~torch.isfinite(fwd) | (close <= 0), torch.nan)
    mask = torch.isfinite(close) & (close > 0)
    if "tradable_mask" in raw:
        mask &= raw["tradable_mask"]
    elif "volume" in raw:
        mask &= raw["volume"].isfinite() & (raw["volume"] > 0)
    if "returns" in formula.fields and "returns" not in raw:
        raw["returns"] = torch.cat((torch.full_like(fwd[:1], torch.nan), fwd[:-1]))
    if "vwap" in formula.fields and "vwap" not in raw and {"volume", "amount"} <= raw.keys():
        raw["vwap"] = torch.where(raw["volume"] > 0, raw["amount"] / raw["volume"], torch.nan)
    missing = set(formula.fields) - raw.keys()
    if missing:
        raise ValueError("数据缺少字段 " + "、".join(sorted(missing)))
    baseline = None
    if use_benchmark:
        # Equal weight at the trade date, including unavailable next prices with zero return.
        daily = torch.where(mask & fwd.isfinite(), fwd, 0).double().sum(1) / mask.sum(1).clamp_min(1)
        baseline = daily[market["offset"] :]
    return raw, fwd, mask, baseline


def _list(series):
    return [value if math.isfinite(value) else None for value in series.tolist()]


def _curves(equity):
    peak = equity.cummax(dim=-1).values.clamp_min(1)
    return equity - 1, equity / peak - 1


def _windows(dates):
    periods = {}
    for i, day in enumerate(dates):
        for key in (day[:7], day[:4]):
            periods.setdefault(key, [i, i + 1])[1] = i + 1
    return periods


def _rows(result, start, indices, formula, dates, *, binary=False):
    if isinstance(result, dict):
        from sandevistan._remote_summary import FIELDS

        metrics, previews = result["summaryMetrics"], result["summaryPreview"]
        if metrics.shape != (len(indices), len(FIELDS)) or previews.shape != (len(indices), min(32, len(dates))):
            raise ValueError("远端返回的指标或收益预览尺寸无效")
        for index, values, preview in zip(indices, metrics.tolist(), previews.tolist(), strict=True):
            yield {"id": index, "params": formula.combos[index], "preview": preview,
                   "metrics": {k: v if math.isfinite(v) else None for k, v in zip(FIELDS, values, strict=True)}}
        return

    import torch

    from sandevistan._grid_report import FULL_FIELDS, field_tensor
    from sandevistan.backtest import _equity

    portfolio = result.portfolio
    if portfolio is None or not portfolio.daily_returns.is_cuda:
        raise RuntimeError("没有收到 CUDA 组合结果")
    if formula.signals:
        # The execution kernel starts flat at the first trade date and only
        # returns settled days. It has no cross-sectional score to correlate.
        start = 0
    gains, draws = _curves(portfolio.equity_curve[:, start:])
    series = {
        "gain": gains,
        "draw": draws,
        "daily": portfolio.daily_returns[:, start:],
        "turnover": portfolio.daily_turnover[:, start:],
    }
    if formula.signals:
        names = (*FULL_FIELDS["portfolio"], *result.trades)
        values = [getattr(portfolio.summary["all"], key) for key in FULL_FIELDS["portfolio"]]
        values.extend(result.trades.values())
    else:
        series.update(ic=result.daily_ic[:, start:], rankIc=result.daily_rank_ic[:, start:])
        names = result.field_names
        values = [field_tensor(result, key, "all").double() for key in names]
    # Match the engine's limited-liability equity convention even on total loss.
    windows = _windows(dates)

    changes = torch.stack([_equity(series["daily"][:, a:b])[:, -1] for a, b in windows.values()], dim=1) - 1
    metrics = torch.stack(values, dim=1).tolist()
    periods = changes.tolist()
    if binary:
        # One bounded transfer, keeping the curves numeric until compression.
        values = torch.stack(tuple(series.values()), dim=1).double().cpu().numpy()
        host = {key: values[:, k] for k, key in enumerate(series)}
    else:
        host = {key: value.tolist() for key, value in series.items()}
    for j, index in enumerate(indices):
        curves = {
            key: values[j] if binary else [v if math.isfinite(v) else None for v in values[j]]
            for key, values in host.items()
        }
        summary = {key: v if math.isfinite(v) else None for key, v in zip(names, metrics[j], strict=True)}
        if formula.signals:
            summary.update(dict.fromkeys((*FULL_FIELDS["ic"], *FULL_FIELDS["rank_ic"])))
            curves.update(ic=[None] * len(dates), rankIc=[None] * len(dates))
        total = curves["gain"][-1]
        summary["total"] = float(total) if total is not None and math.isfinite(total) else None
        yield {
            "id": index,
            "params": formula.combos[index],
            "metrics": summary,
            "curves": curves,
            "periods": dict(zip(windows, periods[j], strict=True)),
        }


def evaluate(cfg, ordinal, progress=lambda *_: None, *, package=None, shard=None, demo_ordinal=None,
             allocation=None, pull=None, mining_session=None, emit=None, binary_curves=False, prefetch=None,
             session=None, summary_preview=False):
    started = time.monotonic()
    if emit is not None and (pull is None or mining_session is not None):
        raise ValueError("流式回测需要双向任务队列")
    formula = validate(cfg, stream=emit is not None)
    cfg = strategy_config(cfg, formula)
    runtime_periods = formula.period_slots
    windows = requested_ranges(cfg)
    count = len(formula.combos)
    if shard is not None and (not isinstance(shard, list) or len(shard) != 2):
        raise ValueError("显卡任务分配无效")
    if pull is not None:
        if not shard or allocation is not None:
            raise ValueError("显卡任务分配无效")
        parallel.validate_shard(count, len(windows), *shard)
        plan = None
    else:
        plan = parallel.partition(count, len(windows), *(shard or [0, 1]), allocation=allocation)
    if mining_session is not None:
        if not package or mining_session[0] != cfg["dataset"] or package.get("cache"):
            raise ValueError("请确认挖掘节点和要发送的数据集")
    elif package and cfg["dataset"].startswith("csv-") and not package.get("marketVersion"):
        raise ValueError(REPLICA_REQUIRED)
    if package and "marketVersion" in package and mining_session:
        raise ValueError("远端行情副本只支持日线回测")
    import torch

    if type(ordinal) is not int or ordinal < 0 or ordinal >= torch.cuda.device_count():
        raise ValueError("所选 CUDA 显卡不可用，请到计算资源页重新检测")
    device = torch.device("cuda", ordinal)
    if not supports_cuda(torch.cuda.get_device_capability(device)):
        raise ValueError("当前系统不支持所选显卡的计算能力")
    import sandevistan as sdv

    with torch.no_grad(), torch.cuda.device(device), ExitStack() as stack:
        total = 0 if plan is None else sum(map(len, plan))
        progress(0, total, "正在对齐行情")
        if cfg["mode"] == "long_short":
            long_pct, short_pct = selection_percentages(cfg)
            selection = {"long_pct": long_pct / 100, "short_pct": short_pct / 100}
        else:
            selection = {"top_k": cfg["topK"]}
        portfolio = None if formula.signals else sdv.PortfolioConfig(
            mode=cfg["mode"],
            annual_periods=252,
            fee_rate=cfg["feeBps"] / 10000,
            rebalance_every=cfg["rebalance"],
            **selection,
        )

        results, inputs = [], []
        completed = 0
        # A long sweep must not retain an entry per finished batch.
        steady_cells, steady_seconds, first = 0, 0., True

        def sample(cells, seconds):
            nonlocal steady_cells, steady_seconds, first
            if not first:
                steady_cells += cells
                steady_seconds += seconds
            first = False
        worker = None
        reuse_stats = {}
        stopped = False

        def claim(window, *, ahead=False):
            nonlocal total, stopped
            ids = prefetch(window) if ahead else pull(window)
            if ids is None and emit is not None and not ahead:
                stopped = True
                return []
            if not (
                isinstance(ids, list) and len(ids) <= (parallel.REMOTE_CLAIM if package and emit is not None else 32)
                and all(type(k) is int and 0 <= k < count for k in ids)
                and all(a < b for a, b in pairwise(ids))
            ):
                raise ValueError("显卡任务分配无效")
            total += len(ids)
            return ids

        def groups(window, ids):
            # Keep the GPU panels, native SSH session and context alive across
            # batches. Regular claims resume after the lookahead drains.
            while ids:
                if package and emit is None:
                    # A non-streaming partition can cover the whole window.
                    it = iter(ids)
                    while block := list(islice(it, parallel.REMOTE_CLAIM)):
                        yield batches(formula, block)
                else:
                    yield batches(formula, ids)
                ids = claim(window) if pull is not None else None

        # Generate the same seeded demo panels on one controller architecture.
        # _panels transfers them to the selected execution device if necessary.
        origin = torch.device("cuda", demo_ordinal) if cfg["dataset"] == "demo" and demo_ordinal is not None else device
        cached = key = None
        if session is not None:
            from .resident import Window, window_key

            key = window_key(cfg, formula, origin, device)
            cached = session.begin(key)
        markets = (cached.market,) if cached else load_market(cfg, formula, origin)
        for i, market in enumerate(markets):
            if package:
                market_sync.require_supported_width(market["dataset"]["count"])
            panels = None
            if emit is not None:
                if cached:
                    if cfg["mode"] == "top_k" and cfg["topK"] > market["dataset"]["count"]:
                        raise ValueError(f"持仓数超过数据集的 {market['dataset']['count']} 个标的")
                    panels, fingerprint = cached.panels, cached.fingerprint
                else:
                    panels = _panels(torch, market, formula, device, use_benchmark=cfg.get("useBenchmark", True))
                    fingerprint = parallel.fingerprint(market)
                    if key is not None and sum(v.nbytes for v in panels[0].values()) <= 192 << 20:
                        if key != window_key(cfg, formula, origin, device):
                            raise ValueError("本机行情已变化，请重新提交回测")
                        session.window = cached = Window(key, market, panels, fingerprint)
                available = cached.available() if cached and shard and shard[1] > 1 else []
                emit(window=i, fingerprint=fingerprint, source=market["dataset"],
                     dates=market["dates"], baseDate=market["baseDate"], benchmark=_benchmark(panels[3]),
                     **({"cached": available} if available else {}))
            elif shard is not None:
                inputs.append(parallel.fingerprint(market))
            assigned = claim(i) if plan is None else plan[i]
            if not assigned:
                if emit is None:
                    results.append(None)
                del panels
                if stopped:
                    break
                continue
            label = f"时段 {i + 1}/{len(windows)} · " if len(windows) > 1 else ""

            def report(done, message, offset=completed, prefix=label):
                progress(offset + done, total, prefix + message)

            if package and worker is None:
                if market["dataset"]["count"] > 8192:
                    raise ValueError("轻量运行包最多支持 8192 个标的，请改用已有项目")
                report(0, "正在校验或创建远端运行包")
                if session is not None:
                    worker = session.native(package, cfg["dataset"])
                else:
                    worker = mining_session[1] if mining_session else stack.enter_context(remote_package.session(package))
                if session is None and "marketVersion" in package:
                    from .market_sync import attach

                    attach(worker, package, cfg["dataset"])
                if emit is not None:
                    emit(packageReady=True, roundTripSeconds=worker.round_trip_seconds)
                report(0, "已复用远端运行包" if worker.reused else "已创建远端运行包")
            else:
                report(0, "正在编译并执行因子")
            part = _evaluate_window(
                cfg, formula, market, device, portfolio, report, worker, groups(i, assigned), sample,
                panels=panels, emit=emit, reuse_stats=reuse_stats, binary_curves=binary_curves,
                prefetch=(lambda w=i: claim(w, ahead=True)) if worker and emit is not None and prefetch else None,
                cached=cached, stats=session.stats if session is not None else None,
                runtime_periods=runtime_periods, summary_preview=summary_preview and emit is not None,
            )
            del panels
            if emit is None:
                results.append(part)
                completed += len(part["rows"])
            else:
                completed += part
                if stopped:
                    break
        if cached is not None and key != window_key(cfg, formula, origin, device):
            raise ValueError("本机行情已变化，请重新提交回测")
        # The first batch may pay for CUDA initialization or a new compilation,
        # even in a reused process. Only use subsequent batches for routing.
        if worker and session is not None:
            reuse_stats.update(session.counters())
        elif worker:
            if getattr(worker, "packet_sequence", 0):
                reuse_stats.update(worker.pipeline_stats())
            reuse_stats = worker.transfer_stats() | reuse_stats
        result = {
            "config": cfg,
            "source": market["dataset"],
            "seconds": round(time.monotonic() - started, 3),
            "workSeconds": round(steady_seconds, 6),
            "workCells": steady_cells,
            "device": worker.name if worker else ("—" if package else torch.cuda.get_device_name(device)),
            "ordinal": package["ordinal"] if package else ordinal,
            **({"packageReused": worker.reused, "transfer": reuse_stats} if worker else {}),
            **({"reuse": session.stats} if session is not None else {}),
        }
        if runtime_periods is not None:
            result["periodExecution"] = {
                key: reuse_stats.get(key, 0) for key in
                ("periodFormulaBuilds", "periodPlanBuilds", "periodProgramBuilds", "periodProgramAttempts",
                 "periodBinds", "returnOrderBuilds", "nativeLayoutBuilds", "periodFallbackWindows")
            }
        if emit is not None:
            return dict(result, shard=shard, completed=completed)
        if shard is not None:
            return dict(result, shard=shard, parts=results, inputs=inputs)
        # Existing clients and history summaries use the main window at the top level.
        if len(windows) > 1:
            result["extraResults"] = [w | r for w, r in zip(windows[1:], results[1:])]
        return result | results[0]


def _benchmark(baseline):
    if baseline is None:
        return None
    from sandevistan.backtest import _equity

    gains, draws = _curves(_equity(baseline[None, :])[0])
    return {"gain": _list(gains), "draw": _list(draws), "daily": _list(baseline)}


def _signal_inputs(cfg, formula, raw, mask, market):
    from types import SimpleNamespace

    import torch

    def rules(ids):
        return [(*formula.risk_values(i), cfg["feeBps"] / 10000) for i in ids]

    terminal = torch.as_tensor(market["nextClose"][-1:], device=mask.device, dtype=torch.float64).contiguous()
    return SimpleNamespace(close=raw["close"], terminal=terminal, tradable_mask=mask, lag=cfg["lag"], rules=rules)


def _signal_batches(expr, vectors, indices, data, start, *, capture=False, fixed=None):
    import torch

    from sandevistan._grid_tiles import FactorTiles
    from sandevistan.signals import _run_signals

    def execute():
        plan = FactorTiles.prepare(expr, vectors or {"combination": indices}, fixed_ranks=fixed)
        controls = torch.tensor(data.rules(indices), dtype=torch.float64, device=data.close.device)
        return _run_signals(plan, data.close, data.terminal, data.tradable_mask, controls, start,
                            data.lag, capture=capture)

    try:
        result = execute()
    except (torch.OutOfMemoryError, MemoryError):
        if fixed is None and len(indices) == 1:
            raise
    else:
        yield indices, result
        return
    if fixed is not None:
        fixed.clear()
        yield from _signal_batches(expr, vectors, indices, data, start, capture=capture)
        return
    # No orders were published. Retry with independent, smaller FP64 batches.
    width = len(indices) // 2
    for first in range(0, len(indices), width):
        part = slice(first, first + width)
        subset = {key: values[part] for key, values in vectors.items()}
        yield from _signal_batches(expr, subset, indices[part], data, start, capture=capture)


def _evaluate_window(cfg, formula, market, device, portfolio, report, worker, groups, sample,
                     *, panels=None, emit=None, reuse_stats=None, capture=None, binary_curves=False, prefetch=None,
                     cached=None, stats=None, runtime_periods=None, summary_preview=False):
    """Keep GPU tensors scoped to one fresh portfolio, including its own warmup."""
    import torch

    import sandevistan as sdv

    start = market["offset"]
    raw, fwd, mask, baseline = panels or _panels(
        torch, market, formula, device, use_benchmark=cfg.get("useBenchmark", True)
    )
    signals = _signal_inputs(cfg, formula, raw, mask, market) if formula.signals else None
    if getattr(worker, "daily", None) is not None:
        worker.daily.bind({**raw, "fwd": fwd, "mask": mask}, market["firstRow"])
        if signals is not None:
            worker.daily.bind_terminal(signals.terminal, market["firstRow"] + len(fwd))
    # Wrap raw leaves in lazy expressions even for formulas such as close / open.
    inputs = {field: sdv.Expr("input", attrs={"tensor": raw[field]}) for field in formula.fields}

    call = partial(_factor_operator, sdv)

    resident = None
    period_grid = None
    if runtime_periods is not None:
        if cached is not None or signals is not None:
            raise ValueError("Experimental periods require a fresh portfolio window")
        if reuse_stats is None:
            reuse_stats = {}
    if worker:
        from sandevistan._remote_program import ResidentPrograms

        resident = cached.remote(worker, reuse_stats) if cached else ResidentPrograms(worker, reuse_stats)
        if cached and worker.supports_pipeline:
            from sandevistan._device_model import memory_reserve
            from sandevistan._order_cache import fits, order_bytes

            shape = (len(formula.combos), len(fwd) - start, fwd.shape[1])
            if fits(*shape, worker.free - memory_reserve(worker.total)):
                resident.order_slots = shape[0]
    rows = []
    finished = 0

    def collect(result, part, message):
        nonlocal finished
        batch = list(_rows(result, start, part, formula, market["dates"], binary=binary_curves))
        finished += len(batch)
        if emit is None:
            rows.extend(batch)
            report(finished, message)
        else:
            emit(batch=batch)

    scores = None
    metrics = ("ic", "rank_ic", cfg["mode"])
    if worker is None and signals is None:
        from .grid_scores import WindowScores

        scores = WindowScores(fwd, mask, start, portfolio, window=cached,
                              count=len(formula.combos), stats=stats)

    if runtime_periods is not None:
        from sandevistan._period_grid import PeriodGridPlan

        arguments = {period.name: period for period in runtime_periods}
        if arguments.keys() != formula.static:
            raise ValueError("Runtime periods must match the scalar formula axes")
        vectors = {name: sdv.param(name) for name in formula.params if name not in arguments}
        expr = formula.build(inputs, arguments | vectors, call)
        reuse_stats["periodFormulaBuilds"] = reuse_stats.get("periodFormulaBuilds", 0) + 1
        if cfg["lag"]:
            expr = sdv.delay(expr, cfg["lag"])
        if sdv.infer_lookback(expr) > start:
            raise ValueError("预热数据不足，请缩短窗口")
        template = PeriodGridPlan(expr, runtime_periods, reuse_stats)
        if worker is None:
            scores.period_plan = template
        else:
            from sandevistan._remote_period_grid import (
                RemotePeriodGrid,
                RuntimePeriodCapacityError,
            )

            try:
                period_grid = RemotePeriodGrid(resident, template, fwd, mask, start, portfolio,
                                               summary_preview=summary_preview)
            except RuntimePeriodCapacityError:
                if not formula.auto_runtime_periods:
                    raise
                runtime_periods = None
                reuse_stats["periodFallbackWindows"] = reuse_stats.get("periodFallbackWindows", 0) + 1

    def build(fixed, indices, vectors):
        if runtime_periods is not None:
            return fixed, indices, vectors
        args = fixed | {key: sdv.param(key) for key in vectors}
        expr = formula.build(inputs, args, call)
        if cfg["lag"] and not formula.signals:
            expr = sdv.delay(expr, cfg["lag"])
        if sdv.infer_lookback(expr, vectors) + (cfg["lag"] if formula.signals else 0) > start:
            raise ValueError("预热数据不足，请缩短窗口")
        return expr, indices, vectors

    def next_tasks():
        ids = prefetch()
        return (build(*group) for group in batches(formula, ids)) if ids else ()

    def bundles():
        # Preserve assignment boundaries for native packets and local scoring.
        for claim in groups:
            if worker:
                yield claim
            elif scores is not None:
                yield from scores.bundles(claim)
            else:
                for group in claim:
                    yield (group,)

    signal_cache = None
    if signals is not None and worker is None and len(formula.combos) > 1:
        from sandevistan._fixed_ranks import FixedRanks

        signal_cache = FixedRanks()
    for bundle in bundles():
        begin = time.monotonic()
        before = finished
        previous_sync = worker.transfer_stats()["syncSeconds"] if worker else 0.
        # A validated static axis can use its cached ordinal directly. On a
        # memory fallback still build and validate the original expressions.
        hot = scores is not None and scores.has_orders(bundle)
        tasks = bundle if hot else [build(*group) for group in bundle]
        combined = scores.run(tasks, metrics) if scores is not None else None
        if hot and combined is None:
            tasks = [build(*group) for group in bundle]
            combined = scores.run(tasks, metrics)
        sync = 0.
        if worker:
            remote_package.run_batches(
                worker, tasks, fwd, mask, start, portfolio,
                resident=resident, signals=signals, stats=stats,
                fixed_windows=len(formula.combos) > 1,
                period_grid=period_grid,
                prefetch=next_tasks if prefetch else None,
                publish=lambda part, result: collect(result, part, "正在汇总远端组合表现"),
            )
            sync = worker.transfer_stats()["syncSeconds"] - previous_sync
        elif signals is not None:
            (expr, indices, vectors), = tasks
            for part, result in _signal_batches(expr, vectors, indices, signals, start,
                                                capture=capture is not None, fixed=signal_cache):
                if capture is not None:
                    capture(result, signals)
                collect(result, part, "正在汇总条件交易")
                del result
        else:
            collect(combined, [i for _, ids, _ in tasks for i in ids], "正在汇总组合表现")
            del combined
        cells = math.prod(fwd.shape) * (finished - before)
        sample(cells, max(0., time.monotonic() - begin - sync))
    if resident is not None and resident.order_ids:
        stats["factorBytes"] = order_bytes(*shape)
    if resident is not None and cached is None:
        # On errors the enclosing SSH context closes the entire worker.
        resident.close()
    if getattr(worker, "daily", None) is not None:
        worker.daily.inputs.clear()
    if emit is not None:
        return finished
    return {
        "rows": sorted(rows, key=lambda row: row["id"]),
        "benchmark": _benchmark(baseline),
        "dates": market["dates"],
        "baseDate": market["baseDate"],
    }
