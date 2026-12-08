"""KunQuant CPU baselines for the v1.2 three-engine benchmark."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import resource
from time import perf_counter

import numpy as np


def _alpha_memory_headroom():
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    address_limit, _ = resource.getrlimit(resource.RLIMIT_AS)
    if address_limit != resource.RLIM_INFINITY:
        mapped = next(int(line.split()[1]) * 1024 for line in Path("/proc/self/status").read_text().splitlines()
                      if line.startswith("VmSize:"))
        available = min(available, address_limit - mapped)
    return max(0, available)


def _alpha_chunk_size(factor_count, panel_bytes, headroom):
    # The measured one-graph case used 3.43 times the output size. Bounded
    # subgraphs also need space for their runtime mappings and allocator state.
    output_bytes = factor_count * panel_bytes
    if 4 * output_bytes <= headroom:
        return factor_count
    runtime_bytes = 512 * 1024**2
    temporary_bytes_per_factor = 4 * panel_bytes
    fitting_factors = (headroom - output_bytes - runtime_bytes) // temporary_bytes_per_factor
    if fitting_factors < 1:
        mib = 1024**2
        required = output_bytes + runtime_bytes + temporary_bytes_per_factor
        raise MemoryError(f"KunQuant Alpha output and one native factor need an estimated "
                          f"{required / mib:.0f} MiB; "
                          f"{headroom / mib:.0f} MiB of guarded headroom is available.")
    return min(16, fitting_factors)


def _compile_graphs(graphs, name, cores):
    from KunQuant.jit import cfake

    def compile_sources(sources, compile_source):
        with ThreadPoolExecutor(max_workers=cores) as pool:
            return list(pool.map(compile_source, sources))

    compiler = cfake.CppCompilerConfig(for_each=compile_sources)
    start = perf_counter()
    library = cfake.compileit(graphs, name, compiler)
    modules = [library.getModule(graph[0]) for graph in graphs]
    return modules, perf_counter() - start


def _alpha_extensions(data, inputs):
    """Appendix A formulas absent from KunQuant.predefined.Alpha101.all_alpha."""
    from KunQuant.Op import ConstantOp
    from KunQuant.ops import Abs, LessThan, Max, Min, Pow, Select, Sign
    from KunQuant.ops.MiscOp import GenericCrossSectionalOp
    from KunQuant.predefined.Alpha101 import (
        correlation as corr,
        decay_linear as decay,
        delay,
        delta,
        rank,
        scale,
        sma,
        ts_argmin,
        ts_max,
        ts_min,
        ts_rank as ordinal_ts_rank,
        ts_sum,
    )

    class GroupDemean(GenericCrossSectionalOp):
        def __init__(self, values, groups):
            super().__init__([values, groups], None)

        def generate_head(self):
            return """
                std::vector<double> sums(num_stocks);
                std::vector<size_t> counts(num_stocks);
            """

        def generate_body(self):
            return """
                std::fill(sums.begin(), sums.end(), 0.0);
                std::fill(counts.begin(), counts.end(), size_t(0));
                for (size_t stock = 0; stock < num_stocks; ++stock) {
                    T code = input_1[stock];
                    T value = input_0[stock];
                    if (!std::isfinite(code) || code < 0 || !std::isfinite(value)) continue;
                    auto group = static_cast<size_t>(code);
                    if (group >= sums.size()) {
                        sums.resize(group + 1);
                        counts.resize(group + 1);
                    }
                    sums[group] += value;
                    ++counts[group];
                }
                for (size_t stock = 0; stock < num_stocks; ++stock) {
                    T code = input_1[stock];
                    T value = input_0[stock];
                    if (std::isfinite(code) && code >= 0 && std::isfinite(value)) {
                        auto group = static_cast<size_t>(code);
                        output_0[stock] = value - sums[group] / counts[group];
                    } else {
                        output_0[stock] = std::numeric_limits<T>::quiet_NaN();
                    }
                }
            """

    def blend(first, second, weight):
        return weight * first + (1 - weight) * second

    def adv(window):
        return sma(dollar_volume, window)

    def ts_rank(values, window):
        return ordinal_ts_rank(values, window) / window

    def less(first, second):
        valid = (Abs(first) < float("inf")) & (Abs(second) < float("inf"))
        return Select(valid, Select(LessThan(first, second), one, zero), missing)

    opening, close, high, low = data.open, data.close, data.high, data.low
    volume, vwap, returns = data.volume, data.vwap, data.returns
    sector, industry, subindustry = (inputs[key] for key in ("sector", "industry", "subindustry"))
    dollar_volume = volume * vwap
    zero, one, missing = ConstantOp(0), ConstantOp(1), ConstantOp("nan")
    results = {}

    previous_close = delay(close, 1)
    change = close - previous_close
    autocorr = corr(change, delay(change, 1), 250)
    results[48] = GroupDemean(autocorr * change / close, subindustry) / ts_sum(
        Pow(change / previous_close, ConstantOp(2)), 250
    )
    results[56] = -1 * rank(ts_sum(returns, 10) / ts_sum(ts_sum(returns, 2), 3)) * rank(
        returns * inputs["cap"]
    )
    sector_vwap = GroupDemean(vwap, sector)
    industry_vwap = GroupDemean(vwap, industry)
    industry_close = GroupDemean(close, industry)
    results[58] = -1 * ts_rank(decay(corr(sector_vwap, volume, 3), 7), 5)
    results[59] = -1 * ts_rank(decay(corr(industry_vwap, volume, 4), 16), 8)
    price_corr = corr(blend(vwap, opening, 0.318108), ts_sum(adv(180), 37), 13)
    results[63] = rank(decay(price_corr, 12)) - rank(decay(delta(industry_close, 2), 8))
    volume_corr = corr(sector_vwap, GroupDemean(adv(20), subindustry), 6)
    results[67] = -1 * Pow(rank(high - ts_min(high, 2)), rank(volume_corr))
    price_corr = corr(blend(close, vwap, 0.490655), adv(20), 4)
    results[69] = -1 * Pow(rank(ts_max(delta(industry_vwap, 2), 4)), ts_rank(price_corr, 9))
    results[70] = -1 * Pow(rank(delta(vwap, 1)), ts_rank(corr(industry_close, adv(50), 17), 17))
    neutral_low = GroupDemean(low, sector)
    volume_corr = ts_rank(corr(neutral_low, adv(81), 8), 19)
    results[76] = -1 * Max(rank(decay(delta(vwap, 1), 11)), ts_rank(decay(volume_corr, 17), 19))
    neutral_price = GroupDemean(blend(close, opening, 0.60733), sector)
    price_corr = corr(ts_rank(vwap, 3), ts_rank(adv(150), 9), 14)
    results[79] = less(rank(delta(neutral_price, 1)), rank(price_corr))
    neutral_price = GroupDemean(blend(opening, high, 0.868128), industry)
    results[80] = -1 * Pow(rank(Sign(delta(neutral_price, 4))), ts_rank(corr(high, adv(10), 5), 5))
    price_corr = corr(GroupDemean(volume, sector), opening, 17)
    results[82] = -1 * Min(rank(decay(delta(opening, 1), 14)), ts_rank(decay(price_corr, 6), 13))
    price_change = delta(blend(close, vwap, 0.369701), 1)
    volume_corr = corr(GroupDemean(adv(81), industry), close, 13)
    results[87] = -1 * Max(rank(decay(price_change, 2)), ts_rank(decay(Abs(volume_corr), 4), 14))
    volume_corr = corr(low, adv(10), 6)
    results[89] = ts_rank(decay(volume_corr, 5), 3) - ts_rank(decay(delta(industry_vwap, 3), 10), 15)
    volume_corr = corr(GroupDemean(adv(40), subindustry), low, 5)
    results[90] = -1 * Pow(rank(close - ts_max(close, 4)), ts_rank(volume_corr, 3))
    price_corr = corr(industry_close, volume, 9)
    results[91] = rank(decay(corr(vwap, adv(30), 4), 2)) - ts_rank(decay(decay(price_corr, 16), 3), 4)
    price_change = delta(blend(close, vwap, 0.524434), 2)
    results[93] = ts_rank(decay(corr(industry_vwap, adv(81), 17), 19), 7) / rank(decay(price_change, 16))
    neutral_price = GroupDemean(blend(low, vwap, 0.721001), industry)
    price_corr = corr(ts_rank(low, 7), ts_rank(adv(60), 17), 4)
    results[97] = ts_rank(decay(ts_rank(price_corr, 18), 15), 6) - rank(decay(delta(neutral_price, 3), 20))
    pressure_rank = rank(((close - low) - (high - close)) / (high - low) * volume)
    pressure = GroupDemean(GroupDemean(pressure_rank, subindustry), subindustry)
    trend = GroupDemean(corr(close, rank(adv(20)), 5) - rank(ts_argmin(close, 30)), subindustry)
    results[100] = (scale(trend) - 1.5 * scale(pressure)) * volume / adv(20)
    return {f"alpha{factor:03d}": expression for factor, expression in results.items()}


def prepare_alpha(panel, *, cores):
    from KunQuant.Driver import KunCompilerConfig
    from KunQuant.jit.env import cpu_arch
    from KunQuant.Op import Builder, Input, Output
    from KunQuant.predefined.Alpha101 import AllData, all_alpha
    from KunQuant.runner import KunRunner
    from KunQuant.Stage import Function

    time_count, stock_count = panel["close"].shape
    lanes = 8 if cpu_arch == "x86_64" else 4
    aligned_stocks = ((stock_count + lanes - 1) // lanes) * lanes

    inputs = {}
    for name in ("open", "high", "low", "close", "volume", "vwap", "returns", "cap", "sector", "industry", "subindustry"):
        values = np.broadcast_to(panel[name], (time_count, stock_count))
        if name in ("sector", "industry", "subindustry"):
            groups = np.unique(values)
            valid_groups = groups[groups >= 0]
            codes = np.searchsorted(valid_groups, values).astype(np.float32)
            codes[~(values >= 0)] = -1
            values = codes
        if aligned_stocks != stock_count:
            values = np.pad(values.astype(np.float32, copy=False), ((0, 0), (0, aligned_stocks - stock_count)),
                            constant_values=np.nan)
        inputs[name] = np.ascontiguousarray(values.reshape(time_count, -1, lanes).transpose(1, 0, 2),
                                            dtype=np.float32)

    def graph(name, group):
        builder = Builder()
        with builder:
            symbols = {key: Input(key) for key in inputs}
            data = AllData(open=symbols["open"], close=symbols["close"], high=symbols["high"],
                           low=symbols["low"], volume=symbols["volume"], vwap=symbols["vwap"])
            data.returns = symbols["returns"]
            extensions = _alpha_extensions(data, symbols) if any(factor not in upstream for factor in group) else {}
            for factor in group:
                expression = upstream[factor](data) if factor in upstream else extensions[factor]
                Output(expression, factor)
        # Split only the full graph: separate source files for different modules
        # can otherwise export identical internal stage-buffer symbols.
        split_source = 12 if len(group) == len(factors) else 0
        config = KunCompilerConfig(blocking_len=lanes, input_layout="STs", output_layout="TS",
                                   split_source=split_source, options={"opt_reduce": True, "fast_log": True})
        return name, Function(builder.ops), config

    upstream = {formula.__name__: formula for formula in all_alpha}
    factors = [f"alpha{number:03d}" for number in range(1, 102)]
    panel_bytes = time_count * aligned_stocks * np.dtype(np.float32).itemsize
    headroom = _alpha_memory_headroom()
    chunk_size = _alpha_chunk_size(len(factors), panel_bytes, headroom)
    graphs = [graph(f"alpha101_part_{start // chunk_size:02d}", factors[start:start + chunk_size])
              for start in range(0, len(factors), chunk_size)]
    modules, compile_s = _compile_graphs(graphs, "alpha101", cores)
    executor = KunRunner.createMultiThreadExecutor(cores)

    def run():
        outputs = {}
        for module in modules:
            outputs.update(KunRunner.runGraph(executor, module, inputs, 0, time_count, num_stocks=stock_count))
        return outputs

    mib = 1024**2
    single_graph_mib = 4 * len(factors) * panel_bytes / mib
    notes = (
        f"KunQuant STs/{lanes} FP32 → TS FP32; {cores} executor threads; input layout packed before timing. "
        f"{len(upstream)} upstream factors plus {len(factors) - len(upstream)} Appendix A extensions compiled in "
        f"{len(graphs)} native subgraph(s), at most {chunk_size} outputs each. The single-graph RAM estimate was "
        f"{single_graph_mib:.0f} MiB with {headroom / mib:.0f} MiB headroom after input packing. The hot sweep "
        "retains all 101 output panels. Extensions use floor-rounded windows, dollar ADV, time-series percentile ranks and "
        "finite-only grouped demeaning. Upstream graphs retain share ADV, original window rounding, NaN and "
        "ordinal time-series rank behavior. Spot-check differences include alpha001 omitted -0.5, alpha002/006 invalid-to-zero, "
        "alpha021 share ADV and comparison warm-up, alpha032 an extra /7 on its SMA, alpha054 epsilon "
        "for a zero range, and alpha084 21-bar rank/5-bar lag versus 20/4 and overflow behavior."
    )
    return run, compile_s, notes


def prepare_grid(close, fwd_ret, params, *, cores):
    from KunQuant.Driver import KunCompilerConfig
    from KunQuant.Op import Builder, ConstantOp, Input, Output
    from KunQuant.ops import Equals, ExpMovingAvg, Select, WindowedAvg
    from KunQuant.runner import KunRunner
    from KunQuant.Stage import Function

    from _v12_tri_common import pearson_ic

    def graph(name, combinations):
        builder = Builder()
        with builder:
            prices, bar = Input("close"), Input("bar")
            missing = ConstantOp("nan")

            def seeded_ema(values, period, seed_at):
                seed = WindowedAvg(values, period)
                seeded = Select(Equals(bar, ConstantOp(seed_at)), seed, missing)
                return ExpMovingAvg(Select(bar > seed_at, values, seeded), period)

            for index, (fast, slow, signal) in enumerate(combinations):
                fast, slow = min(fast, slow), max(fast, slow)
                seed_at = slow - 1
                macd = seeded_ema(prices, fast, seed_at) - seeded_ema(prices, slow, seed_at)
                histogram = macd - seeded_ema(macd, signal, seed_at + signal - 1)
                Output(histogram, f"hist{index:02d}")
        config = KunCompilerConfig(dtype="double", input_layout="TS", output_layout="TS",
                                   options={"no_fast_stat": "no_warn"})
        return name, Function(builder.ops), config

    close = np.ascontiguousarray(close, dtype=np.float64)
    time_count, stock_count = close.shape
    bar = np.broadcast_to(np.arange(time_count, dtype=np.float64)[:, None], close.shape).copy()
    inputs = {"close": close, "bar": bar}
    combinations = tuple(zip(params["fast"], params["slow"], params["signal"], strict=True))
    chunk_size = 16
    chunks = [combinations[start:start + chunk_size] for start in range(0, len(combinations), chunk_size)]
    unique_chunks = dict.fromkeys(chunks)
    graphs = [graph(f"macd_grid_{index}", chunk) for index, chunk in enumerate(unique_chunks)]
    modules, compile_s = _compile_graphs(graphs, "macd_grid", cores)
    modules_by_chunk = dict(zip(unique_chunks, modules, strict=True))
    executor = KunRunner.createMultiThreadExecutor(cores)

    def run():
        ic = np.empty((len(combinations), time_count), dtype=np.float32)
        scratch = np.empty((min(chunk_size, len(combinations)), time_count, stock_count), dtype=np.float64)
        for index, chunk in enumerate(chunks):
            output = {f"hist{row:02d}": scratch[row] for row in range(len(chunk))}
            KunRunner.runGraph(executor, modules_by_chunk[chunk], inputs, 0, time_count, output)
            start = index * chunk_size
            ic[start:start + len(chunk)] = pearson_ic(scratch[:len(chunk)], fwd_ret)
        return ic

    notes = (
        f"KunQuant TS FP64, {cores} executor threads, {len(graphs)} distinct static AOT modules "
        f"for {len(chunks)} chunks of at most {chunk_size}; AOT includes C++ generation, compilation, "
        "linking and loading. Inputs (FP64 close and date index) are prepared before hot timing. "
        "TA-Lib-compatible slow-aligned SMA seeds for finite close, native FP64 EMA recurrence, "
        "TA-Lib initial signal lookback, and shared Numba parallel Pearson IC."
    )
    return run, compile_s, notes
