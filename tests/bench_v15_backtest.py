"""Run the v1.5 ingestion, GPU portfolio and grid benchmarks and example."""

import argparse
import ctypes
from dataclasses import fields
import gc
from pathlib import Path
from statistics import median, pstdev
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

import sandevistan as sdv
from _v12_tri_common import macd_panel, macd_params
from _v15_backtest_reference import backtest_numpy
from bench_v12_tri_engine import _cpu_name, _cpu_topology, _process_memory

MIB = 1024**2
MARKET_FIELDS = ("open", "high", "low", "close", "volume", "amount")


def _measure(work, warmup, repeats, *, gpu=False):
    samples, peaks = [], []
    for _ in range(warmup):
        work()
        if gpu:
            torch.cuda.synchronize()
    for _ in range(repeats):
        if gpu:
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        else:
            gc.collect()
            trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
            if trim is not None:
                trim(0)
            Path("/proc/self/clear_refs").write_text("5\n")
            base = _process_memory()["VmRSS"]
        start = perf_counter()
        result = work()
        if gpu:
            torch.cuda.synchronize()
        samples.append(perf_counter() - start)
        peak = torch.cuda.max_memory_allocated() if gpu else _process_memory()["VmHWM"]
        peaks.append(max(0, peak - base) / MIB)
        del result
    return median(samples), pstdev(samples), max(peaks)


def _print_measure(out, label, stats, *, gpu=False):
    median_s, sd_s, memory = stats
    print(f"  {label:<31} {median_s:>9.5f} s | SD {sd_s:.5f} s | "
          f"{'VRAM' if gpu else 'RSS'} delta {memory:.2f} MiB", file=out)


def _market_frame(t, n, *, daily=False):
    import polars as pl

    close, _ = macd_panel(t, n)
    change = np.random.default_rng(15001).uniform(-0.15, 0.15, (t, n)).astype(np.float32)
    opening = close + change
    volume = (5000 + 10_000 * np.abs(change)).astype(np.float32)
    volume[7::23, 2::13] = 0
    timestamps = np.datetime64("2025-01-01", "ns") + np.arange(t) * np.timedelta64(1, "D" if daily else "m")
    return pl.DataFrame({
        "date": np.repeat(timestamps, n),
        "code": np.tile([f"S{i:05d}" for i in range(n)], t),
        "open": opening.ravel(),
        "high": (np.maximum(opening, close) + 0.10).ravel(),
        "low": (np.minimum(opening, close) - 0.10).ravel(),
        "close": close.ravel(),
        "volume": volume.ravel(),
        "amount": (close * volume).ravel(),
    })


def _pandas_csv(path):
    import pandas as pd

    data = pd.read_csv(path, parse_dates=["date"], usecols=["date", "code", *MARKET_FIELDS],
                       dtype={"code": str, **dict.fromkeys(MARKET_FIELDS, np.float32)})
    inputs = {}
    for field in MARKET_FIELDS:
        wide = data.pivot(index="date", columns="code", values=field)
        inputs[field] = np.ascontiguousarray(wide.to_numpy())
    close = inputs["close"]
    fwd = np.full_like(close, np.nan)
    np.divide(close[1:], close[:-1], where=np.isfinite(close[:-1]) & (close[:-1] != 0), out=fwd[:-1])
    fwd[:-1] -= 1
    mask = np.isfinite(inputs["volume"]) & (inputs["volume"] > 0)
    return wide.index.to_numpy(), wide.columns.to_numpy(), inputs, fwd, mask


def _check_panels(expected, actual):
    dates, codes, inputs, returns, mask = expected
    np.testing.assert_array_equal(dates, actual.dates)
    np.testing.assert_array_equal(codes, actual.codes)
    assert set(inputs) == set(actual.inputs)
    for name, array in inputs.items():
        np.testing.assert_allclose(array, actual.inputs[name], rtol=2e-7, atol=0, equal_nan=True)
    np.testing.assert_allclose(returns, actual.fwd_ret, rtol=0, atol=3e-7, equal_nan=True)
    np.testing.assert_array_equal(mask, actual.tradable_mask)


def _bench_ingestion(out, directory, warmup, repeats, smoke):
    t, n = (96, 64) if smoke else (2048, 512)
    path, cache = directory / "market.csv", directory / "cache"
    frame = _market_frame(t, n)
    frame.write_csv(path, datetime_format="%Y-%m-%dT%H:%M:%S")
    del frame
    pandas = lambda: _pandas_csv(path)
    scan = lambda: sdv.io.load_aligned_panels(path, fields=MARKET_FIELDS)
    mapped = lambda: sdv.io.load_aligned_panels(path, fields=MARKET_FIELDS, cache_dir=cache)
    _check_panels(pandas(), scan())
    _check_panels(pandas(), mapped())
    assert all(isinstance(value, np.memmap) for value in mapped().inputs.values())
    print(f"\nA. Data ingestion | {t*n:,} rows, {len(MARKET_FIELDS)} numeric fields, "
          f"{path.stat().st_size / MIB:.1f} MiB CSV", file=out)
    print("  Same fields, axes, tradability and close-to-close labels for both readers.", file=out)
    print("  Cache timing opens read-only maps without walking the entire mapped payload.", file=out)
    timings = {}
    for name, read in (("pandas read_csv + pivot", pandas), ("Polars scan + scatter", scan), ("NPY mmap cache hit", mapped)):
        timings[name] = _measure(read, warmup, repeats)
        _print_measure(out, name, timings[name])
    pandas_s, scan_s, cache_s = (timings[name][0] for name in timings)
    print(f"  Scan throughput {t*n / scan_s:,.0f} rows/s | {pandas_s / scan_s:.2f}x vs pandas | "
          f"{scan_s / cache_s:.1f}x mmap open vs parsing", file=out)


def _download(result):
    for name in ("equity_curve", "cum_pnl", "daily_returns", "daily_turnover"):
        getattr(result, name).cpu()
    _download_summaries(result.summary)


def _download_summaries(summary):
    for metrics in summary.values():
        for field in fields(metrics):
            getattr(metrics, field.name).cpu()


def _check_backtest(cuda, cpu):
    maximum = 0.0
    for name in ("equity_curve", "cum_pnl", "daily_returns", "daily_turnover"):
        actual, expected = getattr(cuda, name).cpu().numpy(), getattr(cpu, name)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
        maximum = max(maximum, np.abs(actual - expected).max())
    for name, summary in cpu.summary.items():
        for field in fields(summary):
            actual, expected = getattr(cuda.summary[name], field.name).cpu().numpy(), getattr(summary, field.name)
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0)
            maximum = max(maximum, np.abs(actual - expected).max())
    return maximum


def _bench_quantiles(out, warmup, repeats, smoke):
    print("\nB. Ten quantiles and signed spread | daily rebalance, fee 0.001", file=out)
    print("  CPU uses NumPy stable sort, independent bucket counts and FP64 portfolio math.", file=out)
    shapes = ((64, 127), (256, 64)) if smoke else ((2000, 4096), (50_000, 1024))
    for t, n in shapes:
        rng = np.random.default_rng(15002)
        factor, returns = (rng.standard_normal((t, n), dtype=np.float32) for _ in range(2))
        returns *= 0.008
        factor[t // 3, ::7] = np.nan
        returns[t // 2, ::11] = np.nan
        cpu = lambda: backtest_numpy(factor, returns, quantiles=10)
        cpu_stats = _measure(cpu, warmup, repeats)
        x, y = torch.from_numpy(factor).cuda(), torch.from_numpy(returns).cuda()
        resident = lambda: sdv.backtest(x, y, quantiles=10)
        max_error = _check_backtest(resident(), cpu())
        resident_stats = _measure(resident, warmup, repeats, gpu=True)
        del resident, x, y

        def roundtrip():
            result = sdv.backtest(factor, returns, quantiles=10)
            _download(result)
            return result

        e2e_stats = _measure(roundtrip, warmup, repeats, gpu=True)
        print(f"  [{t:,}, {n:,}] | max absolute reference error {max_error:.3g}", file=out)
        for name, stats, gpu in (("NumPy CPU", cpu_stats, False),
                                 ("GPU resident", resident_stats, True),
                                 ("GPU H2D + result D2H", e2e_stats, True)):
            _print_measure(out, name, stats, gpu=gpu)
        print(f"  Speedup {cpu_stats[0] / resident_stats[0]:.2f}x resident | "
              f"{cpu_stats[0] / e2e_stats[0]:.2f}x E2E", file=out)


def _macd_grid(prices):
    return sdv.macd(prices, *(sdv.param(name) for name in ("fast", "slow", "signal")))[2]


def _bench_grid(out, warmup, repeats, smoke):
    t, n, p = (64, 127, 4) if smoke else (2000, 4096, 256)
    prices, returns = map(torch.from_numpy, macd_panel(t, n))
    params = macd_params(p)
    windows = {"early": (0, t // 2 + 4), "late": (t // 2 + 4, t)}
    x, y = prices.cuda(), returns.cuda()
    expr = _macd_grid(x)
    config = sdv.PortfolioConfig(mode="long_short", quantiles=10)
    options = dict(params=params, slices=windows, metrics=("ic", "portfolio"), portfolio_config=config)
    grid = sdv.grid_search(expr, forward_returns=y, **options)
    chunk = grid.chunk_size
    start = grid.effective_start_idx
    for index in sorted({0, p // 2, p - 1}):
        one = {name: [values[index]] for name, values in params.items()}
        factor = sdv.compute_grid(expr, one)[0, start:]
        expected = sdv.backtest(factor, y[start:], quantiles=10, mode="long_short")
        torch.testing.assert_close(grid.portfolio.daily_returns[index, start:], expected.daily_returns,
                                   atol=1e-10, rtol=0)
        torch.testing.assert_close(grid.portfolio.summary["all"].sharpe[index], expected.summary["all"].sharpe,
                                   atol=1e-10, rtol=0)
    del grid, expected, factor
    resident = _measure(lambda: sdv.grid_search(expr, forward_returns=y, **options),
                        warmup, repeats, gpu=True)
    ic_only = _measure(lambda: sdv.grid_search(expr, params, y, slices=windows, fuse_online_ic=False),
                       warmup, repeats, gpu=True)
    del x, y, expr

    def roundtrip():
        result = sdv.grid_search(_macd_grid(prices.cuda()), forward_returns=returns.cuda(), **options)
        result.daily_ic.cpu()
        _download_summaries(result.ic_slices)
        _download(result.portfolio)
        return result

    e2e = _measure(roundtrip, warmup, repeats, gpu=True)
    print(f"\nC. MACD grid | [{t:,}, {n:,}], {p} parameter sets, auto chunk {chunk}, first trade {start}", file=out)
    print("  Pearson IC plus fee-adjusted long-short returns, turnover and full/sliced performance.", file=out)
    _print_measure(out, "GPU resident IC baseline", ic_only, gpu=True)
    _print_measure(out, "GPU resident IC + portfolio", resident, gpu=True)
    _print_measure(out, "GPU H2D + result D2H", e2e, gpu=True)
    print("  Three grid candidates matched standalone long-short returns and Sharpe.", file=out)


def _demo(out, directory):
    import polars as pl

    t, n = 132, 36
    frame = _market_frame(t, n, daily=True)
    csv_path, parquet_path = directory / "demo-first.csv", directory / "demo-rest.parquet"
    frame.filter(pl.col("code") < "S00018").write_csv(csv_path, datetime_format="%Y-%m-%d")
    parquet_rows = frame.filter((pl.col("code") >= "S00018") &
                                ~((pl.col("code") == "S00022") & (pl.col("date").dt.day() == 7)))
    parquet_rows.write_parquet(parquet_path)
    panels = sdv.io.load_aligned_panels([csv_path, parquet_path], cache_dir=directory / "demo-cache",
                                        export_parquet=directory / "demo-archive.parquet")
    close = torch.tensor(panels.inputs["close"], device="cuda")
    returns = torch.tensor(panels.fwd_ret, device="cuda")
    tradable = torch.tensor(panels.tradable_mask, device="cuda")
    ema_gap = sdv.ema(close, sdv.param("fast")) / sdv.ema(close, sdv.param("slow")) - 1.0
    factor = sdv.cs_zscore(ema_gap) + sdv.param("blend") * sdv.cs_zscore(sdv.rsi(close, 14))
    params = {"fast": [4, 4, 8, 8, 12, 12], "slow": [16, 16, 22, 22, 30, 30],
              "blend": [-0.4, 0.35, -0.4, 0.35, -0.4, 0.35]}
    slices = {"early": (0, 80), "late": (80, t)}
    options = dict(quantiles=10, rebalance_every=5, fee_rate=.001)
    grid = sdv.grid_search(factor, params, returns, metrics=("ic", "portfolio"),
                           portfolio_config=sdv.PortfolioConfig(**options),
                           tradable_mask=tradable, slices=slices)
    result = grid.portfolio.summary["all"]
    ic_mean = grid.ic_slices["early"].ic_mean
    best = int(result.sharpe.argmax().item())
    winner = {name: [values[best]] for name, values in params.items()}
    start = grid.effective_start_idx
    evaluated = sdv.compute_grid(factor, winner)[0, start:]
    detail = sdv.backtest(evaluated, returns[start:], **options, tradable_mask=tradable[start:],
                          slices={"early": (0, 80 - start), "late": (80 - start, t - start)})
    torch.testing.assert_close(detail.daily_returns[-1], grid.portfolio.daily_returns[best, start:],
                               atol=1e-10, rtol=0)

    print("Sandevistan v1.5.0 | CSV and Parquet to a strategy report", file=out)
    print(f"Synthetic daily OHLCV from {panels.dates[0]} through {panels.dates[-1]}", file=out)
    print(f"{t} bars, {n} assets, {int(panels.tradable_mask.sum()):,} tradable cells, {parquet_rows.height:,} Parquet rows", file=out)
    print("IO aligns both sources on one date/code axis, writes a Parquet archive and saves NPY maps.", file=out)
    print("Signal = zscore(EMA(fast) / EMA(slow) - 1) + blend * zscore(RSI(14))", file=out)
    print("Uses close-to-close next-bar returns, 5-bar rebalance and a 0.001 one-way trading fee.", file=out)
    print(f"Auto grid chunk {grid.chunk_size} | first trade bar {start} | six candidate sets", file=out)
    print("\n  id   fast  slow   blend     early IC    Sharpe   Ann. return  Max DD  Avg turnover", file=out)
    for i in range(len(params["fast"])):
        print(f"  {i+1:>2}   {params['fast'][i]:>4}  {params['slow'][i]:>4}   {params['blend'][i]:>+.2f}"
              f"     {float(ic_mean[i]):>+8.4f}   {float(result.sharpe[i]):>+7.3f}   "
              f"{float(result.annual_return[i]):>10.2%}  {float(result.max_drawdown[i]):>6.2%}   "
              f"{float(result.avg_turnover[i]):>8.2%}", file=out)
    print(f"\nBest full-sample net Sharpe was candidate {best + 1}. This is the selection sample.", file=out)
    columns = ("ann ret", "ann vol", "Sharpe", "max DD", "Calmar", "turnover", "win rate", "final NAV")
    print("  portfolio    " + "  ".join(f"{name:>9}" for name in columns), file=out)
    for group in range(11):
        full = detail.summary["all"]
        name = f"Q{group+1:02}" if group < 10 else "Q10-Q01"
        print(f"  {name:<11}  {float(full.annual_return[group]):>9.2%}  {float(full.annual_vol[group]):>9.2%}  "
              f"{float(full.sharpe[group]):>9.3f}  {float(full.max_drawdown[group]):>9.2%}  "
              f"{float(full.calmar[group]):>9.3f}  {float(full.avg_turnover[group]):>9.2%}  "
              f"{float(full.win_rate[group]):>9.2%}  {float(detail.equity_curve[group, -1]):>9.5f}", file=out)
    for name in slices:
        metrics = detail.summary[name]
        print(f"  {name} Q10-Q01 | Sharpe {float(metrics.sharpe[-1]):+.3f} | "
              f"max drawdown {float(metrics.max_drawdown[-1]):.2%}", file=out)
    nav = detail.equity_curve[-1].cpu().numpy()
    print("\n  Date                     Net return    Turnover       NAV", file=out)
    for i in (0, 1, 5, len(nav) // 2, len(nav) - 1):
        print(f"  {str(panels.dates[start + i])[:10]:<22}   {float(detail.daily_returns[-1, i]):>+9.4%}  "
              f"{float(detail.daily_turnover[-1, i]):>9.2%}  {nav[i]:>9.5f}", file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--demo-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 1:
        parser.error("warmup and repeats must be positive")
    if not torch.cuda.is_available():
        parser.error("The acceptance benchmark requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    import pandas as pd
    import polars as pl
    import triton

    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    physical, logical, _ = _cpu_topology()
    with TemporaryDirectory(prefix="sdv-v15-") as scratch:
        workspace = Path(scratch)
        if not args.demo_only:
            report = args.output_dir / "v1.5_bench_report.txt"
            with report.open("w", encoding="utf-8", buffering=1) as out:
                print("Sandevistan v1.5.0 | ingestion and portfolio evaluation benchmark", file=out)
                print(f"{_cpu_name()} | {physical} physical, {logical} available logical CPUs", file=out)
                print(f"{gpu.name} | {gpu.total_memory / MIB:.0f} MiB VRAM | CUDA {torch.version.cuda}", file=out)
                print(f"PyTorch {torch.__version__}, Triton {triton.__version__}, NumPy {np.__version__}, "
                      f"Pandas {pd.__version__}, Polars {pl.__version__} ({pl.thread_pool_size()} threads)", file=out)
                print(f"{args.warmup} warmups and {args.repeats} measured trials per method. "
                      "Times use the median and population standard deviation.", file=out)
                print("GPU results include all series and slice statistics. Resident VRAM is incremental "
                      "above resident inputs. E2E starts with CPU inputs and includes host result copies.", file=out)
                _bench_ingestion(out, workspace, args.warmup, args.repeats, args.smoke)
                _bench_quantiles(out, args.warmup, args.repeats, args.smoke)
                _bench_grid(out, args.warmup, args.repeats, args.smoke)
            print(report)
        demo = args.output_dir / "v1.5_demo_summary.txt"
        with demo.open("w", encoding="utf-8") as out:
            _demo(out, workspace)
        print(demo)


if __name__ == "__main__":
    main()
