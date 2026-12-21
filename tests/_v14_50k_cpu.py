"""Isolated 16-physical-core MACD/IC baselines for the 50,000-bar benchmark."""

import argparse
import ctypes
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
from statistics import median, pstdev
import subprocess
import sys
from time import perf_counter

from bench_v12_tri_engine import MIB, _cpu_topology, _process_memory


CHUNK = 16
ENGINES = {"stream-talib": "VectorBT", "stream-numba": "VectorBT", "aot": "KunQuant"}


def _reducers():
    import numpy as np
    from numba import njit, prange

    @njit(nogil=True, fastmath={"reassoc", "contract"})
    def accumulate(histograms, future, partial):
        for parameter in range(histograms.shape[0]):
            for row in range(histograms.shape[1]):
                count, x_sum, y_sum, xx_sum, yy_sum, xy_sum = partial[parameter, row]
                for column in range(histograms.shape[2]):
                    x = histograms[parameter, row, column]
                    y = np.float64(future[row, column])
                    if np.isfinite(x) and np.isfinite(y):
                        count += 1
                        x_sum += x
                        y_sum += y
                        xx_sum += x * x
                        yy_sum += y * y
                        xy_sum += x * y
                partial[parameter, row, 0] = count
                partial[parameter, row, 1] = x_sum
                partial[parameter, row, 2] = y_sum
                partial[parameter, row, 3] = xx_sum
                partial[parameter, row, 4] = yy_sum
                partial[parameter, row, 5] = xy_sum

    @njit(parallel=True, nogil=True)
    def finish(partials, daily):
        rows = daily.shape[1]
        for item in prange(daily.size):
            parameter, row = item // rows, item % rows
            count, x_sum, y_sum, xx_sum, yy_sum, xy_sum = 0., 0., 0., 0., 0., 0.
            for worker in range(partials.shape[0]):
                values = partials[worker, parameter, row]
                count += values[0]
                x_sum += values[1]
                y_sum += values[2]
                xx_sum += values[3]
                yy_sum += values[4]
                xy_sum += values[5]
            daily[parameter, row] = np.nan
            if count >= 2:
                vx = xx_sum - (x_sum * x_sum) / count
                vy = yy_sum - (y_sum * y_sum) / count
                if vx > 0 and vy > 0:
                    cov = xy_sum - (x_sum * y_sum) / count
                    daily[parameter, row] = min(1., max(-1., cov / np.sqrt(vx * vy)))

    return accumulate, finish


def _prepare_vbt(close, future, windows, mode, cores, accumulate, finish):
    import numpy as np
    from numba import njit, prange

    from _v12_tri_vectorbt import _histogram_writer

    backend = mode.removeprefix("stream-")
    writer = _histogram_writer(backend)
    columns_per_shard = 16 if backend == "talib" else 8
    cache_group = 4

    @njit(parallel=True, nogil=True)
    def run_chunk(prices, returns, periods, partials):
        rows, columns = prices.shape
        for worker in prange(cores):
            left = worker * columns // cores
            right = (worker + 1) * columns // cores
            for col_start in range(left, right, columns_per_shard):
                col_stop = min(col_start + columns_per_shard, right)
                histograms = np.empty((cache_group, rows, col_stop - col_start), np.float64)
                for p_start in range(0, periods.shape[1], cache_group):
                    p_stop = min(p_start + cache_group, periods.shape[1])
                    block = histograms[:p_stop - p_start]
                    writer(prices[:, col_start:col_stop], periods[:, p_start:p_stop], block, 0)
                    accumulate(block, returns[:, col_start:col_stop], partials[worker, p_start:p_stop])

    started = perf_counter()
    tiny = np.full((64, 2 * cores), 100., order="F")
    temp = np.zeros((cores, 1, 64, 6), dtype=np.float64)
    run_chunk(tiny, tiny.astype(np.float32, order="C"), windows[:, :1], temp)
    finish(temp, np.empty((1, 64), dtype=np.float32))
    compile_s = perf_counter() - started

    def run():
        prices = np.asfortranarray(close, dtype=np.float64)
        daily = np.empty((windows.shape[1], close.shape[0]), dtype=np.float32)
        for start in range(0, len(daily), CHUNK):
            stop = min(start + CHUNK, len(daily))
            partials = np.zeros((cores, stop - start, close.shape[0], 6), dtype=np.float64)
            run_chunk(prices, future, windows[:, start:stop], partials)
            finish(partials, daily[start:stop])
            del partials
        return daily

    kind = "linked TA-Lib C ABI" if backend == "talib" else "VectorBT native Numba EMA cache/apply kernels"
    return run, compile_s, (
        f"{kind}; shares the v1.2 indicator adapter and bypasses the Python indicator factory. "
        f"Outer chunk={CHUNK}, {columns_per_shard} columns per inner shard and {cache_group} parameters per histogram "
        f"workspace. {cores} Numba worker threads; FP64 histogram and pairwise-finite Pearson moments; FP32 daily IC. "
        "Hot timing includes promotion and packing of prices into FP64 Fortran order."
    )


def _kunquant_graph(name, combinations):
    from KunQuant.Driver import KunCompilerConfig
    from KunQuant.Op import Builder, ConstantOp, Input, Output
    from KunQuant.ops import Equals, ExpMovingAvg, Select, WindowedAvg
    from KunQuant.Stage import Function

    builder = Builder()
    with builder:
        prices, bar = Input("close"), Input("bar")
        missing = ConstantOp("nan")

        def seeded_ema(values, period, seed_at):
            seed = WindowedAvg(values, period)
            staged = Select(Equals(bar, ConstantOp(seed_at)), seed, missing)
            return ExpMovingAvg(Select(bar > seed_at, values, staged), period)

        for index, (fast, slow, signal) in enumerate(combinations):
            seed_at = slow - 1
            macd = seeded_ema(prices, fast, seed_at) - seeded_ema(prices, slow, seed_at)
            histogram = macd - seeded_ema(macd, signal, seed_at + signal - 1)
            Output(histogram, f"hist{index:02d}")
    config = KunCompilerConfig(dtype="double", input_layout="TS", output_layout="TS",
                               options={"no_fast_stat": "no_warn"})
    return name, Function(builder.ops), config


def _prepare_kunquant(close, future, windows, cores, accumulate, finish):
    import numpy as np
    from KunQuant.runner import KunRunner
    from numba import njit, prange

    from _v12_tri_kunquant import _compile_graphs

    columns_per_shard = min(close.shape[1], 128)
    prices = [np.ascontiguousarray(close[:, start:start + columns_per_shard], dtype=np.float64)
              for start in range(0, close.shape[1], columns_per_shard)]
    bar = np.arange(close.shape[0], dtype=np.float64)[:, None]
    shard_shapes = tuple(dict.fromkeys(shard.shape for shard in prices))
    indices = {shape: np.broadcast_to(bar, shape).copy() for shape in shard_shapes}
    inputs = [{"close": shard, "bar": indices[shard.shape]} for shard in prices]
    windows_by_chunk = [tuple(map(tuple, windows[:, start:start + CHUNK].T.tolist()))
                        for start in range(0, windows.shape[1], CHUNK)]
    started = perf_counter()
    graphs = [_kunquant_graph(f"macd_50k_{index:02d}", group) for index, group in enumerate(windows_by_chunk)]
    modules, _ = _compile_graphs(graphs, "macd_50k", cores)
    compile_s = perf_counter() - started
    executor = KunRunner.createMultiThreadExecutor(cores)

    @njit(parallel=True, nogil=True)
    def collect(histograms, returns, partial):
        for p in prange(histograms.shape[0]):
            accumulate(histograms[p:p + 1], returns, partial[p:p + 1])

    def run():
        daily = np.empty((windows.shape[1], close.shape[0]), dtype=np.float32)
        scratch = {shape: np.empty((CHUNK, *shape), dtype=np.float64) for shape in shard_shapes}
        partials = np.empty((1, CHUNK, close.shape[0], 6), dtype=np.float64)
        for index, module in enumerate(modules):
            start = index * CHUNK
            stop = min(start + CHUNK, len(daily))
            partial = partials[:, :stop - start]
            partial.fill(0)
            for shard_index, values in enumerate(inputs):
                shape = values["close"].shape
                shard_left = shard_index * columns_per_shard
                shard_right = shard_left + shape[1]
                histogram = scratch[shape][:stop - start]
                output = {f"hist{parameter:02d}": histogram[parameter] for parameter in range(len(histogram))}
                KunRunner.runGraph(executor, module, values, 0, close.shape[0], output)
                collect(histogram, future[:, shard_left:shard_right], partial[0])
            finish(partial, daily[start:stop])
        return daily

    return run, compile_s, (
        f"{len(graphs)} KunQuant TS FP64 static native modules with TA-Lib SMA seeds and {cores} executor threads. "
        f"Outer chunk={CHUNK}, {columns_per_shard} columns per inner shard. AOT includes graph construction, C++ "
        "generation, compilation, linking and loading. Prepared price/bar layouts precede hot timing. Complete "
        "FP64 pairwise-finite Pearson moments and FP32 daily IC."
    )


def _save_row(path, row):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, indent=2) + "\n")
    temporary.replace(path)


def _measure(mode, t, n, p, output, cpus):
    os.sched_setaffinity(0, cpus)
    import numpy as np

    from _v12_tri_common import configure_numba, first_ic_row, macd_panel, macd_params, summarize_ic

    cores = len(cpus)
    configure_numba(cores)
    close, future = macd_panel(t, n)
    params = macd_params(p)
    windows = np.ascontiguousarray([params[name] for name in ("fast", "slow", "signal")], dtype=np.int64)
    accumulate, finish = _reducers()
    if mode == "aot":
        work, compile_s, notes = _prepare_kunquant(close, future, windows, cores, accumulate, finish)
        packages = {"KunQuant": version("KunQuant")}
    else:
        work, compile_s, notes = _prepare_vbt(close, future, windows, mode, cores, accumulate, finish)
        packages = {"vectorbt": version("vectorbt")}
        if mode == "stream-talib":
            packages["TA-Lib"] = version("TA-Lib")

    def run():
        daily = work()
        return daily, summarize_ic(daily, first_ic_row(params))

    started = perf_counter()
    run()
    warmup_s = perf_counter() - started
    print(f"  prepared in {compile_s:.3f} s, warmup {warmup_s:.3f} s", flush=True)
    gc.collect()
    libc = ctypes.CDLL(None)
    if hasattr(libc, "malloc_trim"):
        libc.malloc_trim(0)
    Path("/proc/self/clear_refs").write_text("5\n")
    rss_start = _process_memory()["VmRSS"]
    result, samples, repeats = None, [], 3
    while len(samples) < repeats:
        del result
        started = perf_counter()
        result = run()
        samples.append(perf_counter() - started)
        print(f"  trial {len(samples)}: {samples[-1]:.3f} s", flush=True)
        if len(samples) == 1 and samples[0] < 3:
            repeats = 5
    peak = _process_memory()["VmHWM"]
    daily, summary = result
    if daily.shape != (p, t) or daily.dtype != np.float32:
        raise ValueError("CPU grid returned an invalid IC shape or dtype")
    output_npz = output.with_suffix(".npz")
    temporary_npz = output.with_suffix(".tmp.npz")
    np.savez(temporary_npz, daily=daily, summary=summary)
    temporary_npz.replace(output_npz)
    return dict(status="OK", compile_s=compile_s, compute_s=median(samples), e2e_s=median(samples),
                compute_samples=samples, compute_std_s=pstdev(samples), e2e_std_s=pstdev(samples),
                warmup_s=warmup_s, mem_mib=max(0, peak - rss_start) / MIB,
                rss_base_mib=rss_start / MIB, rss_peak_mib=peak / MIB, packages=packages, notes=notes)


def _case(mode, t, n, p, cpu_string, directory, rerun):
    cpus = list(map(int, cpu_string.split(",")))
    row = dict(track="A", engine=ENGINES[mode], mode=mode, T=t, N=n, P=p, mem_type="RSS", cpus=cpus)
    output = directory / f"{mode}-{t}-{n}-{p}.json"
    if not rerun and output.is_file() and output.with_suffix(".npz").is_file():
        stored = json.loads(output.read_text())
        if stored["status"] == "OK" and stored["cpus"] == cpus:
            print(f"{output.stem}: reused measured result", flush=True)
            return stored

    print(f"{output.stem}: starting on {cpu_string}", flush=True)
    env = os.environ.copy()
    env.update(NUMBA_NUM_THREADS=str(len(cpus)), OMP_NUM_THREADS=str(len(cpus)),
               OPENBLAS_NUM_THREADS=str(len(cpus)), MKL_NUM_THREADS=str(len(cpus)), MALLOC_ARENA_MAX="2")
    completed = subprocess.run([sys.executable, __file__, "--worker", mode, str(t), str(n), str(p),
                                cpu_string, str(output)], env=env, check=False)
    if completed.returncode:
        _save_row(output, row | dict(status="ERROR", notes=f"CPU worker exited {completed.returncode}."))
    return json.loads(output.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/sdv-v141-cpu"))
    parser.add_argument("--engine", action="append", choices=tuple(ENGINES))
    parser.add_argument("--width", action="append", type=int, choices=(1024, 2048))
    parser.add_argument("--count", action="append", type=int, choices=(64, 256))
    parser.add_argument("--smoke", action="store_true", help="Use T=160, N=64, P=16.")
    parser.add_argument("--rerun", action="store_true", help="Remeasure already completed cases.")
    parser.add_argument("--worker", nargs=6, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        mode, t, n, p, cpu_string, output = args.worker
        t, n, p, output = int(t), int(n), int(p), Path(output)
        cpus = list(map(int, cpu_string.split(",")))
        row = dict(track="A", engine=ENGINES[mode], mode=mode, T=t, N=n, P=p, mem_type="RSS", cpus=cpus)
        try:
            result = _measure(mode, t, n, p, output, cpus)
        except MemoryError as error:
            result = dict(status="OOM", notes=str(error))
        _save_row(output, row | result)
        return 0

    _, _, physical_cpus = _cpu_topology()
    if len(physical_cpus) < 16:
        parser.error(f"At least 16 physical cores must be available; affinity exposes {len(physical_cpus)}.")
    cpu_string = ",".join(map(str, physical_cpus[:16]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t, widths, counts = ((160, (64,), (16,)) if args.smoke else
                         (50_000, args.width or (1024, 2048), args.count or (64, 256)))
    rows = [_case(mode, t, n, p, cpu_string, args.output_dir, args.rerun)
            for mode in args.engine or ENGINES for n in widths for p in counts]
    for row in rows:
        print(json.dumps(row), flush=True)
    return int(any(row["status"] != "OK" for row in rows))


if __name__ == "__main__":
    sys.exit(main())
