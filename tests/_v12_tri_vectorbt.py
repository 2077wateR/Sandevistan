"""Parallel VectorBT indicator adapters for the three-engine MACD grid."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np


_CHUNK_SIZE = 16
_NUMBA_CACHE_GROUP = 4
_WINDOW_NAMES = ("fast", "slow", "signal")


def grid_workspace_bytes(t, n, params, *, cores, backend, mode):
    """Estimate peak physical memory above the already-live price and return inputs."""
    p = len(params["fast"])
    active = p if mode == "wide" else min(p, _CHUNK_SIZE)
    plane_bytes = t * n * np.dtype(np.float64).itemsize
    score_bytes = (p + active) * t * np.dtype(np.float32).itemsize
    if backend == "numba":
        cache_group = active if mode == "wide" else min(active, _NUMBA_CACHE_GROUP)
        ema_windows = max(
            len(set(params["fast"][start:start + cache_group]) | set(params["slow"][start:start + cache_group]))
            for start in range(0, p, cache_group)
        )
        # Fortran-order prices, cached averages and overlapping MACD/signal temporaries.
        return (active + ema_windows + 6) * plane_bytes + score_bytes
    # Fortran-order prices, histogram scratch and one work buffer for each C output.
    per_worker_bytes = 2 * t * np.dtype(np.float64).itemsize
    return (active + 3) * plane_bytes + min(cores, n) * per_worker_bytes + score_bytes


def _numba_writer(njit, *, stream):
    from vectorbt.indicators.nb import macd_apply_nb, macd_cache_nb

    @njit(nogil=True)
    def write(close, windows, factors, left):
        fast, slow, signal = windows
        count = len(fast)
        fast_windows = [fast[i] for i in range(count)]
        slow_windows = [slow[i] for i in range(count)]
        signal_windows = [signal[i] for i in range(count)]
        ewm = [True] * count
        cache = macd_cache_nb(close, fast_windows, slow_windows, signal_windows, ewm, ewm, False)
        for i in range(count):
            macd, signal_line = macd_apply_nb(close, fast[i], slow[i], signal[i], True, True, False, cache)
            for row in range(close.shape[0]):
                for col in range(close.shape[1]):
                    factors[i, row, left + col] = macd[row, col] - signal_line[row, col]

    if not stream:
        return write

    def write_stream(close, windows, factors, left):
        for start in range(0, windows.shape[1], _NUMBA_CACHE_GROUP):
            stop = min(start + _NUMBA_CACHE_GROUP, windows.shape[1])
            # Cache ownership ends with the native call. Keep the full IC block
            # while limiting the EMA state simultaneously live across workers.
            write(close, np.ascontiguousarray(windows[:, start:stop]), factors[start:stop], left)

    return write_stream


def _talib_writer(njit):
    import ctypes
    import talib._ta_lib as extension

    # Resolve the same TA-Lib C implementation linked by the installed Python wrapper.
    library = ctypes.CDLL(extension.__file__)
    ta_macd = library.TA_MACD
    integer = ctypes.c_int
    real_pointer = ctypes.POINTER(ctypes.c_double)
    integer_pointer = ctypes.POINTER(integer)
    ta_macd.argtypes = [
        integer, integer, real_pointer, integer, integer, integer,
        integer_pointer, integer_pointer, real_pointer, real_pointer, real_pointer,
    ]
    ta_macd.restype = integer
    ta_lookback = library.TA_MACD_Lookback
    ta_lookback.argtypes = [integer, integer, integer]
    ta_lookback.restype = integer

    @njit(nogil=True)
    def write(close, windows, factors, left):
        rows, cols = close.shape
        fast, slow, signal = windows
        histogram = np.empty((cols, rows), dtype=np.float64)
        macd = np.empty(rows, dtype=np.float64)
        signal_line = np.empty(rows, dtype=np.float64)
        begin = np.empty(1, dtype=np.int32)
        count = np.empty(1, dtype=np.int32)
        first = np.empty(cols, dtype=np.int64)
        for col in range(cols):
            start = 0
            while start < rows and np.isnan(close[start, col]):
                start += 1
            first[col] = start

        for i in range(len(fast)):
            lookback = ta_lookback(fast[i], slow[i], signal[i])
            if lookback < 0:
                raise ValueError("TA-Lib MACD rejected the periods")
            for col in range(cols):
                start = first[col]
                warm = min(rows, start + lookback)
                histogram[col, :warm] = np.nan
                if warm == rows:
                    continue
                status = ta_macd(
                    0, rows - start - 1, close[start:, col].ctypes,
                    fast[i], slow[i], signal[i], begin.ctypes, count.ctypes,
                    macd.ctypes, signal_line.ctypes, histogram[col, warm:].ctypes,
                )
                if status != 0 or begin[0] != lookback or count[0] != rows - warm:
                    raise RuntimeError("TA-Lib MACD returned an unexpected output range")

            for row in range(rows):
                for col in range(cols):
                    factors[i, row, left + col] = histogram[col, row]

    return write


def _histogram_writer(backend, *, mode="wide"):
    from numba import njit

    if backend == "numba":
        return _numba_writer(njit, stream=mode == "stream")
    if backend == "talib":
        return _talib_writer(njit)
    raise ValueError(f"Unknown VectorBT backend {backend!r}")


def prepare_grid(close, fwd_ret, params, *, cores, backend, mode):
    """Warm the compiled paths and return a callable producing daily float32 IC."""
    from _v12_tri_common import configure_numba, pearson_ic

    if mode not in ("wide", "stream"):
        raise ValueError(f"Unknown VectorBT workload mode {mode!r}")
    if close.ndim != 2 or close.shape != fwd_ret.shape or min(close.shape) == 0:
        raise ValueError("Prices and forward returns must have matching nonempty panels")
    windows = np.ascontiguousarray([params[name] for name in _WINDOW_NAMES], dtype=np.int64)
    if windows.shape[1] == 0:
        raise ValueError("At least one aligned MACD parameter set is required")

    rows, cols = close.shape
    p = windows.shape[1]
    chunk = p if mode == "wide" else _CHUNK_SIZE
    workers = min(cols, cores)
    shards = [(i * cols // workers, (i + 1) * cols // workers) for i in range(workers)]
    writer = _histogram_writer(backend, mode=mode)
    configure_numba(cores)

    started = perf_counter()
    for width in {min(2, right - left) for left, right in shards}:
        warm_close = np.full((64, width), 100.0, dtype=np.float64, order="F")
        warm_histogram = np.empty((1, 64, width), dtype=np.float64)
        writer(warm_close, np.array([[5], [24], [5]], dtype=np.int64), warm_histogram, 0)
    pearson_ic(warm_histogram, np.zeros((64, width), dtype=fwd_ret.dtype))
    compile_s = perf_counter() - started

    def run():
        prices = np.asfortranarray(close, dtype=np.float64)
        scores = np.empty((p, rows), dtype=np.float32)
        with ThreadPoolExecutor(max_workers=cores) as executor:
            for start in range(0, p, chunk):
                stop = min(start + chunk, p)
                factors = np.empty((stop - start, rows, cols), dtype=np.float64)
                current_windows = np.ascontiguousarray(windows[:, start:stop])
                futures = [
                    executor.submit(writer, prices[:, left:right], current_windows, factors, left)
                    for left, right in shards
                ]
                for future in futures:
                    future.result()
                # No indicator worker is computing while parallel Pearson uses all cores.
                scores[start:stop] = pearson_ic(factors, fwd_ret)
                del factors
        return scores

    if backend == "numba":
        indicator = "VectorBT MACD EMA cache/apply kernels in a GIL-free Numba driver"
    else:
        indicator = "VectorBT TA-Lib MACD backend via the same C ABI in a GIL-free Numba driver"
    notes = (
        f"{indicator}; the Python indicator factory and Pandas wrapping are bypassed. "
        f"FP64 histogram, {workers} column shards, {cores} Numba prange threads for IC."
    )
    if backend == "numba" and mode == "stream":
        notes += (f" Each {_CHUNK_SIZE}-parameter histogram block restricts each worker's "
                  f"EMA cache to groups of {_NUMBA_CACHE_GROUP} triplets.")
    return run, compile_s, notes
