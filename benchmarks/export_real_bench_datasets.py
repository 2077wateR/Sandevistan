"""Export frozen real A-share benchmark panels (D4 daily, D5 2025 5m) with SHA256 manifests.

The exported directory contains read-only NumPy `.npy` panels plus `manifest.json`,
allowing remote multi-GPU hosts to run byte-identical real-market experiments without
transferring tens of gigabytes of raw Parquet files.
"""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
from datetime import date, datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sandevistan as sdv


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data"
DEFAULT_OUT = ROOT / "cache" / "dual_gpu_real_datasets"
BASE_FIELDS = ("open", "high", "low", "close", "volume", "amount")
DERIVED_FIELDS = ("vwap", "returns", "bench_open", "bench_close")
ALL_INPUT_FIELDS = (*BASE_FIELDS, *DERIVED_FIELDS)
MIB = 1024**2


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    description: str
    freq: str
    session: str
    start_date: str
    end_date: str
    annual_periods: int
    bars_per_day: int
    chunk_days: int | None = None


DATASET_SPECS: dict[str, DatasetSpec] = {
    "real_daily": DatasetSpec(
        name="real_daily",
        description="D4: Full-period real A-share daily panels (2020-2026)",
        freq="1d",
        session="calendar",
        start_date="2020-01-01",
        end_date="2026-04-17",
        annual_periods=252,
        bars_per_day=1,
        chunk_days=None,
    ),
    "real_5m_2025": DatasetSpec(
        name="real_5m_2025",
        description="D5: Full-year 2025 real A-share 5-minute panels (cn_a session)",
        freq="5m",
        session="cn_a",
        start_date="2025-01-01",
        end_date="2025-12-31",
        annual_periods=252 * 48,
        bars_per_day=48,
        chunk_days=20,
    ),
}


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * MIB):
            digest.update(chunk)
    return digest.hexdigest()


def _aggregate_sha256(files: dict[str, dict]) -> str:
    lines = [f"{files[name]['sha256']}  {name}" for name in sorted(files)]
    return sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


def _save_npy(path: Path, array: np.ndarray) -> dict:
    tmp = path.with_name(f".{path.name}.tmp.npy")
    np.save(tmp, array, allow_pickle=False)
    tmp.replace(path)
    return {
        "bytes": path.stat().st_size,
        "sha256": _file_sha256(path),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }


def _save_derived_streamed(
    folder: Path,
    base: dict[str, np.ndarray],
    shape: tuple[int, int],
    block_rows: int = 512,
) -> tuple[dict[str, dict], dict[str, float]]:
    """Compute and stream-write vwap, returns, bench_open, bench_close without huge RAM spikes."""
    rows, cols = shape
    targets = {
        name: np.lib.format.open_memmap(folder / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape)
        for name in DERIVED_FIELDS
    }
    nan_counts = {name: 0 for name in DERIVED_FIELDS}
    total_cells = rows * cols

    open_arr = base["open"]
    high_arr = base["high"]
    low_arr = base["low"]
    close_arr = base["close"]
    vol_arr = base["volume"]
    amt_arr = base["amount"]

    with np.errstate(divide="ignore", invalid="ignore"):
        for start in range(0, rows, block_rows):
            stop = min(rows, start + block_rows)
            o = np.asarray(open_arr[start:stop], dtype=np.float32)
            h = np.asarray(high_arr[start:stop], dtype=np.float32)
            l = np.asarray(low_arr[start:stop], dtype=np.float32)
            c = np.asarray(close_arr[start:stop], dtype=np.float32)
            v = np.asarray(vol_arr[start:stop], dtype=np.float32)
            a = np.asarray(amt_arr[start:stop], dtype=np.float32)

            # VWAP: true amount / volume when liquid, fallback to OHLC4 when volume == 0.
            ohlc4 = (o + h + l + c) * np.float32(0.25)
            valid_av = np.isfinite(a) & np.isfinite(v) & (v > np.float32(0.0)) & (a >= np.float32(0.0))
            vwap = np.where(valid_av, a / v, ohlc4).astype(np.float32, copy=False)
            # Keep NaN where close itself is missing (delisted/not yet listed/suspended).
            vwap = np.where(np.isfinite(c), vwap, np.float32(np.nan))
            targets["vwap"][start:stop] = vwap
            nan_counts["vwap"] += int(np.count_nonzero(~np.isfinite(vwap)))

            # Period-over-period simple return.
            if start == 0:
                prev = np.full((1, cols), np.nan, dtype=np.float32)
            else:
                prev = np.asarray(close_arr[start - 1 : start], dtype=np.float32)
            lag = np.concatenate((prev, c[:-1]), axis=0)
            valid_ret = np.isfinite(c) & np.isfinite(lag) & (lag > np.float32(0.0))
            ret = np.where(valid_ret, c / lag - np.float32(1.0), np.float32(np.nan)).astype(np.float32, copy=False)
            targets["returns"][start:stop] = ret
            nan_counts["returns"] += int(np.count_nonzero(~np.isfinite(ret)))

            # Equal-weighted cross-sectional market benchmark (open & close).
            bo = np.nanmean(o, axis=1, keepdims=True).astype(np.float32)
            bc = np.nanmean(c, axis=1, keepdims=True).astype(np.float32)
            bo_full = np.broadcast_to(bo, (stop - start, cols))
            bc_full = np.broadcast_to(bc, (stop - start, cols))
            targets["bench_open"][start:stop] = bo_full
            targets["bench_close"][start:stop] = bc_full
            nan_counts["bench_open"] += int(np.count_nonzero(~np.isfinite(bo_full)))
            nan_counts["bench_close"] += int(np.count_nonzero(~np.isfinite(bc_full)))

    files = {}
    for name, mem in targets.items():
        mem.flush()
        del mem
        path = folder / f"{name}.npy"
        files[path.name] = {
            "bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
            "shape": [rows, cols],
            "dtype": "float32",
        }
    nan_ratios = {name: round(count / max(total_cells, 1), 6) for name, count in nan_counts.items()}
    return files, nan_ratios


def _close_tie_ratio(close: np.ndarray, sample_rows: int = 256) -> float:
    """Measure average fraction of valid assets per bar sharing an exact float32 close price."""
    rows = close.shape[0]
    if rows == 0:
        return 0.0
    indices = np.linspace(0, rows - 1, min(rows, sample_rows), dtype=np.int64)
    ratios = []
    for idx in indices:
        row = np.asarray(close[idx], dtype=np.float32)
        valid = row[np.isfinite(row)]
        if valid.size < 2:
            continue
        _, counts = np.unique(valid, return_counts=True)
        tied = int(counts[counts > 1].sum())
        ratios.append(tied / valid.size)
    return round(float(np.mean(ratios)) if ratios else 0.0, 6)


def _dated_files_in_range(source_dir: Path, start_date: str, end_date: str) -> list[tuple[date, Path]]:
    lo = date.fromisoformat(start_date)
    hi = date.fromisoformat(end_date)
    matched = []
    for path in sorted(source_dir.rglob("*.parquet")):
        if not path.is_file() or path.stat().st_size == 0:
            continue
        stem = path.stem.replace("-", "")
        if len(stem) != 8 or not stem.isdigit():
            continue
        day = date(int(stem[:4]), int(stem[4:6]), int(stem[6:8]))
        if lo <= day <= hi:
            matched.append((day, path))
    if not matched:
        raise FileNotFoundError(f"No Parquet files in {source_dir} for {start_date}..{end_date}")
    return matched


def _export_chunked(spec: DatasetSpec, source_dir: Path, folder: Path) -> tuple[dict[str, dict], dict[str, float], np.ndarray, tuple[int, int], float, float, float]:
    """Stream-export multi-month intraday datasets in bounded day chunks to keep host RAM < 2 GiB."""
    import polars as pl

    day_files = _dated_files_in_range(source_dir, spec.start_date, spec.end_date)
    paths = [p for _, p in day_files]
    # Fast low-RAM pass to collect the exact canonical sorted asset universe across the range.
    codes_series = pl.scan_parquet(paths).select(pl.col("code").cast(pl.String)).unique().sort("code").collect()["code"]
    canonical_codes = np.asarray(codes_series.to_list(), dtype="U32")
    cols = len(canonical_codes)
    total_days = len(day_files)
    rows = total_days * spec.bars_per_day
    total_cells = rows * cols
    print(f"[{spec.name}] Streaming {total_days} trading days ({rows:,} bars x {cols:,} assets) in chunks of {spec.chunk_days} days ...",
          flush=True)

    base_mm = {
        name: np.lib.format.open_memmap(folder / f"{name}.npy", mode="w+", dtype=np.float32, shape=(rows, cols))
        for name in BASE_FIELDS
    }
    for mm in base_mm.values():
        mm[:] = np.nan

    all_dates = np.empty(rows, dtype="datetime64[ns]")
    cursor = 0
    step = spec.chunk_days or total_days
    for start_idx in range(0, total_days, step):
        batch = day_files[start_idx : start_idx + step]
        batch_paths = [p for _, p in batch]
        panels = sdv.load_aligned_panels(
            batch_paths,
            date_col=None,
            freq=spec.freq,
            session=spec.session,
            fields=BASE_FIELDS,
            auto_column_map=True,
            cache_dir=None,
        )
        c_rows = panels.inputs["close"].shape[0]
        expected_rows = len(batch) * spec.bars_per_day
        if c_rows != expected_rows:
            raise RuntimeError(
                f"[{spec.name}] Chunk {batch[0][0]}..{batch[-1][0]} returned {c_rows} bars, expected {expected_rows}"
            )
        chunk_codes = np.asarray(panels.codes, dtype="U32")
        col_idx = np.searchsorted(canonical_codes, chunk_codes)
        if not np.array_equal(canonical_codes[col_idx], chunk_codes):
            raise RuntimeError(f"[{spec.name}] Code alignment mismatch in chunk {batch[0][0]}")
        for name in BASE_FIELDS:
            base_mm[name][cursor : cursor + c_rows, col_idx] = np.asarray(panels.inputs[name], dtype=np.float32)
        all_dates[cursor : cursor + c_rows] = panels.dates
        cursor += c_rows
        print(f"  [{spec.name}] wrote {cursor:,}/{rows:,} bars ({batch[0][0]}..{batch[-1][0]})", flush=True)
        del panels
        gc.collect()

    if cursor != rows:
        raise RuntimeError(f"[{spec.name}] Wrote {cursor} bars, expected {rows}")

    for mm in base_mm.values():
        mm.flush()

    # Stream-compute fwd_ret and tradable_mask directly from memmaps.
    fwd_mm = np.lib.format.open_memmap(folder / "fwd_ret.npy", mode="w+", dtype=np.float32, shape=(rows, cols))
    mask_mm = np.lib.format.open_memmap(folder / "tradable_mask.npy", mode="w+", dtype=bool, shape=(rows, cols))
    close_mm = base_mm["close"]
    vol_mm = base_mm["volume"]

    nan_counts = {name: 0 for name in (*BASE_FIELDS, "fwd_ret")}
    finite_vol_count = 0
    zero_vol_count = 0
    tradable_count = 0
    block_rows = 512
    with np.errstate(divide="ignore", invalid="ignore"):
        for start in range(0, rows, block_rows):
            stop = min(rows, start + block_rows)
            for name in BASE_FIELDS:
                blk = np.asarray(base_mm[name][start:stop], dtype=np.float32)
                nan_counts[name] += int(np.count_nonzero(~np.isfinite(blk)))
            c_cur = np.asarray(close_mm[start:stop], dtype=np.float32)
            if stop < rows:
                c_nxt = np.asarray(close_mm[start + 1 : stop + 1], dtype=np.float32)
            else:
                tail = np.full((1, cols), np.nan, dtype=np.float32)
                c_nxt = np.concatenate((c_cur[1:], tail), axis=0)
            valid_fwd = np.isfinite(c_cur) & np.isfinite(c_nxt) & (c_cur != np.float32(0.0))
            fwd_blk = np.where(valid_fwd, c_nxt / c_cur - np.float32(1.0), np.float32(np.nan)).astype(np.float32, copy=False)
            fwd_mm[start:stop] = fwd_blk
            nan_counts["fwd_ret"] += int(np.count_nonzero(~np.isfinite(fwd_blk)))

            v_blk = np.asarray(vol_mm[start:stop], dtype=np.float32)
            f_v = np.isfinite(v_blk)
            t_blk = f_v & (v_blk > np.float32(0.0))
            mask_mm[start:stop] = t_blk
            finite_vol_count += int(np.count_nonzero(f_v))
            zero_vol_count += int(np.count_nonzero(f_v & (v_blk <= np.float32(0.0))))
            tradable_count += int(np.count_nonzero(t_blk))

    fwd_mm.flush()
    mask_mm.flush()
    tie_ratio = _close_tie_ratio(close_mm)
    derived_files, derived_nans = _save_derived_streamed(folder, base_mm, (rows, cols))

    del fwd_mm, mask_mm, base_mm
    gc.collect()

    files: dict[str, dict] = {}
    for name in (*BASE_FIELDS, "fwd_ret"):
        p = folder / f"{name}.npy"
        files[p.name] = {"bytes": p.stat().st_size, "sha256": _file_sha256(p), "shape": [rows, cols], "dtype": "float32"}
    p_mask = folder / "tradable_mask.npy"
    files[p_mask.name] = {"bytes": p_mask.stat().st_size, "sha256": _file_sha256(p_mask), "shape": [rows, cols], "dtype": "bool"}
    files["dates.npy"] = _save_npy(folder / "dates.npy", all_dates)
    files["codes.npy"] = _save_npy(folder / "codes.npy", canonical_codes)
    files.update(derived_files)

    nan_ratios = {name: round(count / max(total_cells, 1), 6) for name, count in nan_counts.items()}
    nan_ratios.update(derived_nans)
    zero_vol_ratio = round(zero_vol_count / max(finite_vol_count, 1), 6)
    tradable_ratio = round(tradable_count / max(total_cells, 1), 6)
    return files, nan_ratios, all_dates, (rows, cols), zero_vol_ratio, tradable_ratio, tie_ratio


def export_dataset(spec: DatasetSpec, source_dir: Path, out_root: Path, *, force: bool = False) -> dict:
    folder = out_root / spec.name
    manifest_path = folder / "manifest.json"
    if manifest_path.is_file() and not force:
        manifest = verify_dataset(folder)
        print(f"[{spec.name}] Already exported and verified ({manifest['shape'][0]:,} x {manifest['shape'][1]:,}, "
              f"{manifest['total_mib']:.1f} MiB, sha256={manifest['dataset_sha256'][:12]}).", flush=True)
        return manifest

    folder.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    if spec.chunk_days is not None:
        files, nan_ratios, dates_arr, (rows, cols), zero_vol_ratio, tradable_ratio, tie_ratio = _export_chunked(
            spec, source_dir, folder
        )
    else:
        print(f"[{spec.name}] Loading {spec.freq} ({spec.session}) {spec.start_date}..{spec.end_date} from {source_dir} ...",
              flush=True)
        panels = sdv.load_aligned_panels(
            source_dir,
            date_col=None,
            freq=spec.freq,
            session=spec.session,
            fields=BASE_FIELDS,
            start_date=spec.start_date,
            end_date=spec.end_date,
            auto_column_map=True,
            cache_dir=None,
        )
        load_sec = perf_counter() - started
        rows, cols = panels.inputs["close"].shape
        unique_days, day_counts = np.unique(panels.dates.astype("datetime64[D]"), return_counts=True)
        if not np.all(day_counts == spec.bars_per_day):
            raise RuntimeError(
                f"[{spec.name}] Expected {spec.bars_per_day} bars/day across {len(unique_days)} days, "
                f"got min={int(day_counts.min())}, max={int(day_counts.max())}"
            )
        total_cells = rows * cols
        print(f"[{spec.name}] Loaded {rows:,} bars x {cols:,} assets in {load_sec:.2f} s. Writing panels ...", flush=True)

        files = {}
        nan_ratios = {}
        for name in BASE_FIELDS:
            arr = np.ascontiguousarray(panels.inputs[name], dtype=np.float32)
            files[f"{name}.npy"] = _save_npy(folder / f"{name}.npy", arr)
            nan_ratios[name] = round(int(np.count_nonzero(~np.isfinite(arr))) / max(total_cells, 1), 6)

        fwd_ret = np.ascontiguousarray(panels.fwd_ret, dtype=np.float32)
        files["fwd_ret.npy"] = _save_npy(folder / "fwd_ret.npy", fwd_ret)
        nan_ratios["fwd_ret"] = round(int(np.count_nonzero(~np.isfinite(fwd_ret))) / max(total_cells, 1), 6)

        tradable = np.ascontiguousarray(panels.tradable_mask, dtype=bool)
        files["tradable_mask.npy"] = _save_npy(folder / "tradable_mask.npy", tradable)
        dates_arr = np.asarray(panels.dates)
        files["dates.npy"] = _save_npy(folder / "dates.npy", dates_arr)
        files["codes.npy"] = _save_npy(folder / "codes.npy", np.asarray(panels.codes, dtype="U32"))

        derived_files, derived_nans = _save_derived_streamed(folder, panels.inputs, (rows, cols))
        files.update(derived_files)
        nan_ratios.update(derived_nans)

        vol = panels.inputs["volume"]
        finite_vol = np.isfinite(vol)
        zero_vol_ratio = round(
            int(np.count_nonzero(finite_vol & (vol <= 0))) / max(int(np.count_nonzero(finite_vol)), 1),
            6,
        )
        tradable_ratio = round(int(np.count_nonzero(tradable)) / max(total_cells, 1), 6)
        tie_ratio = _close_tie_ratio(panels.inputs["close"])

    total_bytes = sum(entry["bytes"] for entry in files.values())
    manifest = {
        "schema_version": 1,
        "name": spec.name,
        "description": spec.description,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source_dir),
        "freq": spec.freq,
        "session": spec.session,
        "start_date": spec.start_date,
        "end_date": spec.end_date,
        "first_bar": str(dates_arr[0]) if rows else "",
        "last_bar": str(dates_arr[-1]) if rows else "",
        "shape": [rows, cols],
        "annual_periods": spec.annual_periods,
        "input_fields": list(ALL_INPUT_FIELDS),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / MIB, 2),
        "export_sec": round(perf_counter() - started, 2),
        "diagnostics": {
            "nan_ratio": nan_ratios,
            "zero_volume_ratio_finite": zero_vol_ratio,
            "tradable_ratio": tradable_ratio,
            "cross_sectional_close_tie_ratio": tie_ratio,
        },
        "files": files,
        "dataset_sha256": _aggregate_sha256(files),
    }
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_manifest.replace(manifest_path)

    print(
        f"[{spec.name}] Done in {manifest['export_sec']:.2f} s | {rows:,} x {cols:,} | "
        f"{manifest['total_mib']:.1f} MiB | close NaN {nan_ratios['close']*100:.2f}% | "
        f"tradable {tradable_ratio*100:.2f}% | close tie {tie_ratio*100:.2f}% | "
        f"sha256={manifest['dataset_sha256'][:12]}",
        flush=True,
    )
    return manifest


def verify_dataset(folder: Path) -> dict:
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {folder}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest["files"]
    for filename, meta in files.items():
        path = folder / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing dataset file: {path}")
        actual_bytes = path.stat().st_size
        if actual_bytes != meta["bytes"]:
            raise ValueError(f"Size mismatch for {path}: expected {meta['bytes']}, got {actual_bytes}")
        actual_sha = _file_sha256(path)
        if actual_sha != meta["sha256"]:
            raise ValueError(f"SHA256 mismatch for {path}: expected {meta['sha256']}, got {actual_sha}")
    expected_agg = _aggregate_sha256(files)
    if expected_agg != manifest["dataset_sha256"]:
        raise ValueError(f"Aggregate SHA256 mismatch in {manifest_path}")
    return manifest


def load_real_dataset(
    folder: Path,
    *,
    fields: tuple[str, ...] | None = None,
    include_tradable_mask: bool = True,
    verify: bool = False,
) -> tuple[dict, dict]:
    """Return a Sandevistan cluster data_source mapping (path-backed mmap) and manifest."""
    manifest = verify_dataset(folder) if verify else json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    selected = tuple(manifest["input_fields"]) if fields is None else tuple(fields)
    source: dict = {
        "inputs": {name: folder / f"{name}.npy" for name in selected},
        "fwd_ret": folder / "fwd_ret.npy",
        "annual_periods": int(manifest["annual_periods"]),
    }
    if include_tradable_mask and (folder / "tradable_mask.npy").is_file():
        source["tradable_mask"] = folder / "tradable_mask.npy"
    return source, manifest


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE, help="Root directory of raw daily Parquet files")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help="Destination directory for frozen .npy panels")
    parser.add_argument("--dataset", choices=tuple(DATASET_SPECS), action="append",
                        help="Dataset(s) to export or verify (default: both real_daily and real_5m_2025)")
    parser.add_argument("--force", action="store_true", help="Re-export even if an existing verified manifest is present")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing exported datasets against manifest.json")
    args = parser.parse_args(argv)

    names = args.dataset or list(DATASET_SPECS)
    summary = {}
    for name in names:
        spec = DATASET_SPECS[name]
        if args.verify_only:
            manifest = verify_dataset(args.out_dir / name)
            print(f"[{name}] VERIFIED OK | {manifest['shape'][0]:,} x {manifest['shape'][1]:,} | "
                  f"{manifest['total_mib']:.1f} MiB | sha256={manifest['dataset_sha256']}", flush=True)
        else:
            manifest = export_dataset(spec, args.source_dir, args.out_dir, force=args.force)
        summary[name] = {
            "shape": manifest["shape"],
            "total_mib": manifest["total_mib"],
            "dataset_sha256": manifest["dataset_sha256"],
        }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
