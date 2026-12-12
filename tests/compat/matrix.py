"""Fixed-input comparison for Sandevistan on one CUDA device. Run in each isolated environment."""

from __future__ import annotations

import json
import platform
import sys
import traceback
from importlib.metadata import requires
from pathlib import Path

import numpy as np
import torch
import triton

save = Path(sys.argv[1])
save.parent.mkdir(parents=True, exist_ok=True)
ref = Path(sys.argv[2]) if len(sys.argv) > 2 else None
info = {
    "torch": torch.__version__,
    "triton": triton.__version__,
    "python": platform.python_version(),
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
    "arch": list(torch.cuda.get_device_capability(0)),
    "torch_requires": [s for s in requires("torch") if "triton" in s.lower()],
    "results": {},
}


def checkpoint():
    save.with_suffix(".json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def error(e):
    chain = []
    while e is not None:
        chain.append(type(e).__name__ + ": " + str(e).splitlines()[-1][:300])
        e = e.__cause__ or e.__context__
    return " <- ".join(chain)


try:
    import sandevistan as sdv
except Exception as e:
    info["import_error"] = error(e)
    checkpoint()
    raise
try:
    from triton.experimental.gluon import language as gl
except ModuleNotFoundError as ex:
    if ex.name not in ("triton.experimental", "triton.experimental.gluon"):
        raise
    gl = None
info["gluon"] = {n: hasattr(gl, n) for n in ("num_warps", "gather")}
print(info, flush=True)
rng = np.random.default_rng(20261212)


def gpu(x):
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).cuda()


def panel(t, n):
    a = rng.integers(-130, 130, size=(t, n)).astype("float32") / 64
    r = rng.standard_normal(size=(t, n), dtype="float32")
    a[1, ::11] = np.nan
    r[1, ::9] = np.nan
    a[3] = 1
    r[5] = 0
    return gpu(a), gpu(r)


a, r = panel(96, 137)
wide, y = panel(65, 5718)
e = gpu(rng.standard_normal((96, 137, 3)))
ref_data = np.load(ref, allow_pickle=False) if ref else {}
outputs = {}


def check(label, fn):
    try:
        v = fn()
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().numpy()
        arr = np.asarray(v)
        torch.cuda.synchronize()
        s = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "finite": int(np.isfinite(arr).sum()),
        }
        if label in ref_data:
            target = ref_data[label]
            assert target.shape == arr.shape and arr.dtype == target.dtype
            eq = all(
                np.array_equal(f(arr), f(target))
                for f in (np.isfinite, np.isnan, np.isposinf, np.isneginf)
            )
            keep = np.isfinite(arr) & np.isfinite(target)
            delta = np.abs(arr[keep].astype(np.float64) - target[keep].astype(np.float64))
            s.update(
                masks_equal=eq,
                finite_bits_equal=arr[keep].tobytes() == target[keep].tobytes(),
                max_abs=float(delta.max(initial=0)),
                exact_equal=arr.tobytes() == target.tobytes(),
            )
        outputs[label] = arr
        info["results"][label] = s
        print(label, s, flush=True)
    except Exception as ex:
        print(label, error(ex), flush=True)
        traceback.print_exc()
        info["results"][label] = {"error": error(ex)}
    checkpoint()


for key, x in [("137", a), ("5718", wide)]:
    for ties in ("first", "average"):
        check("rank_" + key + "_" + ties, lambda: sdv.compute(sdv.cs_rank(x, ties=ties)))
    check("spearman_" + key, lambda: sdv.cs_ic(x, r if key == "137" else y))
check(
    "factors_spearman_5718",
    lambda: sdv.eval_factors({"f": sdv.shift(wide, 0)}, y, metrics=("rank_ic",)).daily_rank_ic,
)
check("pearson", lambda: sdv.cs_ic(a, r, method="pearson"))
for dt in ("float32", "float64"):

    def neutral():
        m = torch.backends.cuda.matmul
        attr = "fp32_precision" if hasattr(m, "fp32_precision") else "allow_tf32"
        old = getattr(m, attr)
        v = sdv.compute(sdv.cs_neutralize(a, e, compute_dtype=dt))
        assert getattr(m, attr) == old
        return v

    check("neutralize_" + dt, neutral)
    cfg = sdv.CompileConfig(compute_dtype=dt)
    check("rolling_corr_" + dt, lambda: sdv.compute(sdv.rolling_corr(a, r, 15), config=cfg))

    def graph():
        x = sdv.compute(sdv.ema(a, 5), config=cfg, use_cuda_graph=True)
        snap = x.clone()
        out = sdv.compute(sdv.ema(r, 9), config=cfg, use_cuda_graph=True)
        torch.testing.assert_close(x, snap, equal_nan=True, rtol=0, atol=0)
        torch.testing.assert_close(
            out, sdv.compute(sdv.ema(r, 9), config=cfg), equal_nan=True, rtol=0, atol=0
        )
        from sandevistan import _cuda_graph

        assert a.device in _cuda_graph._GRAPHS
        return out

    check("graph_" + dt, graph)
    g = sdv.macd(a, sdv.param("fast"), sdv.param("slow"), 3)[2]
    params = {"fast": [2, 4, 5, 5], "slow": [6, 8, 10, 13]}
    check("macd_" + dt, lambda: sdv.compute_grid(g, params, config=cfg))

    def ic(fuse):
        return sdv.grid_search(
            g, params, r, config=cfg, fuse_online_ic=fuse, param_chunk_size=3
        ).daily_ic

    check("online_" + dt, lambda: ic(True))
    check("materialized_" + dt, lambda: ic(False))

    def full():
        q = sdv.grid_search(
            g,
            params,
            r * 0.01,
            config=cfg,
            metrics=("ic", "rank_ic", "top_k"),
            param_chunk_size=2,
            tradable_mask=r.isfinite(),
            portfolio_config=sdv.PortfolioConfig(mode="top_k", top_k=9),
        )
        assert len(q.field_names) == 17
        return np.stack([q.field(n) for n in q.field_names], axis=1)

    check("grid17_" + dt, full)
check("combine", lambda: sdv.combine_factors([a, a * 2, r], r, method="max_icir", win=12, lag=2))
check(
    "nav",
    lambda: (
        sdv.backtest(a, r * 0.01, mode="top_k", top_k=9, tradable_mask=r.isfinite()).equity_curve
    ),
)
np.savez(save.with_suffix(".npz"), **outputs)
info["count"] = len(info["results"])
info["computed"] = len(outputs)
for k in ("masks_equal", "finite_bits_equal", "exact_equal"):
    if ref:
        info[k] = sum(int(x.get(k, False)) for x in info["results"].values())
checkpoint()
print({k: v for k, v in info.items() if k != "results"})
if len(outputs) != 24:
    raise SystemExit(f"Expected 24 successful checks, got {len(outputs)}. See {save.with_suffix('.json')}.")
