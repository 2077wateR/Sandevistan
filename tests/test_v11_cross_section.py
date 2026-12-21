"""NumPy references and CUDA acceptance for cross-sectional preprocessing."""

from unittest.mock import patch

import numpy as np
import pytest
import torch
import triton

import sandevistan as sdv


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def assert_panel(actual, expected):
    result = actual.cpu().numpy()
    np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
    np.testing.assert_allclose(result, expected, atol=1e-5, rtol=1e-5, equal_nan=True)


def np_preprocess(x, mode, *, n=3, a=1, groups=None):
    result = np.full(x.shape, np.nan, dtype=np.float64)
    for t, row in enumerate(x.astype(np.float64)):
        valid = np.isfinite(row)
        v = row[valid]
        if not v.size:
            continue
        if mode in ("mad", "sigma"):
            if mode == "mad":
                center = np.median(v)
                spread = np.median(np.abs(v - center))
            else:
                center, spread = v.mean(), v.std()
            result[t, valid] = np.clip(v, center - n * spread, center + n * spread) if spread else v
        elif mode == "scale":
            denominator = np.abs(v).sum()
            if denominator:
                result[t, valid] = a * (v / denominator)
        else:
            for group in np.unique(groups[t, valid]):
                if group >= 0:
                    members = valid & (groups[t] == group)
                    result[t, members] = row[members] - row[members].mean()
    return result


def np_neutralize(x, exposures, ridge=1e-6, intercept=True):
    exposures = exposures.astype(np.float64)
    if intercept:
        exposures = np.concatenate((exposures, np.ones((*exposures.shape[:2], 1))), axis=-1)
    result = np.full(x.shape, np.nan, dtype=np.float64)
    for t, (row, design) in enumerate(zip(x.astype(np.float64), exposures)):
        valid = np.isfinite(row) & np.isfinite(design).all(axis=-1)
        e, y = design[valid], row[valid]
        if len(y) <= e.shape[1]:
            continue
        gram = e.T @ e + ridge * np.eye(e.shape[1])
        if ridge == 0 and np.linalg.matrix_rank(e) < e.shape[1]:
            continue
        try:
            beta = np.linalg.solve(gram, e.T @ y)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(beta).all():
            result[t, valid] = y - e @ beta
    return result


def _ranks(v):
    u, mapping, count = np.unique(v, return_counts=True, return_inverse=True)
    return (np.cumsum(count) - 0.5 * (count - 1))[mapping]


def np_ic(x, returns, method="spearman"):
    t = returns.shape[0]
    result = np.full(x.shape[:-1], np.nan, dtype=np.float64)
    for index, row in enumerate(x.reshape(-1, returns.shape[-1])):
        y = returns[index % t]
        valid = np.isfinite(row) & np.isfinite(y)
        if valid.sum() < 2:
            continue
        a, b = row[valid].astype(np.float64), y[valid].astype(np.float64)
        if method == "spearman":
            a, b = _ranks(a), _ranks(b)
        a, b = a - a.mean(), b - b.mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom:
            result.flat[index] = np.clip(np.dot(a, b) / denom, -1, 1)
    return result


def np_combine(factors, returns=None, *, method, win=8, lag=1, min_periods=3, shrinkage=0.1):
    m, t, n = factors.shape
    result = np.full((t, n), np.nan, dtype=np.float64)
    if method == "equal":
        with np.errstate(divide="ignore", invalid="ignore"):
            valid = np.isfinite(factors)
            return np.where(valid, factors, 0).sum(axis=0, dtype=np.float64) / valid.sum(axis=0)
    ic = np_ic(factors, returns).astype(np.float32).astype(np.float64)
    for day in range(lag, t):
        rows = ic[:, max(0, day - lag - win + 1):day - lag + 1]
        valid = np.isfinite(rows)
        observed = valid.sum(axis=-1)
        eligible = observed >= max(min_periods, 1 if method == "ic" else 2)
        raw = np.zeros(m, dtype=np.float64)
        for i in np.flatnonzero(eligible):
            v = rows[i, valid[i]]
            raw[i] = v.mean()
            if method == "icir":
                spread = v.std(ddof=1)
                raw[i] = raw[i] / spread if spread else 0
        if method == "max_icir":
            ids = np.flatnonzero(eligible)
            cov = np.zeros((len(ids), len(ids)), dtype=np.float64)
            for j, i in enumerate(ids):
                for k, l in enumerate(ids):
                    paired = valid[i] & valid[l]
                    if paired.sum() >= max(min_periods, 2):
                        cov[j, k] = np.cov(rows[i, paired], rows[l, paired], ddof=1)[0, 1]
            shrunk = (1 - shrinkage) * cov + shrinkage * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(ids))
            raw[ids] = np.linalg.solve(shrunk, raw[ids])
        if np.abs(raw).sum():
            w = raw / np.abs(raw).sum()
            panel = factors[:, day]
            use = np.isfinite(panel) & (w[:, None] != 0.0)
            result[day] = np.where(use.any(axis=0), (np.where(use, panel, 0.0) * w[:, None]).sum(axis=0), np.nan)
    return result


def _panel(n, t=18):
    rng = np.random.default_rng(941)
    x = rng.normal(size=(t, n)).astype(np.float32)
    y = rng.integers(-5, 6, size=(t, n)).astype(np.float32)
    g = rng.integers(0, 7, size=(t, n), dtype=np.int64) * 2**40
    e = rng.standard_normal((t, n, 3)).astype(np.float32)
    x[0] = np.nan
    x[1] = 0.0
    x[3, 0] = np.inf
    x[4, -1] = -np.inf
    y[8, ::13] = -np.inf
    y[5, ::9] = np.nan
    e[6, ::8, 1] = np.inf
    g[3, ::5], g[4, ::7] = -1, -2
    return x, y, g, e


@pytest.mark.parametrize("n", [1, 127, 1025, 4096])
def test_numpy_preprocess_and_ic(n):
    x, y, g, e = _panel(n)
    a, b, group, exposure = (torch.from_numpy(z).cuda() for z in (x, y, g, e))
    inputs = {
        "mad": sdv.cs_winsorize(a),
        "sigma": sdv.cs_winsorize(a, method="sigma", n=1.9),
        "group": sdv.cs_demean(a, group),
        "scale": sdv.cs_scale(a, -2.0),
        "neutralize": sdv.cs_neutralize(a, exposure, add_intercept=False),
    }
    actual = sdv.compute(inputs)
    for key, options in (("mad", {}), ("sigma", {"n": 1.9}), ("group", {"groups": g}), ("scale", {"a": -2.0})):
        assert_panel(actual[key], np_preprocess(x, key, **options))
    assert_panel(actual["neutralize"], np_neutralize(x, e, intercept=False))
    for method in ("pearson", "spearman"):
        assert_panel(sdv.cs_ic(a, b, method), np_ic(x, y, method))
        assert_panel(sdv.cs_ic(torch.stack((a, -a)), b, method), np_ic(np.stack((x, -x)), y, method))


@pytest.mark.parametrize("n", [1, 127, 1025, 4096])
@pytest.mark.parametrize("method", ["equal", "ic", "icir", "max_icir"])
def test_combine_numpy(n, method):
    x, returns, _, _ = _panel(n, t=23)
    rng = np.random.default_rng(259)
    factors = np.stack((x, rng.normal(size=x.shape), rng.normal(size=x.shape))).astype(np.float32)
    factors[1, 4:7] = np.nan
    factors[2, 9:12] = np.inf
    factors[:, 16, 0] = np.nan
    values = [torch.from_numpy(row).cuda() for row in factors]
    y = torch.from_numpy(returns).cuda()
    exprs = dict(zip(("a", "b", "c"), (sdv.shift(values[0], 0), values[1], sdv.shift(values[2], 0))))
    options = dict(method=method, win=7, lag=2, min_periods=3, shrinkage=0.35)
    import sandevistan.runtime as runtime
    with patch.object(runtime, "compute", wraps=runtime.compute) as compute:
        a = sdv.combine_factors(exprs, None if method == "equal" else y, **options)
        assert compute.call_count == 1
    assert_panel(a, np_combine(factors, returns, **options))


@pytest.mark.parametrize("method", ["ic", "icir", "max_icir"])
def test_combine_future_mutation_is_bitwise(method):
    x, y, _, _ = _panel(127, 50)
    rng = np.random.default_rng(541)
    factors = np.stack((x, rng.normal(size=x.shape), rng.normal(size=x.shape))).astype(np.float32)
    y = torch.from_numpy(y).cuda()
    tensors = torch.from_numpy(factors).cuda()
    options = dict(method=method, win=11, lag=3, min_periods=4)
    before = sdv.combine_factors(list(tensors), y, **options)
    for end in (12, 26, 38):
        changed_values, changed_returns = tensors.clone(), y.clone()
        changed_values[:, end + 1:] *= -4.0
        changed_returns[end - options["lag"] + 1:] *= -7.0
        after = sdv.combine_factors(list(changed_values), changed_returns, **options)
        assert torch.equal(before[:end + 1].view(torch.int32), after[:end + 1].view(torch.int32))
        assert before[:end + 1].isfinite().any()


def test_degeneracy_and_orthogonality():
    x = torch.tensor([[7., 7., 7., 7.], [1., 5., np.nan, 8.], [0., 0., 0., np.nan],
                      [np.nan, np.nan, np.inf, -np.inf]], device="cuda")
    group = torch.tensor([[4, 4, 4, 4], [0, 0, 1, -1], [0, 1, 2, 3], [1, 1, 2, 2]], device="cuda")
    a, b, c, d = sdv.compute((sdv.cs_winsorize(x), sdv.cs_winsorize(x, "sigma"),
                             sdv.cs_demean(x, group), sdv.cs_scale(x)))
    assert torch.equal(a[0], x[0]) and torch.equal(b[0], x[0])
    assert c[2, :3].eq(0).all() and c[1, 2:].isnan().all()
    assert d[2:].isnan().all()
    rng = torch.Generator(device="cuda").manual_seed(98)
    e = torch.randn((9, 256, 3), generator=rng, device="cuda")
    x = torch.randn((9, 256), generator=rng, device="cuda") + e[..., 0] * 2.5
    x[0, 3:] = torch.nan
    residual = sdv.cs_neutralize(x, e, ridge=0).compute()
    assert residual[0].isnan().all()
    assert (e[1:].double().mT @ residual[1:].double().unsqueeze(-1)).abs().max() < 1e-4
    assert residual[1:].double().sum(-1).abs().max() < 1e-4
    duplicate = torch.cat((e, e[..., :1]), dim=-1)
    assert sdv.cs_neutralize(x, duplicate, ridge=0).compute().isnan().all()
    result = sdv.cs_neutralize(x, duplicate).compute()
    assert_panel(result, np_neutralize(x.cpu().numpy(), duplicate.cpu().numpy()))


def test_grid_and_no_recompile(monkeypatch):
    from sandevistan import cross_triton
    from sandevistan.partition import _partition
    from sandevistan.ir import OpCategory

    for kernel in cross_triton.KERNELS:
        kernel.device_caches.clear()
    calls = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda fn, **_: calls.append(fn.name))
    for t, n, b, chunk in ((21, 127, 2, 1), (23, 1025, 3, 2), (29, 4096, 4, 3)):
        x, y, group, exposure = (torch.from_numpy(z).cuda() for z in _panel(n, t))
        # Reuse the same dtype with very large, sparse group labels.
        factor = (sdv.ema(x, sdv.param("p")).cs_winsorize().cs_winsorize(method="sigma")
                  .cs_demean(group).cs_neutralize(exposure).cs_scale(sdv.param("a")))
        params = {"p": list(range(2, 2 + b)), "a": [1.5, -0.5, 0.8, 0.6][:b]}
        found = sdv.grid_search(factor, params, y, param_chunk_size=chunk)
        assert found.effective_start_idx == b == sdv.infer_lookback(factor, params)
        assert sum(node.category == OpCategory.CROSS_SECTIONAL for node in _partition(factor).graph) == 5
        outputs = sdv.compute_grid(factor, params)
        assert outputs.shape == (b, t, n)
        # Reuse the grid operator on a direct batched leaf, with shared metadata.
        signal = sdv.compute_grid(sdv.ema(x, sdv.param("p")), {"p": params["p"]})
        reference = (sdv.cs_winsorize(signal).cs_winsorize(method="sigma")
                     .cs_demean(group).cs_neutralize(exposure).compute())
        reference = sdv.cs_scale(reference).compute() * torch.tensor(params["a"], device="cuda")[:, None, None]
        torch.testing.assert_close(outputs, reference, atol=1e-7, rtol=1e-5, equal_nan=True)
    for kernel in cross_triton.KERNELS:
        variants = 2 if kernel.__name__ == "_cs_scale_kernel" else 1
        compiled = [b for cache, *_ in kernel.device_caches.values() for b in cache.values()]
        assert len(compiled) == variants and all(binary.n_spills == 0 for binary in compiled)
        assert calls.count(kernel.__name__) == variants


def test_validation_and_equal_missing():
    x = torch.ones((5, 7), device="cuda")
    other = x.clone()
    x[0, 0], other[0, 1], other[0, 0] = torch.inf, -torch.inf, torch.nan
    expected = x.clone()
    expected[0, 0] = torch.nan
    torch.testing.assert_close(sdv.combine_factors([x, other], method="equal"), expected, equal_nan=True)
    for bad in (0, -1, True, 0.5):
        with pytest.raises((TypeError, ValueError)):
            sdv.combine_factors([x], method="equal", lag=bad)
    for bad in ([], [x[None]], [x, x[:, :3]]):
        with pytest.raises((TypeError, ValueError)):
            sdv.combine_factors(bad, method="equal")
    for bad in (True, 0.0, float("inf"), float("nan")):
        with pytest.raises((TypeError, ValueError)):
            sdv.cs_winsorize(x, n=bad)
    for bad in (True, float("nan"), float("inf")):
        with pytest.raises((TypeError, ValueError)):
            sdv.cs_scale(x, bad)
    with pytest.raises(ValueError):
        sdv.cs_winsorize(x, "unknown")
    with pytest.raises((TypeError, ValueError)):
        sdv.cs_neutralize(x, x[..., None], add_intercept=1)
    with pytest.raises(ValueError):
        sdv.cs_neutralize(x, x[:4, ..., None]).compute()
    with pytest.raises(ValueError):
        sdv.cs_demean(x, torch.zeros_like(x, dtype=torch.int32, device="cpu")).compute()
    with pytest.raises(ValueError):
        sdv.cs_ic(x, x, "kendall")
    with pytest.raises(ValueError):
        sdv.grid_search(sdv.cs_scale(x, sdv.param("a")), {"a": [np.inf]}, x)


def test_collinear_factors_max_icir_and_constant_ic_zero_variance():
    x = torch.arange(1, 25, dtype=torch.float32, device="cuda").reshape(6, 4)
    factors = [x, 2 * x]
    constant_ic = x.clone()
    options = dict(win=3, lag=1, min_periods=3)
    icir = sdv.combine_factors(factors, constant_ic, method="icir", **options)
    assert icir.isnan().all()
    for method in ("ic", "max_icir"):
        constant = sdv.combine_factors(factors, constant_ic, method=method, **options)
        assert constant[:3].isnan().all()
        torch.testing.assert_close(constant[3:], 1.5 * x[3:])
    variable_ic = torch.stack([x[0], x[1].roll(1), x[2], x[3].roll(2), x[4], x[5]])
    collinear = sdv.combine_factors(factors, variable_ic, method="max_icir", shrinkage=0, **options)
    reference = np_combine(torch.stack(factors).cpu().numpy(), variable_ic.cpu().numpy(),
                           method="max_icir", shrinkage=0, **options)
    assert collinear[3:].isfinite().any()
    assert_panel(collinear, reference)
