"""Register-pressure regressions from the v1.7 factor zoo audit."""

import gc
import weakref

import pytest
import torch
from triton.runtime.jit import JITFunction

import sandevistan as sdv
from benchmarks.stress import alpha158, alpha191


def test_alpha158_fold_releases_input_panels_without_cyclic_collection():
    def build():
        close, volume = torch.ones(2, 2), torch.ones(2, 2)
        alpha158.FACTORS["CORR60"]({"close": close, "volume": volume})
        return weakref.ref(close), weakref.ref(volume)

    enabled = gc.isenabled()
    gc.disable()
    try:
        close, volume = build()
        assert close() is None and volume() is None
    finally:
        if enabled:
            gc.enable()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("family, name", [
    (alpha158, "STD60"),
    (alpha158, "RSQR60"),
    (alpha158, "CORR60"),
    (alpha158, "CORD60"),
    (alpha191, "alpha_127"),
], ids=["std", "rsqr", "corr", "cord", "alpha127"])
def test_fp64_factor_pointwise_kernels_do_not_spill(monkeypatch, family, name):
    generator = torch.Generator(device="cuda").manual_seed(1700)
    panel = {"close": 100 + torch.rand((256, 64), device="cuda", generator=generator),
             "volume": 10000 * torch.rand((256, 64), device="cuda", generator=generator)}
    original_run = JITFunction.run
    pointwise_binaries = set()

    def record(kernel, *args, grid, warmup, **kwargs):
        binary = original_run(kernel, *args, grid=grid, warmup=warmup, **kwargs)
        if not warmup and binary is not None and binary.name.startswith("pointwise_kernel_"):
            pointwise_binaries.add(binary)
        return binary

    monkeypatch.setattr(JITFunction, "run", record)
    sdv.compute(family.FACTORS[name](panel), config=sdv.CompileConfig(compute_dtype="float64"))
    torch.cuda.synchronize()

    assert pointwise_binaries
    assert not {binary.name: binary.n_spills for binary in pointwise_binaries if binary.n_spills}
