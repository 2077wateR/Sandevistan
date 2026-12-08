import ast
import re

import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan.codegen import _KERNEL_CACHE
from sandevistan.partition import FusedStage, StandaloneStage, _partition

from test_correctness import assert_close, ref_ema


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


@cuda_only
def test_batch_containers_duplicate_roots_and_reused_intermediates():
    close = torch.linspace(-2, 3, 60, device="cuda").reshape(12, 5)
    shared = sdv.ema(close, 5)
    downstream = sdv.shift(shared, 1) + shared
    ref_shared = ref_ema(close, 5)
    ref_downstream = torch.cat((torch.full_like(close[:1], torch.nan), ref_shared[:-1])) + ref_shared

    assert isinstance(sdv.compute(shared), torch.Tensor)
    assert_close(sdv.compute(shared, 32), ref_shared)
    assert_close(sdv.compute(expr=shared, block_n=32), ref_shared)
    assert sdv.inspect_code(expr=shared) == sdv.inspect_code(shared)
    assert sdv.inspect_plan(expr=shared) == sdv.inspect_plan(shared)
    for container in ([shared, downstream], (shared, downstream)):
        out = sdv.compute(container, config=sdv.CompileConfig(max_stage_outputs=1))
        assert type(out) is type(container)
        assert_close(out[0], ref_shared)
        assert_close(out[1], ref_downstream)

    result = sdv.compute({"down": downstream, "first": shared, "again": sdv.ema(close, 5)})
    assert type(result) is dict and list(result) == ["down", "first", "again"]
    assert result["first"] is result["again"]
    assert_close(result["down"], ref_downstream)
    assert_close(result["first"], ref_shared)
    duplicated = sdv.compute([shared, shared])
    assert duplicated[0] is duplicated[1]
    assert_close(sdv.compute({"raw": sdv.shift(close, 0), "literal": sdv.shift(2, 0)})["literal"], torch.full_like(close, 2))


@pytest.mark.parametrize("entry", [sdv.compute, sdv.inspect_plan, sdv.inspect_code])
@pytest.mark.parametrize("empty", [[], (), {}])
def test_empty_batches_raise(entry, empty):
    with pytest.raises(ValueError, match="^exprs must not be empty$"):
        entry(empty)


@pytest.mark.parametrize("bad", [42, "expr", [None], {"bad": 1}, {42: None}])
def test_invalid_batch_entries_raise(bad):
    with pytest.raises(TypeError):
        sdv.inspect_plan(bad)


@pytest.mark.parametrize("kwargs", [
    {"block_n": 32.0},
    {"block_n": 8},
    {"pointwise_block": 48},
    {"max_stateful_ops": 0},
    {"max_fused_nodes": -1},
    {"max_stage_outputs": False},
])
def test_compile_config_validation(kwargs):
    with pytest.raises((ValueError, TypeError)):
        sdv.CompileConfig(**kwargs)


def test_global_cse_across_distinct_roots():
    close = torch.empty((30, 129))
    batch = {
        str(i): sdv.ema(close, 12) / (sdv.rolling_std(close, 20) + i)
        for i in range(1, 6)
    }
    plan = _partition(batch)
    assert len(set(plan.root_gids)) == 5
    assert sum(isinstance(stage, StandaloneStage) and stage.op == "rolling_std" for stage in plan.stages) == 1
    source = sdv.inspect_code(batch)
    assert len(re.findall(r"^    s_\d+ = tl.full", source, re.MULTILINE)) == 1
    assert "FusedStage[pointwise]" in sdv.inspect_plan(batch)
    assert "FusedStage[stateful]" in sdv.inspect_plan(batch)


@cuda_only
def test_ema_budget_and_reference_agreement():
    close = torch.randn((25, 127), device="cuda", generator=torch.Generator(device="cuda").manual_seed(123))
    spans = tuple(range(2, 22))
    roots = [sdv.ema(close, span) for span in spans]
    constrained = sdv.CompileConfig(max_stateful_ops=6)
    stages = _partition(roots, constrained).stages
    assert len(stages) >= 4
    assert all(isinstance(stage, FusedStage) and stage.stateful_count <= 6 for stage in stages)
    wide = sdv.CompileConfig(max_stateful_ops=20, max_stage_outputs=20)
    narrow_outputs = sdv.compute(roots, config=constrained)
    wide_outputs = sdv.compute(roots, config=wide)
    for span, narrow, joined in zip(spans, narrow_outputs, wide_outputs):
        torch.testing.assert_close(narrow, joined, rtol=0, atol=0, equal_nan=True)
        assert_close(narrow, ref_ema(close, span))
    for stage in stages:
        assert all(binary.n_spills == 0 for binary in _KERNEL_CACHE[stage.lowered.struct_hash].binaries)


@cuda_only
def test_node_and_output_budgets_enforce_topology():
    close = torch.randn((21, 65), device="cuda")
    base = sdv.abs(close)
    low, high = base - 1, base + 2
    shared = low * high
    final = sdv.shift(shared, 1) + low + high
    roots = (base, low, high, final, low)
    config = sdv.CompileConfig(max_fused_nodes=2, max_stage_outputs=1)
    plan = _partition(roots, config)
    assert all(
        len(stage.node_gids) <= 2 and len(stage.output_gids) <= 1
        for stage in plan.stages
        if isinstance(stage, FusedStage)
    )
    available = set(plan.inputs)
    for stage in plan.stages:
        assert set(stage.input_gids) <= available
        available.update(stage.output_gids)
    assert set(plan.root_gids) <= available
    out = sdv.compute(roots, config=config)
    expected = sdv.compute(roots)
    assert out[1] is out[4]
    for actual, value in zip(out, expected):
        assert_close(actual, value)


@cuda_only
def test_pointwise_reuses_binary_across_shapes_alignment_and_literals(monkeypatch):
    sdv.clear_cache()
    events = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda **event: events.append(event))
    pointwise = sdv.CompileConfig(pointwise_block=256)

    def build(t, n, epsilon, offset):
        storage = torch.rand((3, t * n + 1), device="cuda")
        high, low, close = (row[offset : offset + t * n].view(t, n) for row in storage)
        expr = (sdv.shift(high, 0) - low) / (close + sdv.shift(epsilon, 0))
        return expr, (high - low) / (close + epsilon)

    first, reference_first = build(8, 128, 0.5, 0)
    second, reference_second = build(15, 129, 1.5, 1)
    source = sdv.inspect_code(first, config=pointwise)
    assert source == sdv.inspect_code(second, config=pointwise)
    assert "pointwise_kernel_" in source and "for t in range" not in source
    assert "total: tl.int64" in source
    assert_close(sdv.compute(first, block_n=0, config=pointwise), reference_first)
    assert_close(sdv.compute(second, config=pointwise), reference_second)
    assert len(events) == 1
    (compiled,) = _KERNEL_CACHE.values()
    assert compiled.compile_count == 1

    mixed = sdv.ema(first, 5) + sdv.shift(first, 1)
    assert "pointwise_kernel_" in sdv.inspect_code(mixed)
    pure_kernel = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef))
    assert not any(isinstance(node, ast.For) for node in ast.walk(pure_kernel))
    sdv.clear_cache()


@cuda_only
def test_deep_graph_avoids_recursion():
    close = torch.zeros((4, 17), device="cuda")
    expr = sdv.shift(close, 0)
    for _ in range(2500):
        expr = expr + 0.001
    plan = _partition(expr)
    assert sum(len(stage.node_gids) for stage in plan.stages) == 2500
    assert sdv.inspect_plan(expr).count("FusedStage[pointwise]") == len(plan.stages)
    assert_close(expr.compute(), close + 2.5)
