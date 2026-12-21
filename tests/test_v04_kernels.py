import pytest
import torch
import triton

import sandevistan as sdv
from sandevistan import ops_torch

from test_correctness import assert_close


cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


@pytest.mark.parametrize("width", [1, 127, 129, 1000, 4096])
@pytest.mark.parametrize("window", [5, 20, 60, 250])
@cuda_only
def test_rolling_windows_match_reference(width, window):
    gen = torch.Generator(device="cuda").manual_seed(width + window)
    x = torch.randn((window + 32, width), device="cuda", generator=gen)
    x[:, 0] = 1e6 + 0.1
    x[0, 0] = torch.nan
    if width > 1:
        x[:5, 1] = torch.nan
        x[window // 2, 1] = torch.nan
        x[1:7, -1] = torch.nan
    assert_close(sdv.rolling_mean(x, window).compute(), ops_torch.rolling_mean(x, window))
    for ddof in (0, 1):
        actual = sdv.rolling_std(x, window, ddof).compute()
        expected = ops_torch.rolling_std(x, window, ddof)
        assert_close(actual, expected)
        assert torch.equal(actual[window:, 0], torch.zeros_like(actual[window:, 0]))


@cuda_only
def test_rolling_recovers_small_values_after_large_jump_and_nan_gap():
    x = torch.empty((2600, 3), device="cuda")
    x[:753] = 1e5
    x[753:] = 0.01
    x[753:, 1] += torch.sin(torch.arange(1847, device="cuda") * 0.1) * 0.001
    x[:3, 0] = torch.nan
    x[400, 0] = torch.nan
    x[982:1010, 1] = torch.nan
    x[1410, 2] = torch.nan
    x[1450:1470, 2] = torch.nan
    window = 250

    mean = sdv.rolling_mean(x, window).compute()
    std = sdv.rolling_std(x, window).compute()
    assert_close(mean, ops_torch.rolling_mean(x.double(), window).float())
    assert_close(std, ops_torch.rolling_std(x.double(), window, 1).float())
    assert std[1249, 1].isnan()
    assert not std[1259, 1].isnan()
    assert torch.equal(std[1719:, 2], torch.zeros_like(std[1719:, 2]))


@cuda_only
def test_rolling_extreme_windows_and_infinities():
    x = torch.tensor(
        [[torch.inf], [-torch.inf], [0.25], [0.5], [torch.nan], [0.75], [1.5]], device="cuda",
    )
    for window in (1, 2, 8):
        assert_close(sdv.rolling_mean(x, window).compute(), ops_torch.rolling_mean(x, window))
        assert_close(sdv.rolling_std(x, window, 0).compute(), ops_torch.rolling_std(x, window, 0))


@cuda_only
def test_rolling_std_preserves_range_before_float32_output():
    amps = torch.tensor([1e-30, 1e20], device="cuda")
    signs = torch.tensor([[-1.0], [1.0], [-1.0], [1.0]], device="cuda")
    x = signs * amps
    actual = sdv.rolling_std(x, 3).compute()
    expected = ops_torch.rolling_std(x.double(), 3, 1).float()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=0, equal_nan=True)


@pytest.mark.parametrize("width", [1, 127, 1024, 1025, 4096, 8193])
@cuda_only
def test_cross_sectional_reducers_match_float64_reference(width):
    gen = torch.Generator(device="cuda").manual_seed(width)
    x = torch.randn((18, width), device="cuda", generator=gen)
    x[1, :] = torch.nan
    x[2, 1:] = torch.nan
    x[3, :] = 1e6 + 0.1
    x[4, :] += 1e6
    x[5:, ::7] = torch.nan

    assert_close(sdv.cs_demean(x).compute(), ops_torch.cs_demean(x.double()).float())
    actual = sdv.cs_zscore(x).compute()
    assert_close(actual, ops_torch.cs_zscore(x.double()).float())
    assert actual[1:4].isnan().all()
    assert not actual.isinf().any()


def test_plan_batches_only_matching_depth_and_operation():
    from sandevistan.partition import BatchedStandaloneStage, StandaloneStage, _partition

    x, y, z = (torch.empty((18, 129), device="meta") for _ in range(3))
    z1 = sdv.cs_zscore(x)
    z2 = sdv.cs_zscore(y)
    d1 = sdv.cs_demean(x)
    d2 = sdv.cs_demean(z)
    late = sdv.cs_zscore(z1)
    roots = [z1, d1, z2, d2, late, sdv.cs_zscore(x)]
    plan = _partition(roots)
    batches = [stage for stage in plan.stages if isinstance(stage, BatchedStandaloneStage)]
    assert {stage.op for stage in batches} == {"cs_demean", "cs_zscore"}
    assert all(len(stage.input_gids) == len(stage.output_gids) == 2 for stage in batches)
    assert any(isinstance(stage, StandaloneStage) and stage.op == "cs_zscore" for stage in plan.stages)
    plan_text = sdv.inspect_plan(roots)
    assert plan_text.count("BatchedStandaloneStage") == 2
    assert plan_text.count("batch_size=2") == 2
    assert plan.root_gids[0] == plan.root_gids[-1]


@cuda_only
def test_zero_copy_batch_matches_single_launches_on_side_stream(monkeypatch):
    from sandevistan import ops_triton

    x = torch.randn((32, 1025), device="cuda")
    y = torch.randn_like(x)
    xx, yy = sdv.abs(x) + 0.25, sdv.abs(y) - 0.5
    a, b = sdv.cs_zscore(xx), sdv.cs_zscore(yy)
    c, d = sdv.cs_demean(xx), sdv.cs_demean(yy)

    table_builder = ops_triton._pointer_table
    copies = []

    def spy(inputs, outputs):
        copies.append(len(inputs))
        return table_builder(inputs, outputs)

    def reject_stack(*args, **kwargs):
        raise AssertionError("batch must not stack panel tensors")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "stack", reject_stack)
        patch.setattr(ops_triton, "_pointer_table", spy)
        expected = [expr.compute() for expr in (a, b, c, d)]
        assert not copies
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            actual = sdv.compute([a, b, c, d, a])
        torch.cuda.current_stream().wait_stream(stream)
    assert copies == [2, 2]
    assert actual[0] is actual[-1]
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, equal_nan=True, rtol=0, atol=0)


@pytest.mark.parametrize("operator", ["rolling_mean", "rolling_std", "cs_demean", "cs_zscore"])
@cuda_only
def test_standalone_does_not_recompile_for_shape_alignment_or_hyperparameters(monkeypatch, operator):
    from sandevistan import ops_triton

    kernel = ops_triton._rolling_kernel if operator.startswith("rolling") else ops_triton._cross_section_kernel
    # Reset this JIT function's in-memory specializations so the hook observes the first launch.
    kernel.device_caches.clear()
    events = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda **event: events.append(event))
    for i, (t, n, w) in enumerate(((200, 129, 5), (202, 127, 20), (202, 129, 60), (220, 1025, 200))):
        storage = torch.rand(t * n + i, device="cuda")
        x = storage[i:].view(t, n)
        if operator == "rolling_std":
            expr = sdv.rolling_std(x, w, ddof=i % 2)
        elif operator == "rolling_mean":
            expr = sdv.rolling_mean(x, w)
        else:
            expr = getattr(sdv, operator)(x)
        assert expr.compute().shape == x.shape
    assert len(events) == 1


@cuda_only
def test_batch_reuses_the_kernel_across_sizes_and_widths(monkeypatch):
    from sandevistan import ops_triton

    ops_triton._cross_section_kernel.device_caches.clear()
    events = []
    monkeypatch.setattr(triton.knobs.runtime, "jit_cache_hook", lambda **event: events.append(event))

    for k, t, n in ((2, 9, 127), (5, 13, 1025), (3, 8, 4097)):
        inputs = torch.rand((k, t, n), device="cuda").unbind()
        outputs = sdv.compute([sdv.cs_zscore(x) for x in inputs])
        for x, output in zip(inputs, outputs):
            assert_close(output, ops_torch.cs_zscore(x))

    assert len(events) == 1
