import pytest
import torch

import sandevistan as sdv


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5, equal_nan=True)


def ref_ema(x, span, *, keep_double=False):
    alpha = 2.0 / (span + 1.0)
    state = torch.zeros_like(x[0], dtype=torch.float64)
    counts = torch.zeros_like(x[0], dtype=torch.int64)
    rows = []
    for row in x.double():
        valid = row.isfinite()
        warming = counts < span
        counts = counts + (valid & warming)
        seed = torch.where(counts == span, (state + row) / span, state + row)
        state = torch.where(valid, torch.where(warming, seed, (row - state) * alpha + state), state)
        rows.append(torch.where(counts >= span, state, torch.nan))
    result = torch.stack(rows)
    return result if keep_double else result.float()


def ref_macd(close, spans=(12, 26, 9)):
    fast, slow, signal = spans
    dif = ref_ema(close, fast, keep_double=True) - ref_ema(close, slow, keep_double=True)
    return (2 * (dif - ref_ema(dif, signal, keep_double=True))).float()


def macd(close, spans=(12, 26, 9)):
    fast, slow, signal = spans
    dif = sdv.ema(close, fast) - sdv.ema(close, slow)
    return 2 * (dif - sdv.ema(dif, signal))


def test_standard_macd():
    generator = torch.Generator(device="cuda").manual_seed(120269)
    close = torch.randn((2000, 4096), device="cuda", generator=generator) * 10 + 100
    assert_close(macd(close).compute(), ref_macd(close))


@pytest.mark.parametrize("width", [1, 127, 129, 1000])
def test_masked_widths(width):
    close = torch.rand((70, width), device="cuda")
    assert_close(sdv.compute(macd(close)), ref_macd(close))


def test_ema_nan_cases():
    generator = torch.Generator(device="cuda").manual_seed(50)
    close = torch.rand((100, 5), device="cuda", generator=generator)
    close[:, 0] = float("nan")
    close[:50, 1] = float("nan")
    close[torch.rand(100, device="cuda", generator=generator) < 0.1, 2] = float("nan")
    close[:-1, 3] = float("nan")
    close[60, 4] = float("nan")
    result = sdv.ema(close, 12).compute()
    assert_close(result, ref_ema(close, 12))
    assert_close(macd(close).compute(), ref_macd(close))


def test_multiple_inputs_and_coercion():
    open_, high, low, close = torch.rand((4, 55, 129), device="cuda")
    high = high.T.contiguous().T.double()
    assert not high.is_contiguous()
    opening = sdv.abs(open_)
    spread = high - sdv.abs(low)
    expr = sdv.where(close > opening, sdv.ema(spread, 10), -sdv.abs(close - opening))
    reference = torch.where(close > open_, ref_ema(high.float() - low, 10), -(close - open_).abs())
    assert_close(expr.compute(block_n=64), reference)
    assert sdv.inspect_code(expr).count("tl.load(") == 4


def test_elementwise_operators_and_broadcast():
    x = torch.tensor([[-4.0, -1.0, -0.0, 0.0, 1.0, 4.0, float("nan")]], device="cuda")
    a = sdv.abs(x)
    expr = (2 + a) + (2 - a) + (2 * a) + (2 / (a + 1)) / (a + 1)
    reference = (2 + x.abs()) + (2 - x.abs()) + (2 * x.abs()) + (2 / (x.abs() + 1)) / (x.abs() + 1)
    assert_close(expr.compute(), reference)
    assert_close((x + a).compute(), x + x.abs())
    assert_close((x - a).compute(), x - x.abs())
    assert_close((x * a).compute(), x * x.abs())
    assert_close((x / (a + 1)).compute(), x / (x.abs() + 1))
    assert_close(sdv.sign(x).compute(), x.sign().masked_fill(x.isnan(), float("nan")))
    assert_close(sdv.log(sdv.exp(x)).compute(), x)
    assert_close(sdv.sqrt(a).compute(), x.abs().sqrt())
    assert_close(sdv.maximum(x, -1).compute(), torch.maximum(x, x.new_tensor(-1)))
    assert_close(sdv.minimum(x, 1).compute(), torch.minimum(x, x.new_tensor(1)))
    assert_close(sdv.where(x, 1, 0).compute(), x.bool().float())
    assert_close(sdv.where(True, x, 3).compute(), x)
    for result, expected in ((a < 1, x.abs() < 1), (a <= 1, x.abs() <= 1), (a >= 1, x.abs() >= 1)):
        assert_close(result.compute(), expected.float())
    assert_close(sdv.where(a < 1, 10, 20).compute(), torch.where(x.abs() < 1, 10.0, 20.0))
    assert_close((1 / sdv.where(a < 1, -0.0, 0.0)).compute(), torch.where(x.abs() < 1, -float("inf"), float("inf")))


def test_launch_obeys_current_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        close = torch.rand((24, 17), device="cuda")
        result = macd(close).compute()
        expected = ref_macd(close)
    stream.synchronize()
    assert_close(result, expected)


def ref_rolling(x, window, correction=None):
    out = torch.full_like(x, float("nan"))
    for row in range(window - 1, x.shape[0]):
        sample = x[row - window + 1 : row + 1]
        out[row] = sample.mean(dim=0) if correction is None else sample.std(dim=0, correction=correction)
    return out


def ref_cross_section(x, op):
    out = torch.full_like(x, float("nan"))
    for source_row, target_row in zip(x, out):
        valid = ~source_row.isnan()
        sample = source_row[valid].double()
        if sample.numel() == 0:
            continue
        if op == "rank":
            # Python's sort breaks ties by the original column order.
            values = sample.tolist()
            order = sorted(range(len(values)), key=values.__getitem__)
            ranks = torch.empty_like(sample)
            ranks[order] = torch.arange(1, len(values) + 1, device=x.device, dtype=sample.dtype)
            target_row[valid] = (ranks / len(values)).float()
        elif op == "demean":
            target_row[valid] = (sample - sample.mean()).float()
        elif sample.numel() > 1 and sample.std() > 0:
            target_row[valid] = ((sample - sample.mean()) / sample.std()).float()
    return out


def branch_factor(close, params=(12, 26, 9, 20)):
    fast, slow, signal, window = params
    dif = sdv.ema(close, fast) - sdv.ema(close, slow)
    dea = sdv.ema(dif, signal)
    vol = sdv.rolling_std(dif, window)
    return sdv.cs_zscore((dif - dea) / (vol + 1e-6))


def ref_branch_factor(close, params=(12, 26, 9, 20)):
    fast, slow, signal, window = params
    dif = ref_ema(close, fast, keep_double=True) - ref_ema(close, slow, keep_double=True)
    dea = ref_ema(dif, signal, keep_double=True)
    vol = ref_rolling(dif.float(), window, correction=1)
    return ref_cross_section((dif - dea).float() / (vol + 1e-6), "zscore")


@pytest.mark.parametrize("width", [1, 127, 129, 1000])
def test_window_and_cross_section_operators(width):
    generator = torch.Generator(device="cuda").manual_seed(20)
    x = torch.randn((32, width), device="cuda", generator=generator)
    x[torch.rand(x.shape, device="cuda", generator=generator) < 0.15] = float("nan")
    x[0] = float("nan")
    x[1] = 0.1
    x[2:] = x[2:].round()  # Exercise stable ordering for ties.
    x[3, 1:] = float("nan")
    if width > 1:
        x[:, -1] = float("nan")

    expected_shift = torch.cat((torch.full_like(x[:3], float("nan")), x[:-3]))
    assert_close(sdv.shift(x, 3).compute(), expected_shift)
    assert_close(sdv.delay(x, 3).compute(), expected_shift)
    assert_close(sdv.rolling_mean(x, 5).compute(), ref_rolling(x, 5))
    for ddof in (0, 1, 3):
        assert_close(sdv.rolling_std(x, 5, ddof).compute(), ref_rolling(x, 5, correction=ddof))

    assert_close(sdv.cs_demean(x).compute(), ref_cross_section(x, "demean"))
    zscore = sdv.cs_zscore(x).compute()
    assert_close(zscore, ref_cross_section(x, "zscore"))
    assert zscore[1].isnan().all()
    assert not zscore.isinf().any()
    assert_close(sdv.cs_rank(x).compute(), ref_cross_section(x, "rank"))


def test_window_identity_and_oversize():
    x = torch.tensor([[2.0, -1.0], [3.0, float("nan")]], device="cuda")
    assert sdv.shift(x, 0).compute() is x
    assert sdv.rolling_mean(x, 1).compute() is x
    assert_close(sdv.rolling_std(x, 1, 0).compute(), ref_rolling(x, 1, correction=0))
    for expr in (sdv.shift(x, 2), sdv.shift(x, 3), sdv.rolling_mean(x, 3), sdv.rolling_std(x, 3)):
        out = expr.compute()
        assert_close(out, torch.full_like(x, float("nan")))


def test_rank_breaks_ties_by_column_and_keeps_nan_out_of_ranks():
    x = torch.tensor([[float("nan"), 2.0, 1.0, 2.0, float("inf"), float("-inf")]], device="cuda")
    expected = torch.tensor([[float("nan"), 0.6, 0.4, 0.8, 1.0, 0.2]], device="cuda")
    assert_close(sdv.cs_rank(x).compute(), expected)


def test_mixed_factor_chains():
    generator = torch.Generator(device="cuda").manual_seed(12)
    close = torch.randn((64, 129), device="cuda", generator=generator)
    close[:9, 0] = float("nan")
    close[18:25, 1] = float("nan")
    close[:, -1] = float("nan")
    dif = sdv.ema(close, 12) - sdv.ema(close, 26)
    expected_dif = ref_ema(close, 12) - ref_ema(close, 26)

    chain = sdv.cs_zscore(sdv.rolling_std(dif, 20))
    expected_chain = ref_cross_section(ref_rolling(expected_dif, 20, correction=1), "zscore")
    assert_close(chain.compute(), expected_chain)
    assert_close(branch_factor(close).compute(), ref_branch_factor(close))

    three_stage = sdv.ema(sdv.cs_zscore(dif), 5)
    expected_three_stage = ref_ema(ref_cross_section(expected_dif, "zscore"), 5)
    assert_close(three_stage.compute(), expected_three_stage)


def test_const_only_branches_use_the_input_panel_shape():
    x = torch.arange(20, device="cuda", dtype=torch.float32).reshape(5, 4)
    assert_close((sdv.shift(x, 1) + sdv.abs(-3)).compute(), sdv.shift(x + 3, 1).compute())
    literal = sdv.rolling_mean(3, 2)
    assert_close((sdv.abs(x) + literal).compute(), x + sdv.rolling_mean(torch.full_like(x, 3), 2).compute())
