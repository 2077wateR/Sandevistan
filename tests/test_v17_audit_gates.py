from types import SimpleNamespace

from benchmarks.stress import run_factor_zoo
from benchmarks.stress.strategies_grid import STRATEGIES


def test_factor_zoo_rejects_spills_from_any_launched_kernel():
    kernels = [SimpleNamespace(name="pointwise_kernel_x", n_spills=8),
               SimpleNamespace(name="pointwise_kernel_x", n_spills=2),
               SimpleNamespace(name="rank_kernel_y", n_spills=0)]
    result = run_factor_zoo._check_spills({"pass": True}, kernels)

    assert result["pass"] is False
    assert result["n_spills"] == 8
    assert result["spill_kernels"] == {"pointwise_kernel_x": 8}
    assert run_factor_zoo._check_spills({"pass": True}, kernels[-1:])["pass"] is True


def test_full_endurance_caps_5m_macd_worker_batch():
    macd = next(strategy for strategy in STRATEGIES if strategy.key == "S15a")

    assert macd.size == 512
    assert macd.micro_batch_size == 14
