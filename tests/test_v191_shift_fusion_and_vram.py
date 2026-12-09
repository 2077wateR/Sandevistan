"""GPU memory, shift lowering, and factor fallback regressions."""

import pytest
import torch

from benchmarks import bench_dual_gpu_matrix as matrix
from sandevistan import cluster


@pytest.mark.parametrize(("version", "key"), [
    ("2.8.0+cu128", "PYTORCH_CUDA_ALLOC_CONF"),
    ("2.9.1", "PYTORCH_CUDA_ALLOC_CONF"),
    ("2.10.0a0", "PYTORCH_ALLOC_CONF"),
    ("3.0.0", "PYTORCH_ALLOC_CONF"),
])
def test_ray_worker_allocator_config(monkeypatch, version, key):
    for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(torch, "__version__", version)
    assert cluster._worker_runtime_env() == {"env_vars": {key: "expandable_segments:True"}}

    monkeypatch.setenv(key, "expandable_segments:False")
    assert cluster._worker_runtime_env() == {"env_vars": {key: "expandable_segments:False"}}
    assert cluster._allocator_conf() == "expandable_segments:False"


def test_dual_matrix_report_includes_compute_speedup(tmp_path):
    stats = {
        "seconds": 4.0, "compute_sec_max": 1.5, "peak_physical_vram_mib": 100,
        "speedup_vs_single_e2e": 0.75, "speedup_vs_single_compute": 2.0, "pass": True,
    }
    payload = {"tests": {"G5": {"S15b": {"shape": [3, 4], "runs": {"fp64": stats}}}}}
    report = matrix._render_markdown(payload)
    assert "| 1vN E2E | 1vN Compute |" in report
    assert "| 0.75× | 2.00× |" in report
    path = tmp_path / "result.json"
    matrix.write_json(path, payload)
    output = tmp_path / "compare.md"
    assert matrix._compare_summaries([path], output) == 0
    assert "4.00s / 1.50s / 100M / 0.75×|2.00×" in output.read_text().replace(r"\|", "|")


def test_single_factor_memory_audit_separates_graph_capacity_from_runtime():
    audit = matrix._factor_memory_audit(
        {"lag": lambda data: matrix.sdv.shift(data["close"], 2)},
        {"inputs": {"close": None}}, (256, 4096), cuda_bytes=8 * matrix.MIB,
    )
    assert audit["peak_factor"] == "lag"
    assert audit["graph_exceeds_device"]
    assert "single-factor graph exceeds" in matrix._render_markdown({
        "tests": {"M3": {"example": {"memory_audit": audit, "error": "OOM"}}},
    })
