# GPU 回归与数值对照 · CUDA validation

此分支在 [主分支](https://github.com/2077wateR/Sandevistan) 的运行代码上增加验证材料。请使用 Git 克隆本分支。安装包和源码分发包只包含运行代码和公开文档。

Clone the validation branch with Git. Start with an isolated Python 3.12 environment on Linux x86-64, a compatible NVIDIA driver, the system C compiler and a CUDA GPU with compute capability 8.0 or newer. See the [build matrix](../docs/compatibility.md) for the matching PyTorch and Triton versions.

```bash
git clone --branch codex/remote-grid-validation --single-branch https://github.com/2077wateR/Sandevistan.git
cd Sandevistan
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.11.0" ".[io,cluster,test]" TA-Lib
python -m pip check
unset RAY_ADDRESS
RAY_USAGE_STATS_ENABLED=0 python -m pytest tests -q -rs
python -m benchmarks.stress.fuzz_ast --seed 261212 --cases 500
```

The suite runs local GPU jobs, including Ray. Two tests require two physical CUDA devices. The worker tests in [test_remote_grid.py](test_remote_grid.py) substitute a local shell for SSH, compile the worker locally and execute CUDA code in a separate process on the same GPU. They require no login, listening port or market files. Check [the remote grid guide](../docs/remote-grid.md) before using another host.

## 版本间数值对照 · Fixed-input comparisons

先在基准环境生成 24 组结果，再切换至另一个安装了相同代码的环境，在同一 GPU 上运行下面的对照。比较脚本同时检查数组的键、形状、类型和非有限值位置。

Generate the baseline once in the 2.11.0 environment. Run each subsequent comparison on the same GPU in its own environment. The scripts exercise the installed package. Keep all generated files under the ignored `artifacts` directory.

```bash
python tests/compat/matrix.py artifacts/compat/reference
# Activate the candidate environment with this project installed.
python tests/compat/matrix.py artifacts/compat/candidate artifacts/compat/reference.npz
python tests/compat/compare.py artifacts/compat/candidate.npz --reference artifacts/compat/reference.npz
python tests/compat/rank_reference.py
```

For PyTorch 2.8 or 2.9, append `--allow-grid-roundoff` to the `compare.py` command to permit absolute errors up to `1e-12` only in annual volatility, Sharpe and mean turnover. Other fields retain byte-for-byte comparison. The independent ranking script checks pandas reference results at widths around algorithm boundaries.

在不同 GPU 或不同驱动上，逐字节对照结果可能受浮点运算顺序影响。单机测试没有测量跨机器传输开销或双卡加速比。
