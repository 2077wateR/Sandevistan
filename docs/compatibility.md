# PyTorch 与 Triton · PyTorch and Triton

[中文首页](../README_ZH.md) · [English home](../README.md) · [GPU grids](remote-grid.md)

## 原生 Windows x64 预览版 · Native Windows x64 preview

[安装与自检](windows.md)使用 64 位 Python 3.12、CUDA 版 PyTorch 2.11.0 和 `triton-windows==3.6.0.post26`。Windows 依赖限定为 `torch>=2.10,<2.12`、`triton-windows>=3.6.0.post26,<3.7`。两个平台导入的模块都叫 `triton`，分别使用独立环境。下表适用于 Linux。

Follow the [Windows setup](windows.md#english) to install CUDA PyTorch before installing the project. The [Windows Triton port](https://github.com/triton-lang/triton-windows) provides the `triton` module on this platform. The wider version matrix below is specific to Linux.

## 如何选择版本

无需安装最新版 PyTorch。已有可用的 CUDA 版 PyTorch 时，优先保留它指定的 Triton。新环境建议从 PyTorch 2.10 或 2.11 开始。Linux x86-64 的安装依赖限定为 `torch>=2.8,<2.16` 和 `triton>=3.4,<3.10`。这两个范围覆盖多组配套版本，不能据此任意混搭。

| PyTorch | 同一行对应的 Triton · Matching Triton | 截面排序 · Ranking |
| --- | --- | --- |
| 2.8.0 | 3.4.0 | 分块回退 · Experimental fallback |
| 2.9.0 / 2.9.1 | 3.5.0 / 3.5.1 | 分块回退 · Experimental fallback |
| 2.10.0 / 2.11.0 | 3.6.0 | Gluon |
| 2.12.0 / 2.12.1 | 3.7.0 / 3.7.1 | Gluon |
| 2.13.0 | 3.7.1 | Gluon |
| 2.14.0 / 2.14.1 | 3.8.0 | Gluon |
| 2.15.0 | 3.9.0 | Gluon |

在已装好匹配显卡驱动的 Linux 机器上，从仓库根目录安装。例如使用 Python 3.12 和 PyTorch 2.11.0。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install "torch==2.11.0" ".[io]"
python -m pip check
python -c 'import torch, triton, sandevistan; print(torch.__version__, triton.__version__, torch.cuda.get_device_name())'
```

已有 CUDA 版 PyTorch 时，使用 `python -m pip install ".[io]"` 即可。仅 Ray 分布式模式需要 `.[cluster]`。使用 [RemoteGPU](remote-grid.md) 时这些依赖仅安装在本机。

- 2.8 和 2.9 的本机宽截面排序使用分块回退。实际耗时和显存占用与 Gluon 路径不同。请先用有代表性的行情验证吞吐。
- 2.12 及以上的配套 Triton 改变了线程块同步接口。按实际能力选择同步函数和排序路径。部分版本还需要针对滚动运算调整线程块大小。
- Triton 3.9 编译部分 Gluon 扫描运算后，退出时可能打印 `nanobind: leaked` 警告。独立的 Gluon 编译例子也能触发该提示。请单独检查进程退出码和测试结果。
- 2.6 和 2.7 不在兼容范围内。较旧组合在数值校验或大内核编译阶段未通过完整验证。
- 本机验证环境为 Linux x86-64、Python 3.12 和一张 RTX 4060 Laptop GPU。跨机器使用前请核对目标驱动、GPU 架构和远端运行条件。

## Choosing a build

Keep a working CUDA-enabled PyTorch installation and its matching Triton whenever possible. For a new environment, start with PyTorch 2.10 or 2.11. The table pairs specific Linux x86-64 builds. Allow the package resolver to honor PyTorch's Triton pin. Python 3.12 is the common test environment. The CUDA build of PyTorch must match a driver capable of running it.

Use the commands above from the repository root. Omit the explicit torch pin if PyTorch is already installed. The `cluster` extra is for Ray. The [SSH grid](remote-grid.md) needs these Python dependencies on the controller only.

PyTorch 2.8 and 2.9 use a bounded experimental fallback for wide ranking on the controller. It can take longer and has a different workspace cost. More recent Triton versions use the available Gluon synchronization API and version-specific launch settings. PyTorch 2.6 and 2.7 remain outside the supported range. The test machine uses one RTX 4060 Laptop GPU. Validate your driver and target GPU before relying on a different hardware combination.

Triton 3.9 can emit a `nanobind: leaked` diagnostic at process exit after compiling Gluon scans. A standalone Gluon compilation also reproduced this diagnostic. Check the exit code and numerical results separately.

## 复现验证 · Reproduce the checks

在 GitHub 的 [验证分支](https://github.com/2077wateR/Sandevistan/tree/codex/remote-grid-validation/tests) 查看回归测试、随机表达式校验和跨版本数值对照脚本。每组 PyTorch 和 Triton 请使用独立环境。

See the [validation branch](https://github.com/2077wateR/Sandevistan/tree/codex/remote-grid-validation/tests) for the regression suite, seeded differential tests and cross-version comparisons. Use a separate environment for each PyTorch and Triton pair.
