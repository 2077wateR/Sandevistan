# Sandevistan 1.7.0-preview.1

[中文](#安装) · [English](#installation) · [GitHub Releases](https://github.com/2077wateR/Sandevistan/releases/tag/v1.7.0-preview.1)

## 安装

两个在线安装包都包含 Python wheel、编译好的 Studio 页面和本机 GPU 验证脚本。首次安装会从 PyTorch 和 PyPI 下载数 GB 依赖。每个系统请分别解压到可写的新目录，保留目录结构。安装器使用项目内的 `.venv`，无需全局安装 Node.js、npm 或 Ray。

- 准备 64 位 CPython 3.12、支持 CUDA 12.8 版 PyTorch 的 NVIDIA 驱动，以及至少 15 GB 可用空间。运行 `nvidia-smi` 核对显卡与驱动。
- Linux x86-64 使用 Triton 3.6.0，建议用计算能力 8.0 及以上的显卡并安装 C 编译器、Python 头文件和 venv 支持。Windows x64 使用 triton-windows 3.6.0.post26。RTX 20 系列的 SM 7.5 在 Windows 上属于实验支持。
- 两个安装包都使用 PyTorch 2.11.0+cu128。安装器默认在 GPU 0 上计算 EMA 和 IC，与 NumPy 对比。仅安装依赖时可在安装命令后加 `--no-check`。这会跳过 GPU 自检。

### Windows x64

将 ZIP 完整解压到短路径。在含有 `install-windows.cmd` 的目录打开 PowerShell，依次运行以下两条命令。无需 WSL。

```powershell
.\install-windows.cmd
.\studio\start.cmd
```

### Linux x86-64

完整解压 tar.gz，在含有 `install-linux.sh` 的目录运行以下命令。

```bash
./install-linux.sh
./studio/start.sh
```

### 在 Studio 中使用多卡

1. 打开 [本机工作台](http://127.0.0.1:8796/)。保留启动窗口，结束时按 Ctrl+C。后续启动只需运行对应的 `start` 脚本。
2. 在「计算资源」中选择「多卡并行」，勾选本机 GPU 0 和 GPU 1。若只使用一张卡，保留「单卡」即可。
3. 在「策略工作台」选择模拟市场和默认的 12 组参数。点击「运行回测」，检查每张卡分到 6 份任务，再点击「确认运行」。报告中可查看各卡完成数和耗时。任务太少时部分卡会待命，小任务可能单卡更快。
4. 要独立验证双卡，可在同一目录执行下方的命令。只会使用本机合成数据。完整市场数据各占一份显存，显存容量不相加。显卡编号以 PyTorch 的可见顺序为准。

```powershell
.\.venv\Scripts\python.exe -I -m sandevistan.check --devices 0 1
.\.venv\Scripts\python.exe -I tools\validate_nodes.py --devices 0 1 --output nodes.json
```

```bash
.venv/bin/python -I -m sandevistan.check --devices 0 1
.venv/bin/python -I tools/validate_nodes.py --devices 0 1 --output nodes.json
```

请从发布页下载 `SHA256SUMS`，核对所选文件的 SHA-256。Windows 使用 `Get-FileHash .\Sandevistan-1.7.0-preview.1-Windows-x64.zip`。Linux 使用 `sha256sum Sandevistan-1.7.0-preview.1-Linux-x86_64.tar.gz`。

## Installation

Both online installers include the same Python wheel, prebuilt Studio UI and GPU checks. Each installs CUDA PyTorch 2.11.0+cu128 and dependencies into a private `.venv`. The initial download is several GB. Use 64-bit CPython 3.12, an NVIDIA driver compatible with this CUDA build and a fresh writable folder with 15 GB of free space. Check the selected archive against `SHA256SUMS` before extracting it.

On Windows x64, run `.\install-windows.cmd` and then `.\studio\start.cmd` in PowerShell. This uses native Windows and triton-windows 3.6.0.post26. SM 7.5 support is experimental. On Linux x86-64, install a C compiler, Python headers and venv support, then run `./install-linux.sh` and `./studio/start.sh`. Linux uses Triton 3.6.0 and targets SM 8.0 or newer. The installers check GPU 0 by default. Pass `--no-check` only to skip that check.

Open [Studio](http://127.0.0.1:8796/). Select **计算资源 → 多卡并行** and choose both GPUs. Check the assignment on the confirmation screen before running a grid. The commands above check two visible devices using synthetic data. Local multi-GPU grids need neither Ray nor SSH. Small grids can be faster on one GPU. See the [Studio guide](studio/README.md), [Windows notes](docs/windows.md) and [GPU grid guide](docs/remote-grid.md).
