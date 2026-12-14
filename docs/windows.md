# 原生 Windows x64 预览版

[中文首页](../README_ZH.md) · [English overview](#english) · [版本配对](compatibility.md) · [多卡与远端](remote-grid.md)

本版让 Windows 直接运行 Python、Triton 编译器、Studio 和 CUDA 节点程序，无需 WSL。Linux 继续使用原有的 PyTorch 和 Triton 配对。

已在 Windows 10、Python 3.12.7 和 RTX 2080 Ti 上完成安装自检及 Studio 的 12 组参数、两个时段回测。用同一份 CSV 在 Windows 和 Linux 上计算多空与 Top K，37,776 个输出数值逐项相同。

Windows RTX 2080 Ti 与 Linux RTX 4060 分别担任控制端。每个方向运行 52 组参数，覆盖 EMA、MACD、横截面排名、双精度幂运算、5718 列行情、在线 IC 和 Top K。两张卡各完成 52 组，与单卡对照的最大绝对差约为 2.84 × 10⁻¹⁴。跨机测试使用临时远程桌面共享目录传递原生协议数据。另在 Windows 回环地址验证了 OpenSSH 客户端、PowerShell 节点及 Studio 的 Windows 项目路径。正式部署使用 SSH。

补充验证使用 Linux RTX 4060 Laptop 和同一台 Windows 10 主机上的两张 RTX 2080 Ti。三张卡各完成 128 组 MACD 参数，384 组汇总与单卡一致。Studio 12 组量价回测各卡完成 4 组，最大绝对误差 2.23 × 10⁻¹⁶ 以内。测试使用合成行情，Linux OpenSSH 客户端通过临时 RDP 传输通道连接 Windows 测试进程。该主机未安装 sshd，这组测试没有测量直连 OpenSSH 服务的速度。

## 从 Windows 压缩包开始

1. 准备 Windows x64、64 位 CPython 3.12、可运行 CUDA 12.8 版 PyTorch 的 NVIDIA 驱动，推荐计算能力至少 8.0 的 GPU。可用 `nvidia-smi` 检查驱动和显卡。如导入 DLL 失败，请检查 [Microsoft Visual C++ x64 运行库](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)。
2. 将整个 ZIP 解压到当前账户可写的新目录，例如 `D:\Sandevistan`。避免过长的路径。保留原有 Linux 工作目录及虚拟环境，两个系统分别安装。
3. 在含有 `install-windows.cmd` 的目录打开 PowerShell。普通包运行下列两条命令，首次安装需联网下载数 GB 依赖。**离线包将第一条改为 `.\install-offline.cmd`**，保留同级的 `wheelhouse` 目录。两者都在本目录的 `.venv` 中安装指定依赖，已有同名 Windows 环境时会更新其中的依赖。

```powershell
.\install-windows.cmd
.\studio\start.cmd
```

安装器默认在 GPU 0 上实算 EMA 和 IC，校验结果后输出 `PASS`。启动后打开 [本机工作台](http://127.0.0.1:8796/)，用 Ctrl+C 结束服务。端口被占用时可执行 `.\studio\start.cmd --port 8800`。压缩包已包含构建好的页面，日常启动无需 Node.js。Git 源码首次启动 Studio 时需 Node.js 24 和 npm 构建前端。

离线包约 2.88 GB，建议为下载、解压、安装和首次编译合计预留至少 15 GB 空间。包内包含 Windows x64 版运行依赖，仍需预装 64 位 CPython 3.12、显卡驱动及系统运行库。可选 Ray 和本地助手模型单独安装。如果解压工具无法处理大文件，可用 Python 解压。

```powershell
py -3.12 -m zipfile -e .\Sandevistan-Windows-x64-offline.zip D:\SDV
cd D:\SDV\Sandevistan-Windows-x64-offline
.\install-offline.cmd
.\studio\start.cmd
```

仅需安装或暂时没有可用显卡时可执行 `.\install-windows.cmd --no-check`。本机的 GPU 计算依旧需要 NVIDIA CUDA。Studio 允许离线编辑策略。要使用多张显卡，在「计算资源」中切换到「多卡并行」，勾选显卡并在运行前核对参与计算的设备。也可使用下文的 Python 接口。

## 手动安装和排查

安装器选用 [PyTorch 2.11.0 的 CUDA 12.8 构建](https://pytorch.org/get-started/previous-versions/) 和 [triton-windows 3.6.0.post26](https://pypi.org/project/triton-windows/3.6.0.post26/)。两种操作系统都使用 `import triton`。请在同一个环境里只装一种 Triton 发行包。

**RTX 20 系列等 Turing 显卡**　[triton-windows 的兼容性说明](https://github.com/triton-lang/triton-windows#compatibility)将 SM 7.5 的正式支持限定在较早版本。这个预览包在 Windows 上为 7.5 开放实验路径，保留原有的排序和调优架构检查。建议先运行自检，再验证具体策略。Ray 模式仍要求 SM 8.0 及以上。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install "triton-windows==3.6.0.post26" ".[io]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m sandevistan.check
```

- 出现 `CPU-only PyTorch` 时，请在本项目的虚拟环境里重新执行 CUDA 版 PyTorch 安装命令。
- 出现 `CUDA is unavailable` 时，先确认 `nvidia-smi` 能看到设备，检查驱动与 `CUDA_VISIBLE_DEVICES`。首次运行涉及 JIT 编译，用户临时目录和缓存目录需要可写。
- Windows 版在当前 Python 进程内修正 Triton 3.6.0 启动器对 [GetProcAddress 返回值](https://learn.microsoft.com/windows/win32/api/libloaderapi/nf-libloaderapi-getprocaddress)的检查，通过 Unicode 环境读取中文缓存路径，并在需要时为内置 TinyCC 提供兼容中文路径的编译目录。它保留显式设置的 `CC` 或自定义编译函数，不写入第三方安装文件。
- Windows 上导入的行情、节点和报告保存在 `%LOCALAPPDATA%\Sandevistan\Studio`。可通过 `SDV_STUDIO_HOME` 改到另一个仅本人可写的目录。手动保存的模型 API 密钥通过[当前用户的 Windows DPAPI](https://learn.microsoft.com/windows/win32/api/dpapi/nf-dpapi-cryptprotectdata)保护。不要把该目录放进分发包。
- Windows 会锁定仍被映射的文件。再次写入同名 `out_memmap_path` 前，请释放之前结果及其所有 NumPy 视图，或使用新文件名。
- 安装核心 wheel 后可在其他目录使用 Python API。Studio 和启动脚本随 ZIP 或项目源码提供。

## 跨系统核对回测

Studio 内置模拟市场在 GPU 上生成。固定种子在不同型号的显卡上仍可能生成不同的输入。比较计算结果时应使用相同的行情文件。随包的 `tools/validate_studio.py` 会生成固定的 72,900 条模拟日线，独立运行多空和 Top K 两种模式，每种模式覆盖两个时段、12 组参数。脚本使用临时目录，不读取已有的 Studio 数据。

在 Linux 上生成对照报告，再将 `linux.json` 复制到 Windows 解压目录。

```bash
python tools/validate_studio.py --output linux.json
```

在 Windows PowerShell 中运行下列命令。脚本先核对 CSV 的 SHA-256，再比较指标、每日曲线和分期收益。只想单机试用时可省略 `--compare linux.json`。生成的 `sample.csv` 也可在工作台中导入。

```powershell
.\.venv\Scripts\python.exe tools\validate_studio.py --csv sample.csv --output windows.json --compare linux.json
```

## 本机多卡与跨系统节点

检查两张可见的显卡，命令只使用本机合成行情。预期每张卡分别通过 EMA，IC 与 NumPy 结果一致，且每张卡都分到至少一个参数组合。

```powershell
.\.venv\Scripts\python.exe -m sandevistan.check --devices 0 1
```

`local_devices` 按 PyTorch 可见设备编号选择本机 GPU，每张卡持有自己的行情副本。构造函数在每张卡上建立相同表达式，参数组合的时间序列完整留在一张卡上。下面的例子可以在装好两张卡的 Linux 或 Windows 机器上直接运行，无需行情文件、SSH 或 Ray。

```python
import numpy as np
import sandevistan as sdv

rng = np.random.default_rng(72)
data = {
    "inputs": {"close": rng.normal(100, 3, (200, 96)).astype("f")},
    "fwd_ret": rng.normal(0, .01, (200, 96)).astype("f"),
}

def factor(data):
    return sdv.ema(data.close, sdv.param("period"))

grid = sdv.cluster_grid_search(
    factor, {"period": [3, 5, 8, 13, 21, 34]}, data,
    local_devices=[0, 1], metrics=("ic", "rank_ic"),
)
print(grid.field("ic_mean", "all"))
for worker in grid.worker_stats:
    print(worker["phys_id"], worker["gpu_name"], worker["combos_done"])
```

已配置并明确授权的 SSH 节点可以与本机多卡一起使用。给上述调用增加 `remote_gpu=sdv.RemoteGPU("user@host", platform="windows", device=0)` 即可增加一张原生 Windows 远端卡。使用同一台远端的两张卡时，传入两个目标组成的列表，分别指定 `device=0` 和 `device=1`。每个目标都会收到运算所需的数据和已编译的内核。仅使用可信主机，先核对主机密钥。

需要复测上面的七组算例时，可使用随包的 [validate_nodes.py](../tools/validate_nodes.py)。默认使用本机 GPU 0，对照两种批量大小。选择多卡时，以第一张本机卡为基准，检查每张卡分到的组合数，并比较三个时段的全部汇总字段。最小算例只有 4 组参数，因此诊断脚本每次最多检查 4 张卡。

```powershell
.\.venv\Scripts\python.exe .\tools\validate_nodes.py --devices 0 1 --output local.json
```

仅当明确传入 `--remote` 时，脚本才会向指定的可信节点发送合成数据和编译好的内核。下面的命令需要先配置 SSH 密钥登录，并将示例地址替换为实际主机。

```powershell
.\.venv\Scripts\python.exe .\tools\validate_nodes.py --devices 0 --remote user@host --platform windows --output mixed.json
```

[Studio 自动准备](../studio/README.md#自动准备轻量运行包)支持 Linux 和原生 Windows 目标。检测显卡时选择正确的远端系统。Windows 节点只需保存一次，两张显卡均可独立选中。多卡回测默认动态分配任务，远端行情缓存仍需每次单独勾选。Python 接口对可信目标使用 `platform="windows", cache=True` 即可开启行情与内核缓存。详见[远端缓存和智能调度](remote-grid.md#可选的远端缓存和智能调度)。

- 原生 Windows 目标使用 Windows OpenSSH 默认的 `cmd.exe`、PowerShell 和 NVIDIA 驱动。Windows 控制器使用该 Triton 发行版附带的 TinyCC。Linux 控制器使用 MinGW-w64。
- Windows ZIP 和随包 wheel 包含已校验的 Linux x86-64 节点程序，可用于 Linux 和 WSL 目标。从纯源码安装时，额外执行 `.\.venv\Scripts\python.exe -m pip install ".[linux-workers]"`，由 Zig 在首次连接前交叉编译。Windows 到 Windows 无需 Zig。
- 同时省略 `local_devices` 和 `remote_gpu` 时，沿用原有 Ray 调度。按需安装 `.[cluster]`。Ray 将 [Windows 支持](https://docs.ray.io/en/latest/ray-overview/installation.html#windows-support)列为测试阶段。参数网格优先使用直连模式，`cluster_eval_factors` 继续依赖 Ray。

## English

Use a clean Windows x64 folder, 64-bit Python 3.12 and an NVIDIA driver compatible with CUDA 12.8 PyTorch. SM 8.0 or newer is recommended. The Windows preview allows experimental SM 7.5 execution outside Ray. From PowerShell run `.\install-windows.cmd` followed by `.\studio\start.cmd`, then open [Studio](http://127.0.0.1:8796/). The ZIP includes the built client. A source checkout needs Node.js 24 and npm to build Studio. WSL is optional. Windows and Linux require separate virtual environments.

The offline ZIP supplies the runtime wheels for CPython 3.12 x64. Leave the `wheelhouse` directory in place and run `.\install-offline.cmd` followed by `.\studio\start.cmd`. Both installers validate EMA and IC against NumPy on GPU 0. Run `.\.venv\Scripts\python.exe -m sandevistan.check --devices 0 1` on a two-card machine. The example above uses two local GPUs directly. Add trusted [SSH workers](remote-grid.md) via `remote_gpu` if needed. With neither argument, the original Ray execution path remains available. A Windows 10 RTX 2080 Ti and Linux RTX 4060 ran as both controllers and workers, using a temporary RDP folder to exchange test batches. A later test split 384 MACD combinations equally between a Linux RTX 4060 Laptop and two RTX 2080 Ti GPUs on one Windows host. The results matched the single-GPU reference. The Linux OpenSSH client used a scoped test endpoint over an RDP transport. Direct Windows sshd performance was not measured. Use the same input files on both hosts for comparisons. The built-in simulated market can vary across GPUs.

Use `.\.venv\Scripts\python.exe .\tools\validate_nodes.py --devices 0 1` to compare seven synthetic workloads against the first GPU. Optionally add `--remote user@host --platform windows` for a trusted, key-authenticated Windows worker. The validator checks every result field and reports per-device counts. The four-combination test cases allow up to four GPUs per diagnostic run.

## 构建预览包

维护者可在带 Python 3.12 的独立构建环境中运行以下命令。打包工具读取指定 Windows wheel 中的 CUDA 头文件和导出表，构建与 C 源码对应的 Linux 节点程序。普通包不含 PyTorch 和 Triton。所有包都排除链接期的驱动占位库和本地用户数据。

```bash
python -m pip install build setuptools wheel ziglang==0.14.1
python -m pip download --no-deps --only-binary=:all: --platform win_amd64 --python-version 3.12 --dest build triton-windows==3.6.0.post26
npm --prefix studio ci --include=dev
npm --prefix studio run build
python tools/build_windows_kit.py --triton-wheel build/triton_windows-3.6.0.post26-cp312-cp312-win_amd64.whl
```

要同时构建离线包，使用空目录单独下载锁定的 Windows 依赖，并给打包工具加上 `--offline-wheels`。普通包和离线包共用核心 wheel 和前端。

```bash
python -m pip download -r tools/windows-cu128.txt --dest build/windows-cu128 --platform win_amd64 --python-version 3.12 --only-binary=:all: --no-deps --require-hashes
python tools/build_windows_kit.py --triton-wheel build/windows-cu128/triton_windows-3.6.0.post26-cp312-cp312-win_amd64.whl --offline-wheels build/windows-cu128
```

输出目录为 `artifacts/windows-native`。可用 `Get-FileHash -Algorithm SHA256` 对照 `SHA256SUMS`。校验和用于检查文件完整性，不能证明下载来源可信。
