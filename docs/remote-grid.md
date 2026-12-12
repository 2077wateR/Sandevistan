# 本机与多台远端的 GPU 网格 · Local and remote CUDA grids

[中文首页](../README_ZH.md) · [English home](../README.md) · [API](api.md) · [PyTorch](compatibility.md)

## 本机直连

在 Linux 或[原生 Windows](windows.md) 上，给 `cluster_grid_search` 传入 `local_devices=[0, 1]` 可以直接使用两张本机 GPU，不依赖 SSH 或 Ray。序号对应 PyTorch 可见设备，不可重复。每张卡独立加载数据，并调用同一个表达式构造函数。所有卡使用一致的预热期和参数顺序。可用 `python -m sandevistan.check --devices 0 1` 做数值自检。

## 加入 SSH 节点

在本机启动 Python，读取行情、建立表达式并分配参数组合。指定 `remote_gpu` 后，可将所选本机 GPU 与远端 GPU 放进同一个参数网格。各卡独立持有数据和工作显存。同一组参数的时间序列始终留在一张卡上。

```python
import sandevistan as sdv


def histogram(data):
    return sdv.macd(
        data.close,
        fast=sdv.param("fast"),
        slow=sdv.param("slow"),
        signal=9,
    )[2]


result = sdv.cluster_grid_search(
    histogram,
    {"fast": [6, 8, 10, 12], "slow": [20, 24, 26, 30]},
    data_source="daily.parquet",
    metrics=("ic", "rank_ic"),
    remote_gpu=sdv.RemoteGPU("research@gpu-host", device=0),
)

print(result.field("ic_mean", "all").shape)  # (4, 4)
for worker in result.worker_stats:
    print(worker["role"], worker["gpu_name"], worker["combos_done"])
result.to_csv("grid.csv")
```

将 `daily.parquet` 换成本机文件，将示例地址换成已验证主机密钥的 SSH 主机或别名。两台远端可通过同一个网关的不同端口访问。下面的例子沿用上面的 `histogram`，在三张卡上分配同一份参数网格。

```python
targets = [
    sdv.RemoteGPU("research@compute-gateway", port=2222),
    sdv.RemoteGPU("research@compute-gateway", port=2233, platform="wsl"),
]
result = sdv.cluster_grid_search(
    histogram,
    {"fast": [6, 8, 10, 12], "slow": [20, 24, 26, 30]},
    data_source="daily.parquet",
    remote_gpu=targets,
    scheduling="guided",
)
for worker in result.worker_stats:
    print(worker["role"], worker.get("port"), worker["gpu_name"], worker["combos_done"])
```

本机会向**每个指定的目标**发送计算所需的输入、收益标签、掩码和编译产物。请确认所有目标都有权接收数据，核验各端口的主机密钥，配置非交互式 SSH 登录。不同 SSH 别名可能指向同一设备，请确保每个目标使用独立的物理 GPU。首次测试建议使用合成数据。

| 运行位置 | 条件 |
| --- | --- |
| 本机控制器 | Linux 或 Windows x64、NVIDIA GPU 与驱动、CUDA 版 PyTorch、匹配的 Triton 和 OpenSSH 客户端。读取 CSV 或 Parquet 还需 `pip install ".[io]"`。默认使用当前 CUDA 设备。 |
| 编译 Linux 与 WSL 目标 | Linux 控制器使用 `cc`。Windows 预览包附带 Linux x86-64 节点程序。纯源码安装需另装 `.[linux-workers]` 以使用 Zig 交叉编译。 |
| Linux 远端 | 默认 `platform="linux"`。需要 x86-64、兼容的 glibc、`libcuda.so.1`、`sh`、`mktemp`、`head`、`chmod`、`rm`、`rmdir` 和可执行临时目录。 |
| Windows 上的 WSL 2 | 设置 `platform="wsl"`。通过 Windows OpenSSH 默认的 `cmd.exe` 启动 `wsl.exe --exec`，使用该账户默认的 WSL 2 发行版与普通用户。Linux 环境需满足上一行的要求，且可访问 GPU。无需在 WSL 内另外开放 SSH 端口。 |
| 原生 Windows x64 | 设置 `platform="windows"`。远端需 Windows OpenSSH、默认的 `cmd.exe`、PowerShell、可执行临时目录和驱动提供的 `nvcuda.dll`。Windows 控制器使用 `triton-windows` 自带的 TinyCC。Linux 控制器需 MinGW-w64 x86-64 交叉编译器，Ubuntu 包为 `gcc-mingw-w64-x86-64` 和 `binutils-mingw-w64-x86-64`。 |

所有远端都无需 Python、PyTorch、Triton、Ray、C 编译器或 CUDA Toolkit。远端 GPU 的计算能力下限为 7.5，本机工具链要支持编译该架构。SM 7.5 在本机 PyTorch 2.11.0+cu128、Triton 3.6.0 组合上通过实测。

## 执行流程和限制

1. 本机检查参数轴，生成笛卡尔积，按全网格最大回看长度统一预热。每个 MACD 参数对都须满足 `fast <= slow`。组合数至少等于 GPU 数，保证每张卡都有任务。
2. 本机开始计算，各远端通过 SSH 启动临时程序，返回计算能力和可用显存。本机针对各架构编译内核，各目标只接收一次所需的面板。使用现有 SSH 通道，无需共享文件系统或常驻服务。
3. `scheduling="guided"` 为每张卡保留首批任务，后续按实测速度动态分配。`"static"` 按设备顺序均分连续的参数区间。余数优先分给靠前的设备。`micro_batch_size` 限制单批大小，显存预算也会限制实际批量。
4. IC 和 Rank IC 优先返回每个窗口的统计量。短序列可返回逐行 IC。组合指标返回逐行收益与换手，由本机扣费并汇总。`worker_stats` 按本机、远端目标列表顺序排列，`ready_sec` 是从开始调度到该卡可接收首批参数的时间。批次耗时含传输和结果整理。
5. 结果按原参数轴顺序还原。所有批次完成且临时程序全部正常退出后才发布 `out_memmap_path`。任一连接或计算失败均会报错。WSL 冷启动和网络传输可能抵消小任务的收益，请比较端到端耗时。

- 支持 EMA、MACD、RSI 等可融合表达式，逐元素运算，以及常用的延迟、滚动均值和标准差、截面排名、去均值和标准化。与参数无关的阶段可在本机预先计算。暂不支持的参数相关阶段会在连接前报错。
- 可选指标为 `ic`、`rank_ic` 和一种组合指标 `top_k`、`long_short` 或 `portfolio`。在远端执行排名、Rank IC 或组合指标时，资产数上限为 8,192。仅计算 Pearson IC 时没有此排名限制。
- `num_gpus` 可省略，显式指定时须等于本机所选卡数加远端目标数。保持 `placement="auto"`。`worker_memory_fractions` 和多因子 `cluster_eval_factors` 属于 Ray 模式。
- 同时省略 `local_devices` 和 `remote_gpu` 时保留 Ray 路径。`RemoteGPU` 不会改变 PyTorch 的设备枚举。请保持远端非交互式 shell 的标准输出干净。

## Running the example

Use a local file and pass one `RemoteGPU` or a nonempty sequence. The second example uses two ports on one gateway. Each destination receives the required data and compiled kernels. Verify SSH host keys, configure noninteractive authentication and confirm all targets are trusted and refer to distinct physical devices. Start with synthetic inputs.

Linux and [Windows x64](windows.md#english) controllers need CUDA PyTorch and matching Triton. Pass `local_devices=[0, 1]` to select two local GPUs without Ray. Add trusted SSH targets with `remote_gpu` and an OpenSSH client. Linux and WSL targets use `cc` on Linux or the bundled worker on Windows. A Windows source install needs `.[linux-workers]` for those targets. Install the `io` extra for CSV or Parquet. Remote GPUs need an NVIDIA driver, compute capability 7.5 or later and a controller toolchain able to target their SM. SM 7.5 was tested with PyTorch 2.11.0+cu128 and Triton 3.6.0. Workers run without remote Python, PyTorch, Triton, Ray, a compiler or the CUDA Toolkit.

- `platform="linux"` uses x86-64, a compatible glibc, `libcuda.so.1`, `sh`, standard file utilities and an executable temporary directory.
- `platform="wsl"` uses the Windows OpenSSH account's default WSL 2 distribution and user through `wsl.exe --exec`. The Linux requirements apply inside WSL. Starting an idle distribution can add latency.
- `platform="windows"` runs a native x64 worker with PowerShell and `nvcuda.dll`. Linux controllers use MinGW-w64 x86-64 GCC and binutils. Windows controllers use TinyCC from `triton-windows`. Both Windows modes expect the default `cmd.exe` SSH shell.

Provide at least one combination per GPU. All MACD pairs must satisfy `fast <= slow`. Local computation overlaps remote startup. The default `guided` policy reserves an initial batch for each device and adjusts sizes using measured rates. `static` partitions contiguous ranges evenly. Each GPU handles complete time series within its own memory budget. `micro_batch_size` caps batches. Results preserve Cartesian order. Disk output is published only after every worker succeeds. Read `worker_stats` in controller-first, target-list order. `ready_sec` measures time from dispatch start until a device can accept work.

Fused indicators, pointwise expressions, shifts, rolling mean and standard deviation, cross-sectional rank, demeaning and z-scores are supported. Independent stages can be precomputed locally. Unsupported parameter-dependent stages raise before connection. Remote ranking, Rank IC and portfolios support up to 8,192 assets. Pearson IC alone has no such ranking limit. Select `ic`, `rank_ic` and at most one of `top_k`, `long_short` and `portfolio`.

Omit `num_gpus` or set it to the selected local count plus the target count. Keep `placement="auto"`. Allocator fractions and named factor evaluation use Ray. Omitting both `local_devices` and `remote_gpu` retains the Ray path. Remote GPUs do not appear as local PyTorch devices.
