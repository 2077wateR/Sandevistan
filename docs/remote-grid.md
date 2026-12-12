# 本机和远端各一张 GPU · Local and remote CUDA grids

[中文首页](../README_ZH.md) · [English home](../README.md) · [API](api.md) · [PyTorch](compatibility.md)

## 在本机运行

在本机启动 Python，读取行情、建立表达式并分配参数组合。指定 `remote_gpu` 后，本机 GPU 和远端 GPU 同时计算各自的参数批次。两边各自持有数据和工作显存。同一组参数的时间序列始终留在一张卡上。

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

把 `daily.parquet` 换成本机文件路径，把 `research@gpu-host` 换成已验证主机密钥的 SSH 别名或 `用户@主机`。自定义端口可传 `port=2222`。示例启动时会向指定主机发送数据，请选用有权处理这些行情和收益标签的可信主机。首次试跑建议用小规模合成行情。

| 位置 | 条件 |
| --- | --- |
| 两台机器 | Linux x86-64，支持目标显卡的 NVIDIA 驱动，计算能力至少 8.0。远端 glibc 须兼容本机编译出的执行文件。 |
| 本机 | 项目、CUDA 版 PyTorch、对应的 Triton、C 编译器 `cc`、OpenSSH 客户端。读取 CSV 或 Parquet 还需 `pip install ".[io]"`。默认使用当前 CUDA 设备。 |
| 远端 | 可非交互登录的 SSH 账户、`sh`、`mktemp`、`head`、`chmod`、`rm`、`rmdir`、允许执行的临时目录及 `libcuda.so.1`。无需安装 Python、PyTorch、Triton、Ray、编译器或 CUDA Toolkit。 |

## 执行流程和限制

1. 本机检查参数轴，按笛卡尔积生成组合，按全网格的最大回看长度确定统一预热期。每个 MACD 参数对都要满足 `fast <= slow`，组合总数至少为 2。
2. 本机通过 OpenSSH 标准输入传输临时执行文件，读取远端计算能力和可用显存。远端只启动一个进程，使用当前账户权限。程序不会设置常驻服务或开放新的监听端口。
3. 本机按远端显卡架构编译内核。远端通过 [CUDA 驱动加载模块](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html) 并[启动内核](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html)。输入面板、标签、所需的掩码和静态中间结果按任务传输一次。之后只发送每批的参数和执行指令。
4. IC 和 Rank IC 优先返回每个窗口的统计量。在短序列中，直接返回逐行 IC 可能更小。组合指标返回逐行收益与换手，由本机扣费并汇总。结果按传入的参数轴顺序还原。
5. 正常退出时临时文件由启动脚本清理。传输失败会终止本次网格并报错。只有所有批次成功且执行进程正常退出后，结果才会发布到 `out_memmap_path`。

`scheduling="guided"` 会根据各卡已完成批次的耗时动态派发。`scheduling="static"` 固定平分组合。`micro_batch_size` 限制单批组合数。显存预算仍会限制每张卡的实际批量。两张卡显存各自独立，网格很小或网络较慢时，数据传输和编译时间可能超过节省的计算时间。

- 支持 EMA、MACD、RSI 等可融合表达式，逐元素运算，以及常用的延迟、滚动均值和标准差、截面排名、去均值和标准化。与参数无关的阶段可在本机预先计算。暂不支持的参数相关阶段会在连接前报错。
- 可选指标为 `ic`、`rank_ic` 和一种组合指标 `top_k`、`long_short` 或 `portfolio`。在远端执行排名、Rank IC 或组合指标时，资产数上限为 8,192。仅计算 Pearson IC 时没有此排名限制。
- `num_gpus` 固定为 2，`placement` 使用默认值。`worker_memory_fractions` 属于 Ray 模式。不要在此模式下传入。多因子 `cluster_eval_factors` 仍使用 Ray。
- 不传 `remote_gpu` 时保留原有 Ray 路径。`RemoteGPU` 不会改变 PyTorch 的设备枚举。显式选择 SSH 后，调用方需要预先验证主机密钥并配置非交互认证。非交互 shell 的标准输出应保持干净。
- 本机用单张 GPU、两个独立进程验证结果一致性。真实跨机速度、异构显卡组合和远端系统兼容性取决于部署环境。

## Running the example

Replace `daily.parquet` with a controller-local path and `research@gpu-host` with a verified SSH host. Use `port=2222` to override the SSH configuration. The call sends market panels and forward-return labels to that host. Use a trusted account authorized to handle those data. Start with synthetic inputs when checking a new deployment.

Both hosts need Linux x86-64 and an NVIDIA driver for a GPU with compute capability 8.0 or later. The controller needs CUDA PyTorch, its matching Triton, `cc`, OpenSSH and this project. Install the `io` extra for CSV or Parquet. The worker needs a compatible glibc, `libcuda.so.1`, a noninteractive SSH login, `sh`, standard file utilities and an executable temporary directory. The worker runs without Python, PyTorch, Triton, Ray, a compiler or the CUDA Toolkit.

One SSH session carries the temporary executable, compiled kernels and data. The controller compiles for the SM reported by the worker. It uploads each required panel once and dispatches disjoint batches. Each GPU processes complete time series. The controller collects IC statistics or short daily series, combines portfolio returns and turnover with fees, then restores the original Cartesian order. Only successful runs publish disk-backed output. No shared filesystem or new listening service is needed.

Use at least two combinations, with `fast <= slow` across every MACD pair. The grid shares a warmup based on the largest lookback. The default `guided` scheduler adjusts batch allocation as measurements arrive. `static` assigns half of the combinations to each device. `micro_batch_size` caps batches subject to memory limits. Small grids can take longer due to startup and transfer costs. Memory remains separate on each GPU.

Fused indicators, pointwise expressions, shifts, rolling mean and standard deviation, cross-sectional rank, demeaning and z-scores are supported. Independent stages can be precomputed locally. Unsupported parameter-dependent stages raise before connection. Remote ranking, Rank IC and portfolios support up to 8,192 assets. Pearson IC alone has no such ranking limit. Select `ic`, `rank_ic` and at most one of `top_k`, `long_short` and `portfolio`.

Keep `num_gpus=2` and `placement="auto"`. Allocator fractions apply to Ray only. Omitting `remote_gpu` retains the existing Ray path. Named factor evaluation still uses Ray. This interface does not register a remote device in PyTorch. Validation uses two independent processes on one physical GPU. Cross-host performance and heterogeneous hardware remain deployment-specific.
