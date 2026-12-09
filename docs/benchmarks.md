# Sandevistan GPU 实测 · GPU benchmarks

[中文首页](../README.md) · [English home](../README_EN.md) · [Architecture / 架构](architecture.md)

## 最新双 RTX 3080 结果

2026-12-09，[v1.9 预览源码](https://github.com/2077wateR/Sandevistan/tree/1b90101b6357afa04da173f46db67461d40d889d)的源文件清单 SHA-256 为 `d4acba8d42be72665b40b162cac6c3015a5b8a35c81f9a71ea72376098f4b2f0`。环境为 2 × GeForce RTX 3080 10 GiB（SM 8.6），NVIDIA 驱动 595.84，PyTorch 2.11.0+cu128，Triton 3.6.0，Ray 2.61.0。全量回归 **788 passed**，T2–T5 全尺寸场景 **12/12 PASS**。

T1 分别只启用一张卡，在空缓存下运行 `[256, 5,718]` 的排序、Spearman 和参数网格工作负载。两张卡的 rank 与 Spearman 均选择 radix，微校准调用为零，四个工作负载内核首次编译。**200 ms 门槛用于内核选择**。完整冷工作负载的时间见下表。

<a id="benchmarks-en"></a>
## Latest dual RTX 3080 measurements

On 2026-12-09, the [v1.9 preview source](https://github.com/2077wateR/Sandevistan/tree/1b90101b6357afa04da173f46db67461d40d889d) identified by the source-manifest SHA-256 above ran on 2 × GeForce RTX 3080 with 10 GiB each (SM 8.6), NVIDIA driver 595.84, PyTorch 2.11.0+cu128, Triton 3.6.0, and Ray 2.61.0. **788 regression tests** and **all 12 full-size T2–T5 cases** passed.

T1 ran on each card separately with empty caches, using shape `[256, 5,718]` for the rank, Spearman, and grid workloads. Both GPUs chose radix for rank and Spearman, called calibration zero times, and compiled four workload kernels on first use. The **200 ms gate applies to kernel selection**. Full cold-workload times are reported separately.

| T1 | 内核选择 / Kernel selection | 完整冷工作负载 / Full cold workload | 微校准调用 / Calibration calls |
| --- | ---: | ---: | ---: |
| GPU 0 | 0.323 ms | 8.338 s | 0 |
| GPU 1 | 0.433 ms | 8.700 s | 0 |

## 全尺寸结果 · Full-size results

耗时为端到端 wall time。显存为物理卡峰值，按 GPU 0 / GPU 1 排列。T2–T5 复用准备好的市场面板和 Triton 缓存目录。 / Timings are end-to-end wall time. Peak physical VRAM is listed by GPU 0 / GPU 1. T2–T5 reused prepared market panels and a Triton cache directory.

| 场景 / Case | `[T, N]` | 组合 / Combos | 单卡 / 1 GPU | 双卡 static | 双卡 guided | Guided 峰值 / Peak VRAM |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| T2.S15a · 5m MACD | `[73,104, 5,718]` | 512 | 63.696 s | — | 41.126 s | 5,012 / 4,715 MiB |
| T3.S15a · 5m MACD | `[73,104, 5,718]` | 512 | 64.291 s | 42.030 s | 40.401 s | 5,012 / 4,715 MiB |
| T3.S16 · Online Pearson IC | `[1,523, 5,718]` | 100,000 | 248.740 s | 137.724 s | 137.589 s | 1,014 / 717 MiB |

三项重点场景的已报告运行均为零 OOM 重试、零已记录的 kernel spills，结束后的稳态物理显存增量为 0 MiB。跨版本校验共比较八份 IC 输出。S15a 每份 512 个值，S16 每份 100,000 个值。统一到 float64 后有限值逐比特相同，最大绝对误差为 0，NaN 与正负无穷掩码均一致。

The reported priority runs had zero OOM retries, zero recorded kernel spills, and 0 MiB settled physical VRAM growth. Across the eight cross-version IC comparisons, each S15a output contained 512 values and each S16 output contained 100,000. Finite values were bitwise equal after conversion to float64, with zero maximum absolute error and matching NaN and signed-infinity masks.

| 场景 / Case | 任务 / Workload | 双卡端到端 / Dual-GPU wall time |
| --- | --- | --- |
| T2.S01 | 8,192 组日线 MACD / Daily MACD grid | Guided 40.031 s |
| T3.S01 | 8,192 组日线 MACD / Daily MACD grid | Static 39.675 s, guided 38.878 s |
| T3.S09 | 16,384 组双截面排名 / Dual cross-sectional rank grid | Static 79.964 s, guided 79.955 s |
| T3.S14 | 4,096 组 Top-K 回测 / Top-K backtest grid | Static 13.823 s, guided 12.611 s |
| T4.B1 | 435 个验证因子 / 435 evaluation factors | Reuse off 24.838 s, reuse on 19.227 s |
| T4.B2 | 1,035 个验证因子 / 1,035 evaluation factors | Reuse off 20.205 s, reuse on 17.765 s |
| T5.S01 | 8,192 组的计算精度对照 / Compute precision on 8,192 combinations | FP64 40.565 s, FP32 37.182 s |
| T5.S09 | 16,384 组的计算精度对照 / Compute precision on 16,384 combinations | FP64 81.315 s, FP32 77.681 s |
| T5.B1 | 435 个因子的计算精度对照 / Compute precision on 435 factors | FP64 17.852 s, FP32 69.836 s |

T4 的峰值显存随阶段复用增加。T5.B1 中 FP64 更快，以上时间对应各自测得的负载和运行模式。 / T4 stage reuse increased peak VRAM. FP64 ran faster in T5.B1. These measurements are specific to the stated workloads and modes.

## 较早的硬件基线 · Earlier hardware baselines

| 硬件 / Hardware | 快照 / Snapshot | 已记录结果 / Recorded result |
| --- | --- | --- |
| 2 × A100-SXM4 40 GB | v1.7 stress audit | 16 类策略、180,384 组参数，耗时 242.32 s。 / 16 strategies and 180,384 combinations in 242.32 s. |
| 1 × RTX 4060 Laptop 8 GB | v1.8 Multi-Factor Stage CSE | 435 个日线因子，IC + Rank IC，热态 15.709 s → 12.752 s（开启阶段复用）。 / 435 daily factors with IC and Rank IC, warm 15.709 s → 12.752 s with stage reuse. |
| 2 × RTX 3090 24 GB | Earlier v1.9 development snapshot | T1–T5 初次全尺寸 13/13，其中 T1 使用热校准。当时全量回归为 782/783。 / The initial full-size T1–T5 matrix passed 13/13 with warm calibration for T1. The separate regression run passed 782/783. |
