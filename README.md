<div align="center">

# ⚡ Sandevistan

**给量化研究装上「斯安威斯坦」——用写 NumPy 的轻松感，榨干单卡与多卡 GPU 的极致算力**

**简体中文** | [English](./README_EN.md)

[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB?logo=python&logoColor=white)](#install)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.11-EE4C2C?logo=pytorch&logoColor=white)](#install)
[![Triton](https://img.shields.io/badge/Triton-%E2%89%A53.6-76B900?logo=nvidia&logoColor=white)](#install)
[![Factor Zoo](https://img.shields.io/badge/Factor%20Zoo-435%2F435%20Verified-00C853)](#verification)
[![Multi-GPU](https://img.shields.io/badge/2%C3%97%20A100-7.93%20B%20cells%2Fs-blueviolet)](#a100-benchmarks)

</div>

---

## 🚀 这是什么？

做量化因子研究时，你是不是也经常卡在这几件事上：

- 写个因子明明就 5 行公式，结果一跑 **几千只股票 × 几万根 Bar × 上万组参数**，CPU 风扇起飞，等完结果天都黑了；
- 想上 GPU 加速，结果中间张量动不动炸出几十 GB 显存直接 **OOM**；
- 好不容易写了个自定义 CUDA / C++ 算子，改一个公式又得重新编译、调 Makefile、排查精度漂移……

**Sandevistan** 就是为了把这些痛点一脚踹开而生的 **GPU 惰性因子计算图编译与向量化回测引擎**。

你只需要像写 NumPy / Pandas 一样写高层因子表达式，剩下的脏活累活全交给底层：

- 🧠 **惰性计算图 + 算子融合**：自动完成公共子表达式消除（CSE）、图切分与 **Triton / Gluon Kernel 代码生成**，**零 C++ / NVCC 编译依赖**，同一份编译产物跨尺寸直接复用；
- 🫧 **在线归约 + 显存精准控盘**：跑大规模参数网格时直接在线归约 Pearson IC，不必把 `[B, T, N]` 巨型张量全部物化到显存里——**8 GB 笔记本 RTX 4060 也能稳稳跑穿全 A 股 6 年上千组参数**；
- 🧭 **零未来函数多周期融合（MTF）**：原生支持多周期对齐与单循环融合（`closed` / `live`），在显著压缩显存的同时严格杜绝未来函数；
- 🗂️ **端到端研究闭环**：一行 `sdv.load()` 原生多周期降频 + `mmap` 缓存，一行 `sdv.quick_backtest()` 完成停牌锁仓组合回测并输出中英双语绩效表；
- 🧬 **跨因子公共子图复用（Multi-Factor Stage CSE）**：一次评估几百上千个异构因子时自动共享公共中间阶段与收益排序，做到 **逐比特 `0.0` 误差**；
- 🔥 **单卡到多卡无缝扩展**：通过 Ray Core 扩展到多卡（无需 NVLink），支持双缓冲异步 Pinned DMA、动态负载均衡与 `mmap` 流式结果落盘。

---

## ✨ 你能拿它做什么？

| 能力模块 | 核心 API / 特性 |
| :--- | :--- |
| **高层零摩擦研究** | `sdv.load()`、`sdv.quick_backtest()`、`StrategyReport`（`.show()` / `.to_dataframe()`） |
| **60+ 量化算子** | 逐元素运算、有状态指标（`ema` / `ewm_*` / `rsi` / `macd` / `atr` / `bbands` / `drawdown`）、滚动算子（Van Herk $O(1)$ `rolling_max/min`、重锚定 `rolling_corr/cov`、`ts_rank`、`decay_linear`）、宽截面算子（`cs_rank` / `cs_zscore` / `cs_winsorize` / `cs_demean` / `cs_scale` / `cs_neutralize`） |
| **内置因子库** | 内置全量 101 个 **WorldQuant Alpha101**（`sdv.ALPHA101`），并已通过 Alpha101 + Qlib Alpha158 + GTJA Alpha191 共 **435 个真实因子**对账验证 |
| **参数网格快筛** | `sdv.param()`、`sdv.compute_grid()`、`sdv.grid_search()`（支持 `ic` / `rank_ic` / `long_short` / `top_k` / `quantiles` 多切片评估） |
| **多因子批量评估** | `sdv.eval_factors()`（跨因子 Stage CSE + 共享收益预排序）、`sdv.combine_factors()` |
| **多卡分布式扩展** | `sdv.cluster_grid_search()`、`sdv.cluster_eval_factors()`（基于 Ray，独立编译缓存，零 P2P 依赖） |
| **多周期工具链** | `sdv.load(..., freq="5m/15m/30m/60m/1d", session="cn_a")`、`resample_ohlcv`、`align_to_base` |

---

<a id="install"></a>
## 🛠️ 环境要求与安装

### 基础要求
- **硬件**：支持 CUDA 的 NVIDIA GPU（已在消费级 RTX 4060 Laptop 8 GB、RTX 3090 24 GB 与数据中心 A100-SXM4-40GB 上实测）
- **系统**：Linux + CUDA（推荐 CUDA 12.8）
- **核心依赖**：`Python >= 3.10`、`numpy >= 1.24`、`torch >= 2.11`、`triton >= 3.6`

> 💡 **为什么目前要求 `triton >= 3.6`？**  
> 宽截面片上排序核（`cs_rank` / Spearman）使用了 `triton.experimental.gluon.language.num_warps` 等 Triton 3.6+ 特性；在旧版 Triton 3.4 环境下会触发 `AttributeError`。如果你希望我们在旧版 Triton / PyTorch 上提供自动回退支持，非常欢迎在 Issue 里告诉我们你的环境版本！

### 安装方式

```bash
git clone https://github.com/2077wateR/Sandevistan.git
cd Sandevistan

# 基础安装（单卡 GPU 计算与回测）
pip install -e .

# 按需安装可选依赖
pip install -e ".[io]"               # 支持 Parquet/CSV 原生加载与多周期降频 (polars)
pip install -e ".[cluster]"          # 支持多卡分布式调度 (ray)
pip install -e ".[io,cluster,test]"  # 全量功能 + 测试依赖 (pandas, pytest)
```

---

## ⚡ 30 秒快速上手

### 1. 20 行完成：从分钟行情降频到全市场日线反转回测

完整可运行示例见 [examples/daily_reversal_from_minute.py](examples/daily_reversal_from_minute.py) 与 [examples/daily_reversal_grid_search.py](examples/daily_reversal_grid_search.py)。

```python
import sandevistan as sdv

# 1. 一行加载分钟 Parquet 目录，原生并行降频为日线并自动生成 mmap 缓存
data = sdv.load(
    "data",
    freq="1d",
    fields=("open", "close", "volume", "amount"),
    start_date="2023-09-01",
    end_date="2025-01-01",
    cache_dir="cache/daily_reversal/native",
)

# 2. 写个直观的反转因子（惰性建图，此时尚未触发 GPU 显存分配）
trailing_return = data.close / sdv.delay(data.close, 20) - 1.0
liquid = sdv.where(sdv.ge(data.amount, 5e7), trailing_return, float("nan"))
screened = sdv.where(sdv.cs_rank(liquid) > 0.10, liquid, float("nan"))
score = -sdv.cs_rank(screened)

# 3. GPU 停牌锁仓组合回测 + 控制台绩效报表
report = sdv.quick_backtest(
    score,
    data,
    start="2024-01-01",
    end="2025-01-01",
    mode="top_k",
    top_k=30,
    rebalance_every=5,
    fee_rate=0.001,
)
report.show()
nav_df = report.to_dataframe()
```

### 2. 纯张量模式：写一个参数化 MACD 并在 GPU 上秒扫网格

不需要任何外部数据文件，直接喂 `[T, N]` CUDA Tensor 即可起飞：

```python
import itertools
import torch
import sandevistan as sdv

T, N = 2000, 4096
close = torch.randn(T, N, device="cuda").cumsum(dim=0).abs() + 10.0
fwd_ret = torch.randn(T, N, device="cuda") * 0.01

# 用 sdv.param() 声明待搜索参数
dif, dea, hist = sdv.macd(
    close,
    fast=sdv.param("fast"),
    slow=sdv.param("slow"),
    signal=sdv.param("signal"),
)

# grid_search 接收按组合对齐的参数向量（每组满足 fast <= slow）
combos = list(itertools.product([6, 8, 10, 12, 16, 20], [20, 26, 32, 40, 52, 60], [5, 7, 9, 12]))
params = {
    "fast": [f for f, _, _ in combos],
    "slow": [s for _, s, _ in combos],
    "signal": [q for _, _, q in combos],
}

# 自动计算分块、自动启用在线 IC 融合（不物化 [B, T, N]），零 OOM
res = sdv.grid_search(hist, params, fwd_ret, metrics=("ic",))
print(res.ic_slices["all"].icir.shape)  # torch.Size([144])
```

### 3. 一键切到多卡：批量参数网格 & 几百个异构因子

```python
import sandevistan as sdv

# 多卡参数网格搜索：传入表达式构造函数 + 笛卡尔参数轴（自动微批、异步 Pinned DMA、支持 memmap 落盘）
grid_res = sdv.cluster_grid_search(
    lambda data: sdv.macd(
        data.close,
        fast=sdv.param("fast"),
        slow=sdv.param("slow"),
        signal=sdv.param("signal"),
    )[2],
    params={"fast": [6, 8, 10, 12], "slow": [20, 26, 32, 40], "signal": [5, 7, 9]},
    data_source=data_dir_or_dict,
    metrics=("ic",),
    num_gpus=2,
)

# 多卡批量评估因子库（如内置 101 个 Alpha101）
zoo_res = sdv.cluster_eval_factors(
    sdv.ALPHA101,
    data_source=data_dir_or_dict,
    metrics=("ic", "rank_ic"),
    num_gpus=2,
)
```

---

## 🤝 欢迎上手折腾！来提 Bug、吐槽、聊优化！

Sandevistan 目前正处于高速迭代期——**它不是躺在论文里的玩具，而是希望真正跑在大家显卡上的实战工具**。

不管你是手里只有一张 8 GB 笔记本显卡的个人量化玩家，还是拥有多卡 3090 / 4090 / A100 / H100 的研究团队，都非常欢迎你把自己的真实因子、真实数据和真实显卡丢进来压一压！

### 🐛 发现 Bug？请尽管往 Issue 里砸！
以下问题对我们价值极高：
- **数值精度偏差**：某条因子公式与 NumPy / Pandas / TA-Lib 对账出现异常偏差，或遇到 `NaN`、`±Inf`、全平局（ties）、停牌掩码、非连续张量等边界异常；
- **显存与 OOM 问题**：在你的卡型或数据尺度 `[T, N, P]` 下出现意外 OOM、显存波动过大或无法释放；
- **环境与硬件兼容**：不同显卡架构（Ampere / Ada / Hopper / Blackwell）、多卡异构组合、或不同 PyTorch / Triton 版本下的编译/运行报错。

### 💡 有优化脑洞或功能诉求？随时来聊！
我们特别期待来自真实研究场景的优化建议与 PR，例如：
- **新算子需求**：如原生 GPU `rolling_quantile`（补齐后 Qlib Alpha158 覆盖率可从 `148/158` 推至 `158/158`）、动态窗口 `sdv.param(...)` 支持 `delay` / `rolling_*`；
- **实盘真实度增强**：A 股非对称涨跌停掩码（`buyable_mask` / `sellable_mask`）、复权因子（`adj_factor`）与行业/市值外部面板一键挂载、基准超额与 Walk-Forward 样本外滚动验证；
- **极致性能与易用性**：`N > 8,192` 超宽截面排序优化、旧版 Triton/PyTorch 优雅降级、高层 `quick_grid_search` 与一键交互式 HTML Tear Sheet 报告。

> 📝 **提 Issue 小贴士**：如果方便，贴上你的 **GPU 型号与显存**、`torch` / `triton` / `python` 版本、数据维度 `[T, N, P]` 以及最小复现代码，能帮我们秒速定位根因！

---

## 📊 严谨的实测与审计数据

> 以下所有数据均来自项目实际硬件实测与独立审计归档（每轮均锁定源码清单 SHA-256、核验寄存器溢出 `n_spills`、显存峰值与数值误差），不掺杂任何理论推算或模拟值。

<a id="verification"></a>
### 1. 正确性、因子库与模糊测试验证

| 验证维度 | 覆盖范围与测试条件 | 实测结论 |
| :--- | :--- | :--- |
| **全量自动化测试套件** | 远端 `2× A100-SXM4-40GB`（`v1.7` 压测封版）<br>本机 `1× RTX 4060 Laptop 8 GB`（`v1.8`，含 Ray） | **`747 / 747 passed`**（`0 failed, 0 skipped`，`80.48 s`）<br>**`769 passed, 1 skipped`**（`0 failed`，共 `770` 项；跳过项为双卡 CUDA Graph 单测） |
| **435 开源因子动物园对账** | `WorldQuant Alpha101` (`101/101`) + `Qlib Alpha158` (`148/158`, 10 项 `rolling_quantile` 显式标注不支持) + `GTJA Alpha191` (`186/191`, 5 项不支持/歧义显式剔除)<br>逐因子 `float64` + `float32` 双精度对比独立纯 NumPy/Pandas Oracle | **`435 / 435 PASS`**；全部 **`870` 次执行 `0 spills`**；`finite_mask_exact_ratio == 1.000000`；正常域最大误差（`FP64 / FP32`）：Alpha101 `8.88e-16 / 3.05e-5`、Alpha158 `5.44e-6 / 9.97e-7`、Alpha191 `7.63e-6 / 3.05e-5` |
| **随机 AST 差分模糊测试** | 三路交叉核验（纯 NumPy 解释器 vs 优化全开 vs 优化全关）<br>本机 `seed=1700`（`500` 例）+ `seed=9999`（`100` 例）+ 独立盲测 `seed=7777`（`100` 例）+ 远端 A100 抽验（`9` 例） | 全部 **`709 / 709 PASS`**；覆盖全部 **`52` 类算子**与 **`9` 种截面宽度（`1..5,718`）**；优化开/关**逐比特一致**；所有 rank/Spearman kernel **`0 spills`**；显存增长 **`0 bytes`** |
| **跨因子 CSE 逐比特等价** | `v1.8` 全量 `435` 因子（`FP64/FP32`）+ 独立盲测 `200` 随机复杂 AST 因子（含 `1 MiB` 极限驱逐与正反序输入） | 原始 `uint8` 字节级比对 **`0 bits` 差异**、`0` 新增 kernel、`0 spills`、`0 bytes` 显存泄漏 |

---

<a id="a100-benchmarks"></a>
### 2. 双卡 `2× NVIDIA A100-SXM4-40GB` 实测数据

**测试环境**：`2× NVIDIA A100-SXM4-40GB`（`sm_80`, 单卡 `108 SMs` / `40,536 MiB` VRAM，卡间拓扑 `PHB` **无 NVLink**），Python `3.12.3`，PyTorch `2.11.0+cu128`，Triton `3.6.0`，Ray `2.61.0`。

#### 2.1 三档全市场反转网格压测（`v1.6.0` vs `v1.7.0`）

工作负载：全 A 股宽度 `N = 5,718` 日线/高频反转策略（含 `2× cs_rank(ties="average")` 宽截面排序 + 3 切片 Pearson IC，`FP32`）。  
`v1.7.0` 叠加三项核心优化：① 参数依赖子图复用（Partial-Param CSE + 1-Slot 前缀缓存）、② 纯 Triton/Gluon 4-bit LSD 基数排序（Warp Ballot 直方图，`0 spills`）、③ 双缓冲异步 Pinned DMA 加载。

| 压测档位 | 数据尺度 `[T, N]` | 单面板单元数 | 网格规模 `P` | `v1.6.0` E2E / 纯计算 | `v1.7.0` E2E / 纯计算 | 提速比 (E2E / 计算) | `v1.7` 有效吞吐 (`B cells/s`, E2E / 计算) | `v1.7` 峰值 VRAM (占 `40,536 MiB`) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| **Tier 1：6 年日线** | `[1,523 × 5,718]` | `871 万` | `16,384` | `73.880 s` / `68.510 s` | **`23.571 s`** / **`17.988 s`** | **`3.134×`** / **`3.809×`** | **`6.053`** / **`7.932`** | `17,336.56 MiB` (`42.77%`) |
| **Tier 2：6 年 5m** | `[73,104 × 5,718]` | `4.18 亿` | `512` | `121.239 s` / `103.229 s` | **`51.692 s`** / **`31.556 s`** | **`2.345×`** / **`3.271×`** | **`4.140`** / **`6.782`** | `25,534.90 MiB` (`62.99%`) |
| **Tier 3：2 年 1m** | `[120,000 × 5,718]` | `6.86 亿` | `512` | `198.971 s` / `171.126 s` | **`74.499 s`** / **`56.188 s`** | **`2.671×`** / **`3.046×`** | **`4.716`** / **`6.252`** | `31,436.71 MiB` (`77.55%`) |
| **本地对照：1× RTX 4060** | `[1,523 × 5,718]` | `871 万` | `512` | `12.726 s` | **`4.549 s`** | **`2.80×`** | `0.980` | `8 GB` 笔记本卡稳跑 |

- **跨块前缀缓存命中**：Tier 3（`1m`, `B = 1`）跨块 1-Slot 前缀缓存命中 **`448 / 512`**（精确达到理论极限 `7/8 = 87.5%`）；双缓冲 Pinned DMA 将 Tier 3 加载耗时从 `22.15 s` 降至 **`13.00 s`（`-41.3%`）**。
- **单核基数排序消融（A100）**：仅开启 Gluon Radix Sort（关闭子图复用）在 Tier 1 上即可将计算耗时从 `68.510 s` 压至 `32.881 s`（**`2.084×`**）；单核 `N = 5,718` 实测：`masked` `2.08×–2.25×`、`tied` `2.64×–3.10×`、`spearman` **`2.22×–3.63×`**，全部 `0 spills`。

#### 2.2 双卡 `2× A100` 16 策略 `180,384` 参数组合耐力压测（`v1.7` Stress Audit）

在单一 Ray 会话中连续执行 `S01–S16` 共 **16 类策略、180,384 组参数组合**，总耗时 **`242.32 s`**，**`16/16 PASS`**：

| 策略编号 | 场景与算子特征 | 数据尺度 `[T, N]` | 组合数 `P` | 实测吞吐 | 关键指标 / 稳定性证据 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`S16`** | **10 万参数在线 IC 极限网格** | 日线宽面板 | **`100,000`** | **`6,022.9 combos/s`** | 总耗时 **`16.60 s`**；Driver RSS 增量仅 **`0.95 MiB`**；峰值 VRAM `1,847.27 MiB`；`mmap` 校验 `100,000/100,000` 有限值 |
| **`S04`** | 双均线 + 回撤止损 | 日线宽面板 | 批量网格 | **`2,475.6 combos/s`** | 复杂有状态融合，单/双卡 IC 误差 `0.0` |
| **`S03`** | ATR 动量 | 日线宽面板 | 批量网格 | **`1,935.8 combos/s`** | 对比 TA-Lib 最大误差 `<= 2.07e-5` |
| **`S02`** | RSI + EMA | 日线宽面板 | 批量网格 | **`1,863.4 combos/s`** | 对比 TA-Lib 精度对账通过 |
| **`S08`** | `decay_linear` + `ts_rank` | 日线宽面板 | 批量网格 | **`1,505.0 combos/s`** | 滚动时间序列算子融合 |
| **`S10`** | `cs_winsorize` + `cs_zscore` + `cs_scale` | 日线宽面板 | 批量网格 | **`968.7 combos/s`** | 对比 Pandas 误差 `4.60e-9` |
| **`S14`** | Top-K 停牌锁仓组合回测 | 日线宽面板 | 批量网格 | **`936.7 combos/s`** | 单/双卡 Sharpe 最大误差 `1.33e-15` |
| **`S13`** | 多周期融合（MTF） | `[12,000 × 2,048]` | 批量网格 | **`575.5 combos/s`** | 零未来函数单循环融合 |
| **`S09`** | 双 `cs_rank` 反转网格 | `[1,523 × 5,718]` | `16,384` | **`338.9 combos/s`** | 对比 Pandas 误差 `0.0` |
| **`S12`** | 5 因子暴露截面岭回归中性化（`cs_neutralize`） | 日线宽面板 | 批量网格 | **`67.5 combos/s`** | 全截面矩阵求逆稳定无异常 |
| **`S15a/b/c`** | 5m 高频全市场（MACD / 反转 / `rolling_corr`） | `[73,104 × 5,718]` | 5m 网格 | **`42.4` / `14.9` / `58.2 combos/s`** | `S15a` 峰值分配 `31,895.44 MiB`（安全低于红线） |

- **全程显存与零泄漏监控**：连续 `50 ms` `nvidia-smi` 物理整卡采样（每卡 **`4,844` 次**），双卡物理峰值 **`GPU 0: 33,076 MiB / GPU 1: 33,020 MiB`**（严格低于 `34,000 MiB` 红线）；策略间稳态占存严格锁定在 **`[634.375, 578.375] MiB`**，**零泄漏**。
- **双卡 435 因子库评估（`cluster_eval_factors`, `[1,523 × 5,718]`）**：冷启动全量 `45.96 s`（`9.46 factors/s`）、热缓存 **`17.90 s`**（**`24.31 factors/s`**），峰值 VRAM `2,338.73 MiB`，抽样 20 因子与单卡误差全为 **`0.0`**。

---

### 3. 单卡消费级 GPU 基线（`1× RTX 4060 Laptop 8 GB` + `i9-12900HX`）

没有 A100 也没关系——普通笔记本显卡同样能跑出极高吞吐。

#### 3.1 跨引擎对标与 50,000 Bar 长序列压测（`v1.4.1`）

| 赛道 | 工作负载与尺度 | Sandevistan 实测 | 对标参照 / 显存表现 |
| :--- | :--- | :--- | :--- |
| **赛道 A：长序列网格 E2E** | `[50,000 × 2,048]`, `P = 256` MACD | FP32 **`9.09 s`** / FP64 **`15.47 s`**（误差 `7.45e-09`） | 相对 16 核 VectorBT TA-Lib（`55.84 s`）提速 **`6.15×`**；相对 16 核 KunQuant AOT（`76.46 s`）提速 **`8.42×`**；驻留 VRAM 仅 **`232.84 MiB`** |
| **赛道 B：三周期 MTF** | `[50,000 × 2,048]` | `live` 单循环融合提速 **`1.093×`** | 显存压缩 **`4.00×`**（`live`）/ **`4.60×`**（`closed`） |
| **赛道 C：大窗口滚动** | `[50,000 × 2,048]`, `d = 250` | `rolling_corr` 误差 `2.44e-08`；Van Herk 极值误差 **`0`** | `rolling_corr` 额外工作区 `0 MiB`；Van Herk 后缀工作区 **`64.0 MiB`**（原方案 `1.24 GiB`） |
| **赛道 D：全量 Alpha101** | `[50,000 × 1,024]`, `101` 因子 | 驻留 **`23.39 s`**（E2E `29.70 s`） | `101/101` 零 OOM、零 `inf`、`0 spills` |

#### 3.2 原生多周期降频与 `mmap` 加载（`v1.5.2`，真实 A 股 1m Parquet `28.5 GiB` / `17.86 亿行`）

| 场景 | 原始规模 → 输出面板 | 首次冷加载（含降频、CUDA 上传与缓存） | 二次 `mmap` 缓存命中（零 `polars`） | 峰值主机 RSS |
| :--- | :--- | ---: | ---: | ---: |
| `daily-322` (`freq="1d"`) | 322 天 / `4.15 亿行` → `[322, 5436]` | **`5.624 s`** | **`0.025 s`**（`222×`） | `2,449 MiB` |
| `daily-full` (`freq="1d"`) | 1,523 天 / **`17.86 亿行`** → `[1523, 5718]` | **`26.908 s`**（`6,639 万行/s`） | **`0.249 s`** | **`3,111 MiB`**（零 OOM） |
| `15m cn_a`（单月 16 根/日） | 22 天 / `2,840 万行` → `[352, 5349]` | **`1.174 s`** | — | `1,750 MiB` |
| `60m cn_a`（单月 4 根/日） | 22 天 / `2,840 万行` → `[88, 5349]` | **`0.762 s`** | — | `1,380 MiB` |

#### 3.3 单卡跨因子公共子图复用（`v1.8` Multi-Factor Stage CSE，RTX 4060 8 GB）

| 基准场景 | 因子数 & 面板 | 指标 | `reuse=False`（热态） | `reuse=True`（热态） | 加速比 | Stage 跳过率 | 峰值 VRAM | 逐比特误差 / 泄漏 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`B1` 开源全库** | `435` (`1523×5718`) | `ic + rank_ic` | `15.709 s` (`27.69 /s`) | **`12.752 s`** (**`34.11 /s`**) | **`1.232×`** | **`46.00%`** | `5,004.0 MiB` | **`0 bits`** / **`0 B`** |
| **`B2` 挖掘扩展** | `1,035` (`1024×2048`) | `ic + rank_ic` | `9.705 s` (`106.64 /s`) | **`5.949 s`** (**`173.98 /s`**) | **`1.631×`**（复测 `1.671×`） | **`66.13%`** | `2,918.1 MiB` | **`0 bits`** / **`0 B`** |
| **`B3` 组合回测** | `101` (`1523×5718`) | `ic + long_short` | `3.456 s` (`29.23 /s`) | **`3.162 s`** (`31.94 /s`) | **`1.093×`** | **`14.45%`** | `1,263.9 MiB` | **`0 bits`** / **`0 B`** |

> 💡 凭借跨因子 Stage CSE（跳过 `46%` 重复阶段）与 `WideReturnOrder` 共享收益预排序，单张 **8 GB 笔记本 RTX 4060** 跑完 435 个全市场日线因子仅需 **`12.75 s`**（比 `v1.7` 双 A100 逐因子热态的 `17.90 s` 还快！）。

---

### 4. 双卡 `2× RTX 3090 (24 GB)` 硬件自适应与异构调度前瞻（`codex/v1.9-adaptive-multi-gpu`，开发中）

> ⚠️ **严谨声明**：以下数据来自正在开发中的 `codex/v1.9-adaptive-multi-gpu` 分支在真实远程 **`2× NVIDIA GeForce RTX 3090 (24 GB, sm_86, 82 SMs)`** 上的首轮全尺寸实测。该分支旨在彻底移除 A100/4060 卡型硬编码、引入运行时微校准、WGSS 动态引导派块与异构多卡 HEFT 调度。首轮审计检出 2 项阻塞项（固定 `192 MiB` Online IC 工作区上限压制大显存卡 `S15a/S16` 并行度，以及 PyTorch 2.8 测试属性兼容问题）；两项均已在本地修复（本机全量 `782 passed, 2 skipped`），目前正等待双卡复验后合并入 `main`。

已验证通过的真机能力亮点（全部 `0 spills`、`0` 显存泄漏、IC/RankIC 逐比特 `0.0`）：

| 压测项 | 场景 / 规模（`2× RTX 3090`） | 实测结果 | 核心亮点 |
| :--- | :--- | :--- | :--- |
| **`T1` 运行时微校准** | 自动探测 `sm_86` 排序阈值与 FP64/FP32 比值 | 热校准 `84.9 ms` / 缓存命中 **`0.21 ms`** | 零硬编码自动选出 `rank=(4096,256)`、`spearman=(4097,64)`、`0 spills` |
| **`T2.S01` 日线 MACD** | `8,192` 组合 | 单卡 `54.85 s` → 双卡 **`31.87 s`** | Dispatch 双卡加速 **`1.88×`**，尾差 `12.3 ms` |
| **`T3.S09` 双 `cs_rank`** | `16,384` 组合 | 单卡 `126.35 s` → 双卡 **`67.60 s`** | Dispatch 双卡加速 **`1.95×`**，尾差 `12.7 ms` |
| **`T3.S01 / S14 / S16`** | `static` vs `guided`（WGSS 动态派块） | `S01` 尾差 `198.8 ms → 8.6 ms`；`S14` `32.1 ms → 1.1 ms`；`S16` `60.3 ms → 0.39 ms` | 双卡完工尾延迟收窄 **`23×–30×`**，10 万组合双卡收尾差仅 **`0.39 ms`** |
| **硬件级异构限显存** | 强制限制 GPU1 显存为 GPU0 的 `6%` (`S14`) / `10%` (`B2`) | `S14`: `static 15.16 s → guided 14.55 s`<br>`B2`: `20.18 s → 16.06 s`（dispatch `1.44×`） | **零木桶效应**：GPU0 保持 `B=59` / `2,192 MiB` 缓存，GPU1 自动缩至 `B=35` / `840 MiB` 缓存，零 OOM |
| **`T4.B1 / B2` 多卡 CSE** | 435 开源因子 / 1,035 挖掘因子 | `B1` 冷 `118.67 s → 23.01 s` (**`5.16×`**)<br>`B2` `25.14 s → 13.10 s` (**`1.92×`** E2E / `2.18×` dispatch) | 每卡独立 Belady `FactorStageCache`，Stage 跳过 `49%–64%` |

---

## 🧭 系统架构一览

```mermaid
flowchart LR
    subgraph L1["1. 数据接入与多周期降频层"]
        IO["io.py + _resample_io.py\nCSV/Parquet/目录 · 日期剪枝 · 并行降频 · mmap缓存"]
        EASY["easy.py\nsdv.load() -> MarketData"]
    end

    subgraph L2["2. 惰性表达与图优化层"]
        IR["ir.py + alpha101.py\nExpr / Param / Alpha101"]
        PART["partition.py + lookback.py + _factor_cse.py\nCSE / Stage切分 / 局部性调度 / 跨因子复用"]
        CG["codegen.py + _cuda_graph.py\nTriton源码生成 / CUDA Graph回放"]
    end

    subgraph L3["3. GPU 执行与多卡调度层"]
        RT["runtime.py + host.py + cluster.py\n显存感知自动分块 / Ray 多卡 / 异步 Pinned DMA"]
        TR["ops_triton.py / rolling_triton.py\ncross_triton.py / timeframe.py\nGluon Radix Sort / Van Herk / 重锚定 / MTF融合"]
    end

    subgraph L4["4. 评估、回测与报告层"]
        EV["eval.py + _factor_metrics.py\n在线 Pearson IC / 共享排序 Spearman Rank IC"]
        BT["backtest.py + _backtest_triton.py + _strategy_report.py\n停牌锁仓组合回测 / 换手扣费 / 双语报表"]
    end

    IO --> EASY --> IR --> PART --> CG --> RT --> TR --> EV --> BT
```

### 仓库目录导航
- `sandevistan/` — 核心引擎源码（IR、图切分、Triton/Gluon 代码生成与核函数、在线评估、组合回测、Ray 多卡调度）
- `examples/` — 端到端量化策略与三维网格搜索示例
- `tests/` — 全量单元测试、精度对账、多卡与回归测试套件（`pytest -q tests/`）
- `benchmarks/` — 单卡、双卡、50k 长序列与压力测试基准脚本

---

## ⚠️ 当前已知边界与实用提醒

本着工程透明原则，以下是你在生产/研究中使用前值得了解的当前限制（也欢迎通过 Issue / PR 一起补齐）：

1. **原始价格复权**：`sdv.load()` 默认加载原始行情字段，尚未内置 `adj_factor` 自动前复权；用于跨日实盘研究前，请先对 OHLC 应用前复权因子。
2. **对称交易掩码**：当前 `backtest` 支持对称布尔掩码 `tradable_mask`（适用于停牌锁仓），尚未原生区分 A 股非对称涨跌停（涨停可卖不可买 / 跌停可买不可卖）。
3. **动态窗口参数**：`sdv.delay` / `sdv.shift` 与 `rolling_*` 的窗口长度目前需要静态整数（标量参数与阈值均支持 `sdv.param(...)`）。
4. **少数算子待补齐**：`rolling_quantile` 尚未原生实现（对应 Qlib Alpha158 中 10 个 `QTLU/QTLD` 因子）。
5. **Triton 版本要求**：当前宽截面 Gluon 排序核依赖 `triton >= 3.6`。

---

<div align="center">

**觉得有意思？点个 ⭐ Star，拉下来在你的显卡上跑一把，顺手把遇到的 Bug 或奇思妙想扔进 Issues！**

</div>
