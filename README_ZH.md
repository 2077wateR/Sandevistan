<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="./assets/hero-light.svg">
  <img alt="SANDEVISTAN — Lazy GPU Factor Graph Compiler & Backtest Engine" src="./assets/hero-light.svg" width="100%">
</picture>

<br />

[English](./README.md) &nbsp;·&nbsp; **简体中文**

<br />

[![Python](https://img.shields.io/badge/Python-%E2%89%A53.10-FCEE0A?style=flat-square&labelColor=05050A&logo=python&logoColor=FCEE0A)](#install)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8%20to%202.15-FF003C?style=flat-square&labelColor=05050A&logo=pytorch&logoColor=FF003C)](#install)
[![Triton](https://img.shields.io/badge/Triton-3.4%20to%203.9-00F0FF?style=flat-square&labelColor=05050A&logo=nvidia&logoColor=00F0FF)](#install)
[![Factor Zoo](https://img.shields.io/badge/Factor%20Zoo-435%2F435%20PASS-FCEE0A?style=flat-square&labelColor=05050A)](#benchmarks)
[![Multi-GPU](https://img.shields.io/badge/2%C3%97%20A100-7.93B%20CELLS%2FS-00F0FF?style=flat-square&labelColor=05050A)](#a100-benchmarks)
[![License](https://img.shields.io/badge/LICENSE-MIT-FF003C?style=flat-square&labelColor=05050A)](./LICENSE)

<br />

**给量化研究装上斯安威斯坦** —— 在别人 CPU 风扇刚起飞的一瞬间，让你的单卡与多卡 GPU 把全市场因子和十万组参数直接跑穿。

<br />

**[宣传片](#trailer)** &ensp;·&ensp; **[工作台](#studio)** &ensp;·&ensp; **[安装](#install)** &ensp;·&ensp; **[快速上手](#quickstart)** &ensp;·&ensp; **[API](#api-reference)** &ensp;·&ensp; **[特性](#why)** &ensp;·&ensp; **[架构](#architecture)** &ensp;·&ensp; **[实测数据](#benchmarks)** &ensp;·&ensp; **[反馈](#community)**

</div>

<a id="trailer"></a>

https://github.com/user-attachments/assets/db204672-33ae-4ddd-afaf-be81d5ebc6ab

<div align="center">

**48 秒宣传片** · 点击扬声器开启声音 · [下载原片（1080p60，46 MB）](https://github.com/2077wateR/Sandevistan/raw/refs/heads/media/Sandevistan.mp4) · [静音预览与测试说明](https://github.com/2077wateR/Sandevistan/blob/media/README.md)

</div>

<a id="studio"></a>
## Sandevistan Studio

在本机浏览器中打开策略工作台，编写因子、选择 GPU 并运行回测。界面支持简体中文、英语、日语和韩语。下面用内置「模拟市场」中的 160 个标的，比较同一组参数在不同年份的表现。

从 `main` 源码启动新版 Studio，打开 [AI 助手](./studio/README.md#ai-助手)，输入 `/skills` 查看可用技能。输入 `/backtest` 可预览当前策略的回测设置，确认后再运行。要用 [RD-Agent 研究新策略](./studio/README.md#聊天里的-rd-agent-工具)，请先配置模型 API，再核对研究时段、预算和显卡。确认后，Studio 会回测候选因子，并用独立的留出期检验入围策略。

[从源码启动](#install) · [工作台指南](./studio/README.md) · [Windows 和 Linux 预览版安装包](https://github.com/2077wateR/Sandevistan/releases/tag/v1.7.0-preview.1) · [多卡并行设置](./studio/README.md#本机和远程显卡一起回测)

### 运行参数网格

选择「量价反转策略」，保留默认的 12 组参数。在「设置时段」里选定 2024-01-02 至 2025-12-31，点击「按年添加 → 应用区间」，再点「运行回测」。工作台会分别计算完整区间、2024 年和 2025 年，共 **36 次回测**。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/workbench-mobile-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: light)" srcset="./assets/studio/workbench-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/workbench-dark.png">
  <img src="./assets/studio/workbench-light.png" alt="量价反转策略的因子编辑器、12 组参数和 2024 年的策略收益与等权基准曲线" width="100%">
</picture>

### 用热图选参数

在「参数热图」中选择 2024 年，固定 `weight = 0.4`，比较不同 `window` 和 `period` 下的夏普比率。点左上角的 `#02`，上方曲线就会切换到这组参数。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/heatmap-mobile-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: light)" srcset="./assets/studio/heatmap-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/heatmap-dark.png">
  <img src="./assets/studio/heatmap-light.png" alt="2024 年夏普比率热图，选中的 #02 组合使用 3 日反转窗口、10 日均量和 0.4 的权重" width="100%">
</picture>

### 对比不同年份

打开「时段对比」，保持 `#02` 不变。这次模拟中，同一组参数在 2024 年的累计收益为 **+6.69%**，在 2025 年为 **−13.55%**。各时段独立建仓和结算，点击「导出 CSV」可保存全部 36 行结果。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/periods-mobile-dark.png">
  <source media="(max-width: 600px) and (prefers-color-scheme: light)" srcset="./assets/studio/periods-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/periods-dark.png">
  <img src="./assets/studio/periods-light.png" alt="时段对比表列出 #02 在完整区间和两个年度的收益、夏普比率、最大回撤和胜率" width="100%">
</picture>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="why"></a>
## <img src="https://api.iconify.design/lucide/zap.svg?color=%23eab308&width=22&height=22" width="22" height="22" align="absmiddle" /> 01 · 为什么装上 Sandevistan？

在夜之城，慢一拍就会丢命；在量化研究里，慢一拍就会错过整段行情。传统研究流程最容易卡死在三个瓶颈上：

- 因子公式明明就几行，一跑到 **几千只标的 × 几万根 Bar × 上万组参数**，CPU 跑半小时还没吐出结果；
- 裸写 GPU 张量计算，中间三维矩阵一物化就直接炸穿显存 **OOM**；
- 手搓 CUDA / C++ 算子，改一个公式就要重编译、调构建链、排查隐蔽的精度漂移。

**Sandevistan** 是为中高频与日频量化研究打造的 **GPU 惰性因子计算图编译与向量化回测引擎**。接上你自己的 CSV / Parquet 行情数据，像写 NumPy / Pandas 一样写表达式，其余超频工作全部交给底层义体：

- <img src="https://api.iconify.design/lucide/cpu.svg?color=%2300c8d7&width=18&height=18" width="18" height="18" align="absmiddle" /> **惰性计算图 + Triton 算子融合**：自动公共子表达式消除（CSE）、图切分与动态 Triton / Gluon 核生成，**零 C++ / NVCC 编译依赖**，编译产物跨尺寸直接复用。
- <img src="https://api.iconify.design/lucide/gauge.svg?color=%23ff003c&width=18&height=18" width="18" height="18" align="absmiddle" /> **在线归约 + 显存精准控盘**：大规模参数网格直接在线归约 Pearson IC，不物化巨型三维中间张量；**8 GB 笔记本 GPU** 也能零 OOM 跑穿全市场。
- <img src="https://api.iconify.design/lucide/database.svg?color=%23eab308&width=18&height=18" width="18" height="18" align="absmiddle" /> **一行接入自有行情 + 原生降频**：**sdv.load()** 原生支持 CSV / Parquet 目录自动对齐、日期剪枝、多周期并行降频与 mmap 秒级二次缓存。
- <img src="https://api.iconify.design/lucide/server.svg?color=%2300c8d7&width=18&height=18" width="18" height="18" align="absmiddle" /> **跨因子复用 + 多卡无缝扩展**：批量评估数百上千因子自动共享公共阶段（逐比特 **0.0** 误差）；通过 Ray Core 无缝扩展多卡（无需 NVLink）。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="architecture"></a>
## <img src="https://api.iconify.design/lucide/layers.svg?color=%2300c8d7&width=22&height=22" width="22" height="22" align="absmiddle" /> 02 · 系统架构

从你本地的 CSV / Parquet 行情目录出发，经惰性表达式编译与 Triton 算子融合，直达单卡 / 多卡 GPU 执行与策略输出：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/architecture-light.svg">
    <img src="./assets/architecture-light.svg" alt="Sandevistan 系统全景架构图" width="100%">
  </picture>
</p>

> 更多分层设计、Ray 双卡部署拓扑、网格搜索流转与模块依赖图，请查看完整 [**架构图集**](./docs/architecture.md)。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="install"></a>
## <img src="https://api.iconify.design/lucide/terminal.svg?color=%23ff003c&width=22&height=22" width="22" height="22" align="absmiddle" /> 03 · 环境要求与安装

- **硬件规格**：支持 CUDA 的 NVIDIA GPU（已在消费级 RTX 4060 8 GB、RTX 3090 24 GB 与数据中心 A100-SXM4-40GB 实测）
- **Linux x86-64**　Python ≥ 3.10 · NumPy ≥ 1.24 · `torch>=2.8,<2.16` · `triton>=3.4,<3.10`
- **[原生 Windows x64 预览版](./docs/windows.md)**　推荐 Python 3.12、PyTorch 2.11.0+cu128 和 `triton-windows==3.6.0.post26`。无需 WSL。Windows 10 上的 RTX 2080 Ti 已通过安装自检、Studio 回测及与 Linux 双向协作的 GPU 测试。SM 7.5 属于实验支持。[Windows 预览版测试](https://github.com/2077wateR/Sandevistan/releases/tag/v1.7.0-preview.1)中，同机两张 RTX 2080 Ti 按两种顺序运行，52 组参数的结果均与单卡一致。

在项目根目录打开 PowerShell。第一行会安装依赖并检查第 0 号显卡。第二行启动 [Studio 工作台](./studio/README.md)，随后即可打开[本机页面](http://127.0.0.1:8796/)。从源码首次启动 Studio 需安装 Node.js 24 和 npm。使用自行构建的离线包时，第一行改用 `.\install-offline.cmd`。

```powershell
.\install-windows.cmd
.\studio\start.cmd
```

有两张可见显卡时，可用 `.\.venv\Scripts\python.exe -m sandevistan.check --devices 0 1` 同时检查两张卡。

在 Linux 上使用原有安装方式。

> [!NOTE]
> **如何选择 Triton 版本？**
> 请使用 PyTorch 在 Linux x86-64 上指定的 Triton 版本。Triton 3.4 和 3.5 上使用实验性排序回退，绕过 Gluon 的基数与双调排序，可能增加显存用量和耗时。

[查看可用的 PyTorch 和 Triton 配对](./docs/compatibility.md)。使用 [RemoteGPU](./docs/remote-grid.md) 可将参数网格分给本机 GPU 和一台或多台有 NVIDIA 驱动的可信 SSH 主机。

```bash
git clone https://github.com/2077wateR/Sandevistan.git
cd Sandevistan

# 推荐：基础 GPU 引擎 + 本地 CSV/Parquet 加载与原生降频（polars）
pip install -e ".[io]"

# 如需多卡 Ray 分布式扩展
pip install -e ".[io,cluster]"
```

在 Linux 上从源码启动 Studio 还需 Node.js 24 和 npm。在仓库根目录执行 `./studio/start.sh`，然后打开[本机工作台](http://127.0.0.1:8796/)。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="quickstart"></a>
## <img src="https://api.iconify.design/lucide/rocket.svg?color=%23eab308&width=22&height=22" width="22" height="22" align="absmiddle" /> 04 · 如何使用：接入你自己的行情数据

Sandevistan 原生面向用户本地的 **CSV / Parquet 行情数据**，无需手动把长表透视成二维矩阵。

### 你的数据长什么样都能直接接？

- **路径形式全兼容**：单个 Parquet / CSV 文件、目录（自动递归扫描，按日期文件名如 2024-01-02.parquet 或 20240102.parquet 自动剪枝）、通配符（如 my_data/*.parquet）或路径列表。
- **长表结构极简**：只需包含 **时间列**、**标的代码列** 和 **量价字段**（open / high / low / close / volume / amount）：
  - 时间列默认自动识别 **trade_time**、**datetime**、**timestamp**、**date** 中的首个匹配列；
  - 成交量列自动兼容 **vol → volume**；
  - 按单标的分文件存放的 CSV 若缺少代码列，自动取**文件名**作为标的代码；
  - 任意自定义列名，通过 **column_map={"你的列名": "标准名"}** 一行映射即可。

### 场景 1：接入自有行情 → 写因子 → 一行 GPU 回测

```python
import sandevistan as sdv

# 1. 加载你自己的 CSV / Parquet 文件或目录
#    源数据为分钟线时传 freq="1d"（或 "15m" / "60m"）即可边读边并行降频，
#    并自动落盘 mmap 二次缓存，下次启动秒开
data = sdv.load(
    "path/to/your_market_data",
    column_map={"ts": "date", "symbol": "code", "turnover": "amount"},  # 列名标准时可省略
    freq="1d",                        # 源数据已是目标频率时设为 None
    session="cn_a",                   # A 股分钟降频按交易时段对齐；其他市场用默认 "calendar"
    start_date="2022-01-01",
    end_date="2025-01-01",
    price_mode="close_to_close",      # 自动生成未来收益标签 data.fwd_ret
    cache_dir=".sdv_cache",
)

# 2. 像写 NumPy 一样写惰性因子表达式（直接用 data.close / data.volume / data["amount"]）
ret_20 = data.close / sdv.delay(data.close, 20) - 1.0
liquid = sdv.where(sdv.ge(data.amount, 5e7), ret_20, float("nan"))
factor = -sdv.cs_rank(liquid)

# 3. GPU 组合回测（自动启用 data.tradable_mask 停牌锁仓并扣除换手费率）
report = sdv.quick_backtest(
    factor,
    data,
    start="2022-06-01",               # 留出前段做因子预热；不写则自动按 lookback 跳过
    end="2025-01-01",
    mode="top_k",                     # 支持 "top_k" | "quantiles" | "long_short"
    top_k=30,
    rebalance_every=5,
    fee_rate=0.001,
)
report.show()                         # 控制台打印中英双语绩效表（含前后半段稳定性拆解）
nav_df = report.to_dataframe()        # 导出 pandas DataFrame（net_return / turnover / nav / cum_pnl）
```

### 场景 2：在自有数据上扫大规模参数网格（sdv.grid_search）

用 **sdv.param("参数名")** 声明待扫参数，交给 **sdv.grid_search()** 自动完成显存分块控盘与在线 IC 融合：

```python
import itertools
import sandevistan as sdv

data = sdv.load("path/to/your_daily_data.parquet", start_date="2021-01-01")

# 用 sdv.param() 声明参数化因子（MACD 柱状图）
_, _, hist = sdv.macd(
    data.close,
    fast=sdv.param("fast"),
    slow=sdv.param("slow"),
    signal=sdv.param("signal"),
)

# 组装按组合对齐的参数字典（MACD 需满足 fast <= slow）
combos = list(itertools.product([6, 8, 12, 16], [20, 26, 36, 52], [5, 7, 9, 12]))
params = {
    "fast": [f for f, _, _ in combos],
    "slow": [s for _, s, _ in combos],
    "signal": [q for _, _, q in combos],
}

# 同时输出 IC 与 Top-30 组合回测绩效（支持自定义多时间切片）
res = sdv.grid_search(
    hist,
    params,
    data.fwd_ret,
    metrics=("ic", "top_k"),
    portfolio_config=sdv.PortfolioConfig(mode="top_k", top_k=30, rebalance_every=5, fee_rate=0.001),
    tradable_mask=data.tradable_mask,
    config=sdv.CompileConfig(compute_dtype="float32"),
)

icir = res.ic_slices["all"].icir                  # shape: [P]
sharpe = res.portfolio.summary["all"].sharpe      # shape: [P]
```

### 场景 3：批量评估因子库 & 多卡无缝超频

```python
import sandevistan as sdv

# 1) 单卡一次评估一批因子（自动启用跨因子 Stage CSE + 共享收益排序，逐比特无损加速）
data = sdv.load("path/to/your_daily_data.parquet")
my_factors = {
    "rev_10": lambda d: -sdv.cs_rank(d.close / sdv.delay(d.close, 10) - 1.0),
    "rsi_14": lambda d: -sdv.rsi(d.close, 14),
    "vol_price": lambda d: -sdv.rolling_corr(d.close, d.volume, 20),
}
eval_res = sdv.eval_factors(
    my_factors,
    data.fwd_ret,
    data=data,
    metrics=("ic", "rank_ic"),
)

# 2) 多卡参数网格搜索（直接传数据目录 + load_kwargs，无需主进程提前加载）
cluster_grid = sdv.cluster_grid_search(
    lambda d: sdv.macd(d.close, fast=sdv.param("fast"), slow=sdv.param("slow"), signal=sdv.param("signal"))[2],
    params={"fast": [6, 8, 12, 16], "slow": [20, 26, 36, 52], "signal": [5, 7, 9]},
    data_source="path/to/your_market_data",
    load_kwargs={"freq": "1d", "session": "cn_a", "start_date": "2020-01-01"},
    metrics=("ic",),
    num_gpus=2,
)

# 3) 多卡批量评估内置 101 个 Alpha101（或你的自定义因子字典）
cluster_zoo = sdv.cluster_eval_factors(
    sdv.ALPHA101,
    data_source="path/to/your_market_data",
    load_kwargs={"freq": "1d", "start_date": "2020-01-01"},
    metrics=("ic", "rank_ic"),
    num_gpus=2,
)
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="api-reference"></a>
## <img src="https://api.iconify.design/lucide/book-open.svg?color=%2300c8d7&width=22&height=22" width="22" height="22" align="absmiddle" /> 05 · 常用函数、模式与默认参数速查

### 1. 数据接入：sdv.load(...) → MarketData

返回 **MarketData** 对象，可直接访问 data.dates、data.codes、data.close（或 data["字段名"]）、data.fwd_ret、data.tradable_mask、data.annual_periods。

| 参数 | 默认值 | 可选模式 / 说明 |
| :--- | :--- | :--- |
| **sources** | *(必填)* | 单个 CSV / Parquet 文件、目录路径（递归扫描）、glob 通配符或路径列表 |
| **fields** | ("open", "high", "low", "close", "volume", "amount") | 需要加载的数值字段；缺失字段自动跳过，标签价格与成交量会自动内部读取 |
| **date_col** | None | 时间列名；None 时自动探测 trade_time / datetime / timestamp / date |
| **code_col** | "code" | 标的代码列名；单标的 CSV 缺此列时自动用文件名作为代码 |
| **column_map** | None | 源列名 → 标准名映射字典，如 {"ts": "date", "vol": "volume"}；为 None 时自动兼容 vol |
| **freq** | None | 目标降频周期，如 "5m" / "15m" / "60m" / "1d"；None 保留原始频率 |
| **session** | "calendar" | 自然时间分箱。cn_a 使用上海本地时间，日内保留 09:25–11:30 和 13:00–15:00，开盘集合竞价归入首桶 |
| **agg_map** | None | 降频自定义聚合规则，可选 first / max / min / last / sum / mean |
| **start_date / end_date** | None | 按记录时间过滤，包含起止日的全部记录 |
| **date_partitioned** | False | 仅在文件严格按日分区时启用文件名剪枝 |
| **fwd_horizon** | 1 | 未来收益标签跨度（Bar 数） |
| **price_mode** | "close_to_close" | 收益口径：**close_to_close**（收盘到收盘）或 **next_open_to_open**（次日开盘到开盘） |
| **cache_dir** | ".sdv_cache" | mmap 缓存目录（命中时零 polars 秒开）；设为 None 关闭缓存 |
| **device** | "cuda" | 目标设备，如 "cuda"、"cuda:0" 或 "cpu" |

---

### 2. 回测与组合配置：sdv.quick_backtest(...) / sdv.PortfolioConfig

#### sdv.quick_backtest(signal, data, ...) → StrategyReport

| 参数 | 默认值 | 可选模式 / 说明 |
| :--- | :--- | :--- |
| **signal** | *(必填)* | 惰性 Expr、CUDA Tensor 或 NumPy 数组，形状 [T, N] |
| **data** | *(必填)* | sdv.load() 返回的 MarketData |
| **start / end** | None | 回测起止日期；start 为 None 时自动按 lookback 跳过预热期并从首个有效截面开仓 |
| **end_mode** | "settled" | 屏蔽截止日后结算的收益。设为 "signal" 保留按信号日归属的标签 |
| **return_mode** | "daily" | 逐行计收益。多期标签要求 "rebalance" 且 rebalance_every 等于 fwd_horizon |
| **mode** | "top_k" | 组合构建模式：<br>• **top_k**：等权做多得分最高的前 top_k 只（或前 top_pct 比例）<br>• **quantiles**：等分 quantiles 组并额外输出多空对冲 Q_top − Q_01<br>• **long_short**：按 quantiles 仅输出多空组合 |
| **top_k** | 30 | top_k 模式下的持股数量（传入 top_pct 时会被替代） |
| **top_pct** | None | top_k 模式下的头部选股比例，范围 (0, 1]（如 0.1 表示前 10%） |
| **quantiles** | 10 | quantiles / long_short 模式下的分层组数（≥ 2） |
| **rebalance_every** | 1 | 调仓周期（每 k 根 Bar 调仓一次）；停牌期间自动锁仓不强行换手 |
| **fee_rate** | 0.001 | 单边换手费率（0.001 即千分之一） |
| **annual_periods** | None | 年化周期数；None 自动继承 data.annual_periods（日线默认 252） |
| **split_half** | True | 自动在报表中附带「前半段 / 后半段」样本稳定性拆解 |
| **slices** | None | 自定义统计切片，如 {"2024": ("2024-01-01", "2024-12-31")} |
| **compute_dtype** | "float32" | 执行精度：**float32**（极速）或 **float64**（高精度） |

> 报表对象 **StrategyReport** 提供 **report.show(digits=2)**、**report.to_dataframe()** 与 **report.metrics**（含 annual_return / annual_vol / sharpe / max_drawdown / calmar / avg_turnover / win_rate）。

#### 底层组合配置 sdv.PortfolioConfig(...)（供 grid_search / eval_factors / backtest 共用）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| **mode** | "quantiles" | 可选 **quantiles** / **long_short** / **top_k** |
| **quantiles** | 5 | 分层组数（≥ 2） |
| **top_k / top_pct** | None / None | 仅在 top_k 模式下二选一使用 |
| **rebalance_every** | 1 | 调仓间隔 Bar 数 |
| **fee_rate** | 0.001 | 换手交易费率 |
| **annual_periods** | 252 | 年化周期基数 |
| **return_mode** | "daily" | 收益记录模式：**daily**（逐 Bar 盯市）或 **rebalance**（调仓期口径） |

---

### 3. 因子执行、编译配置、网格搜索与多因子合成

| 函数 / 配置类 | 常用参数与默认值 | 模式与关键行为说明 |
| :--- | :--- | :--- |
| **sdv.compute** | (exprs, *, config=None, use_cuda_graph=None) | 编译并计算单个或多个表达式，返回 float32 CUDA Tensor；use_cuda_graph=True 开启静态形状 Graph 回放 |
| **sdv.CompileConfig** | compute_dtype="float64", block_n=128, pointwise_block=1024, fuse_epilogues=True, fuse_online_ic="auto", use_cuda_graph=False, locality_first=True, reuse_param_subgraphs=True | 精细控制融合精度、在线 IC 触发策略、局部性显存调度与参数子图复用；大规模探索推荐 float32 |
| **sdv.grid_search** | (expr, params, forward_returns, *, metrics=("ic",), slices=None, param_chunk_size="auto", config=None, warmup_bars=None, fuse_online_ic=None, portfolio_config=None, tradable_mask=None, aligned_params=False, dates=None) | metrics 支持任意组合：ic / rank_ic / portfolio / long_short / top_k；auto 分块根据空闲显存与 SM 数自动决策，纯 Pearson IC 压力下自动启用在线融合避免 OOM |
| **sdv.eval_factors** | (factors, forward_returns, *, data=None, metrics=("ic", "rank_ic"), slices=None, dates=None, warmup_bars=None, config=None, portfolio_config=None, tradable_mask=None, reuse_factor_stages="auto", cache_vram_mb=None, vram_safety_margin_mb=None) | 批量评估命名因子字典；reuse_factor_stages="auto" 自动开启跨因子公共阶段 CSE 与共享收益排序 |
| **sdv.cs_ic** | (x, fwd_ret, method="spearman") | 独立计算逐截面 IC；method 可选 **spearman**（默认）或 **pearson** |
| **sdv.combine_factors** | (factors, fwd_ret=None, *, method="icir", win=60, lag=None, shrinkage=0.1, min_periods=None) | 多因子合成，严格滞后防未来函数；method 支持 **equal**（等权）、**ic**（滚动 IC）、**icir**（默认）、**max_icir**（带收缩协方差最优 ICIR 权重） |

直接传入 load 返回的 data.fwd_ret 时，IC 权重默认滞后 h 行，次开盘标签滞后 h + 1 行。外部或变换后的张量可能没有标签信息，请显式传入安全的 lag。等权合成不读取标签。

---

### 4. 多卡分布式调度：sdv.cluster_grid_search & sdv.cluster_eval_factors

| 参数 | 默认值 | 可选模式 / 说明 |
| :--- | :--- | :--- |
| **data_source** | *(必填)* | CSV / Parquet 文件或目录路径（配合 load_kwargs），或内存面板字典 |
| **load_kwargs** | None | 透传给 sdv.load 的参数字典（如 {"freq": "1d", "start_date": "2020-01-01"}） |
| **num_gpus** | Ray 默认为 2，直连时自动推断 | 显式指定时须等于所选本机卡数加远端目标数。 |
| **local_devices** | None | 仅参数网格可用。传入 `[0, 1]` 直接使用本机两张卡，可与 `remote_gpu` 组合，无需 Ray。 |
| **remote_gpu** | None | 仅参数网格可用。传入一个 [RemoteGPU](./docs/remote-grid.md) 或目标列表，可使用 Linux、WSL 2 或原生 Windows 远端，无需 Ray。可信的 Linux、WSL 和原生 Windows 节点可用 `RemoteGPU(..., cache=True)` 保留行情和内核，支持增量同步。 |
| **metrics** | ("ic",) | 与 grid_search 一致（ic / rank_ic / portfolio / long_short / top_k） |
| **micro_batch_size** | None | 单次派发微批大小；None 时按各卡显存与算力自动决策 |
| **scheduling** | "guided" | `cluster_grid_search` 默认按速度动态分批。**static** 均分连续区间。有 `remote_gpu` 时可选 **auto**，在 SSH 连接前估算开销，跳过预计无法加速的远端。 |
| **reuse_factor_stages** | True | 仅 cluster_eval_factors：开启每卡独立的跨因子 Stage 复用缓存 |
| **out_memmap_path** | None | 指定 .npy 路径将超大网格汇总流式落盘（支持 mmap 零拷贝读取） |
| **placement** | "auto" | Ray 调度策略，默认 auto（本地无卡时自动跨节点调度） |

---

### 5. 内置量化算子一览（60+ 算子 + Alpha101）

<details>
<summary><strong>点击展开全部内置算子分类清单</strong></summary>

| 分类 | 可用算子 |
| :--- | :--- |
| **基础与逻辑** | abs, exp, log, sqrt, power, signedpower, sign, maximum, minimum, where, eq, ne, gt, ge, lt, le, logical_and, logical_or, logical_not, ffill, cummax |
| **时间位移与有状态指标** | delay, shift, diff, pct_change, ema, ewm_mean, ewm_std, ewm_var, rsi, macd, trange, atr, bbands, drawdown |
| **滚动窗口算子** | rolling_sum, rolling_mean, rolling_std, rolling_prod, rolling_max, rolling_min (Van Herk O(1)), rolling_corr, rolling_cov (重锚定 O(1)), ts_rank, ts_argmax, ts_argmin, decay_linear |
| **宽截面算子** | cs_rank (支持 ties="first" / "average"), cs_demean, cs_zscore, cs_winsorize, cs_scale, cs_neutralize (岭回归中性化) |
| **多周期工具** | build_timeframe_index, resample_ohlcv, resample_series, align_to_base (mtf_mode="closed" / "live") |
| **内置因子库** | sdv.ALPHA101（全部 101 个 WorldQuant Alpha101 因子函数字典） |

</details>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="community"></a>
## <img src="https://api.iconify.design/lucide/git-pull-request.svg?color=%23ff003c&width=22&height=22" width="22" height="22" align="absmiddle" /> 06 · 欢迎上手折腾！来提 Bug、吐槽、聊优化

> [!TIP]
> 义体装上去才知道哪根线会过载。欢迎把你自己的真实行情、奇葩因子和手头显卡丢进来猛操一顿，把所有 Bug 和优化灵感砸进 **Issues / PRs**！

### <img src="https://api.iconify.design/lucide/bug.svg?color=%23ff003c&width=18&height=18" width="18" height="18" align="absmiddle" /> 最欢迎的 Bug 反馈

- **数值对账偏差**：因子计算或回测结果与 NumPy / Pandas / TA-Lib 存在异常差异，或 NaN / ±Inf / 平局 / 停牌掩码边界问题；
- **显存与 OOM**：在特定卡型或大规模 [T, N, P] 尺寸下出现意外 OOM 或显存释放异常；
- **硬件与环境兼容**：RTX 30/40/50、A100/H100/L40S、多卡异构或不同 PyTorch / Triton 版本报错。

### <img src="https://api.iconify.design/lucide/sparkles.svg?color=%23eab308&width=18&height=18" width="18" height="18" align="absmiddle" /> 期待的优化方向与 PR

- **算子补齐**：原生 GPU rolling_quantile（补全 Qlib Alpha158 剩余 10 个因子）、delay / rolling_* 动态参数窗口；
- **实盘真实度**：A 股非对称涨跌停掩码（buyable_mask / sellable_mask）、原生复权因子、基准超额与 Walk-Forward 滚动验证；
- **体验与生态**：超宽截面排序（N > 8,192）、旧版 Triton 优雅回退、交互式 HTML Tear Sheet。

> 提 Issue 时附上你的 **GPU 型号与显存**、PyTorch / Triton / Python 版本、数据维度 [T, N, P] 与最小复现代码，能帮我们秒速定位根因。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<a id="benchmarks"></a>
## <img src="https://api.iconify.design/lucide/bar-chart-3.svg?color=%2300c8d7&width=22&height=22" width="22" height="22" align="absmiddle" /> 07 · 严谨实测性能与双卡遥测数据

> [!IMPORTANT]
> 以下所有数据均来自真实 GPU 硬件运行与独立审计记录（锁定源码 SHA-256、核验寄存器零溢出 0 spills、物理显存峰值与独立 Oracle 精度对账），不含任何理论估算。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/metrics-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/metrics-light.svg">
    <img src="./assets/metrics-light.svg" alt="Sandevistan 核心实测指标卡片" width="100%">
  </picture>
</p>

### <img src="https://api.iconify.design/lucide/shield-check.svg?color=%23eab308&width=18&height=18" width="18" height="18" align="absmiddle" /> 1. 因子精度与稳定性验证概览

| 验证维度 | 覆盖范围 | 实测结论 |
| :--- | :--- | :--- |
| **开源因子全库精度对账** | WorldQuant Alpha101 (101/101) + Qlib Alpha158 (148/158，10 项分位数算子未实现) + GTJA Alpha191 (186/191)，均以 FP64 + FP32 双精度对比纯 NumPy / Pandas 参考实现 | **435 / 435 全数通过**；870 次执行全部 **0 spills**；有限值掩码一致率 **1.000000**；正常域最大误差（FP64 / FP32）：Alpha101 8.88e-16 / 3.05e-5、Alpha158 5.44e-6 / 9.97e-7、Alpha191 7.63e-6 / 3.05e-5 |
| **跨因子 CSE 逐比特等价** | 435 开源因子（FP64 / FP32）+ 200 随机复杂表达式（含 1 MiB 极限缓存驱逐） | 开启 vs 关闭跨因子 Stage 复用：**0 bits 差异**、0 新增核、0 spills、0 bytes 显存泄漏 |
| **随机表达式差分压力验证** | 覆盖全部 52 类算子与 1..5,718 共 9 种截面宽度，三路比对（纯 NumPy 解释器 vs 优化全开 vs 优化全关） | **709 / 709 通过**；优化开/关逐比特一致；所有排序核 **0 spills**；显存增长 **0 bytes** |

---

<a id="a100-benchmarks"></a>
### <img src="https://api.iconify.design/lucide/server.svg?color=%23ff003c&width=18&height=18" width="18" height="18" align="absmiddle" /> 2. 双卡 2× NVIDIA A100-SXM4-40GB 实测数据

**硬件与软件环境**：2× NVIDIA A100-SXM4-40GB（sm_80，单卡 108 SMs / 40,536 MiB VRAM，卡间拓扑 PHB **无 NVLink**），Python 3.12.3，PyTorch 2.11.0+cu128，Triton 3.6.0，Ray 2.61.0。

#### 全市场宽度（N = 5,718）三档反转网格演进对比（v1.6.0 → v1.7.0）

工作负载：含 2× 宽截面排序（average tie）+ 3 切片 Pearson IC（FP32）。v1.7.0 叠加参数子图复用（Partial-Param CSE + 1-Slot 前缀缓存）、纯 Gluon 4-bit LSD 基数排序（0 spills）与双缓冲异步 Pinned DMA。

| 压测档位 | 数据尺度 [T, N] | 单面板单元数 | 网格规模 P | v1.6.0 E2E / 计算 | v1.7.0 E2E / 计算 | 提速比 (E2E / 计算) | v1.7 有效吞吐 (B cells/s) | v1.7 峰值 VRAM (占 40,536 MiB) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| **Tier 1 · 6 年日线** | 1,523 × 5,718 | 871 万 | 16,384 | 73.880 s / 68.510 s | **23.571 s** / **17.988 s** | **3.134×** / **3.809×** | **6.053** / **7.932** | 17,336.56 MiB (42.77%) |
| **Tier 2 · 6 年 5m** | 73,104 × 5,718 | 4.18 亿 | 512 | 121.239 s / 103.229 s | **51.692 s** / **31.556 s** | **2.345×** / **3.271×** | **4.140** / **6.782** | 25,534.90 MiB (62.99%) |
| **Tier 3 · 2 年 1m** | 120,000 × 5,718 | 6.86 亿 | 512 | 198.971 s / 171.126 s | **74.499 s** / **56.188 s** | **2.671×** / **3.046×** | **4.716** / **6.252** | 31,436.71 MiB (77.55%) |
| **单卡对照 · RTX 4060** | 1,523 × 5,718 | 871 万 | 512 | 12.726 s | **4.549 s** | **2.80×** | 0.980 | 8 GB 笔记本卡稳跑 |

- **缓存与异步传输收益**：Tier 3（1m）跨块 1-Slot 前缀缓存命中 **448 / 512**（精准达到理论极限 87.5%）；双缓冲 Pinned DMA 将面板加载耗时从 22.15 s 降至 **13.00 s（−41.3%）**。
- **单核基数排序消融（A100）**：仅开启 Gluon Radix Sort 在 Tier 1 即贡献 **2.084×** 计算提速（68.510 s → 32.881 s）；单核 N = 5,718 实测提速：masked 2.08×–2.25×、tied 2.64×–3.10×、spearman **2.22×–3.63×**，全部 **0 spills**。
- **双卡 435 因子库评估（1,523 × 5,718）**：冷启动 45.96 s（9.46 factors/s）、热缓存 **17.90 s**（**24.31 factors/s**），峰值 VRAM 2,338.73 MiB，单双卡对账误差 **0.0**。

<details>
<summary><strong>点击展开：双卡 2× A100 16 类策略 180,384 参数组合连续耐力明细（242.32 s 全绿）</strong></summary>

<br />

单一 Ray 会话连续执行 16 类策略共 **180,384** 组参数，总耗时 **242.32 s**，全部通过。全程 50 ms nvidia-smi 物理采样（每卡 4,844 次）峰值 **GPU 0: 33,076 MiB / GPU 1: 33,020 MiB**（严格低于 34,000 MiB），策略间稳态占存锁定在 **[634.375, 578.375] MiB**，**零泄漏**。

| 策略类型 | 算子与任务特征 | 面板尺度 [T, N] | 组合数 P | 实测吞吐 | 关键精度与显存证据 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **10 万在线 IC 极限网格** | 在线归约 + mmap 落盘 | 日线宽面板 | **100,000** | **6,022.9 combos/s** | 总耗时 **16.60 s**；Driver 内存增量仅 **0.95 MiB**；峰值 VRAM 1,847.27 MiB |
| **双均线 + 回撤止损** | 有状态融合 | 日线宽面板 | 批量网格 | **2,475.6 combos/s** | 单/双卡 IC 误差 0.0 |
| **ATR 动量 / RSI + EMA** | 技术指标有状态融合 | 日线宽面板 | 批量网格 | **1,935.8 / 1,863.4 combos/s** | 对比 TA-Lib 最大误差 ≤ 2.07e-5 |
| **decay_linear + ts_rank** | 滚动时间序列融合 | 日线宽面板 | 批量网格 | **1,505.0 combos/s** | 零溢出稳定执行 |
| **截面标准化流水线** | winsorize + zscore + scale | 日线宽面板 | 批量网格 | **968.7 combos/s** | 对比 Pandas 误差 4.60e-9 |
| **Top-K 停牌锁仓回测** | 排序 + 停牌锁仓 + 换手扣费 | 日线宽面板 | 批量网格 | **936.7 combos/s** | 单/双卡 Sharpe 最大误差 1.33e-15 |
| **多周期融合（MTF）** | 零未来函数单循环融合 | 12,000 × 2,048 | 批量网格 | **575.5 combos/s** | 显存显著压缩 |
| **双 cs_rank 反转网格** | 全市场宽截面排序 | 1,523 × 5,718 | 16,384 | **338.9 combos/s** | 对比 Pandas 误差 0.0 |
| **5 因子暴露中性化** | 截面岭回归中性化 | 日线宽面板 | 批量网格 | **67.5 combos/s** | 批量矩阵求逆零异常 |
| **5m 全市场高频网格** | rolling_corr / MACD / 反转 | 73,104 × 5,718 | 5m 网格 | **58.2 / 42.4 / 14.9 combos/s** | 最高分配 31,895.44 MiB（零 OOM） |

</details>

---

### <img src="https://api.iconify.design/lucide/cpu.svg?color=%2300c8d7&width=18&height=18" width="18" height="18" align="absmiddle" /> 3. 单卡消费级 GPU 基线（1× RTX 4060 Laptop 8 GB + i9-12900HX）

#### 单卡跨因子公共子图复用（Multi-Factor Stage CSE）

| 场景 | 因子数 & 面板 | 评估指标 | 关闭复用（热态） | 开启复用（热态） | 加速比 | Stage 跳过率 | 峰值 VRAM | 逐比特误差 / 泄漏 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **开源全库** | 435 (1,523 × 5,718) | ic + rank_ic | 15.709 s (27.69 /s) | **12.752 s** (**34.11 /s**) | **1.232×** | **46.00%** | 5,004.0 MiB | **0 bits** / **0 B** |
| **挖掘规模** | 1,035 (1,024 × 2,048) | ic + rank_ic | 9.705 s (106.64 /s) | **5.949 s** (**173.98 /s**) | **1.631×** (复测 1.671×) | **66.13%** | 2,918.1 MiB | **0 bits** / **0 B** |
| **组合回测** | 101 (1,523 × 5,718) | ic + long_short | 3.456 s (29.23 /s) | **3.162 s** (31.94 /s) | **1.093×** | **14.45%** | 1,263.9 MiB | **0 bits** / **0 B** |

> 借助跨因子 Stage CSE（跳过 46% 重复阶段）与共享收益预排序，单张 **8 GB 笔记本 RTX 4060** 跑完 435 个全市场日线因子仅需 **12.75 s**。

<details>
<summary><strong>点击展开：50,000 Bar 跨引擎对标（vs VectorBT / KunQuant）与 17.86 亿行原生降频实测</strong></summary>

<br />

**50,000 Bar 长序列压测（RTX 4060 Laptop 8 GB + 16 核 i9-12900HX）**

| 赛道 | 负载与尺度 | Sandevistan 实测 | 对比参照 / 显存表现 |
| :--- | :--- | :--- | :--- |
| **长序列网格 E2E** | 50,000 × 2,048, P = 256 MACD | FP32 **9.09 s** / FP64 **15.47 s**（误差 7.45e-09） | 相对 16 核 VectorBT TA-Lib（55.84 s）提速 **6.15×**；相对 16 核 KunQuant AOT（76.46 s）提速 **8.42×**；驻留 VRAM 仅 **232.84 MiB** |
| **三周期 MTF 融合** | 50,000 × 2,048 | live 单循环融合提速 **1.093×** | 显存压缩 **4.00×**（live）/ **4.60×**（closed） |
| **大窗口滚动算子** | 50,000 × 2,048, d = 250 | rolling_corr 误差 2.44e-08；Van Herk 极值误差 **0** | rolling_corr 额外工作区 0 MiB；Van Herk 后缀工作区 **64.0 MiB**（原方案 1.24 GiB） |
| **全量 Alpha101** | 50,000 × 1,024, 101 因子 | 驻留 **23.39 s**（E2E 29.70 s） | 101/101 零 OOM、零 inf、0 spills |

**原生多周期降频与 mmap 加载（28.5 GiB / 17.86 亿行 分钟 Parquet）**

| 场景 | 原始规模 → 对齐面板 | 首次冷加载（降频 + CUDA 上传 + 写缓存） | 二次 mmap 缓存命中（零 polars） | 峰值主机 RSS |
| :--- | :--- | ---: | ---: | ---: |
| 322 天日线降频 (1d) | 4.15 亿行 → 322 × 5,436 | **5.624 s** | **0.025 s** (222×) | 2,449 MiB |
| 1,523 天全量降频 (1d) | **17.86 亿行** → 1,523 × 5,718 | **26.908 s** (6,639 万行/s) | **0.249 s** | **3,111 MiB** (零 OOM) |
| 单月 A 股 15m (cn_a) | 2,840 万行 → 352 × 5,349 | **1.174 s** | — | 1,750 MiB |
| 单月 A 股 60m (cn_a) | 2,840 万行 → 88 × 5,349 | **0.762 s** | — | 1,380 MiB |

</details>

---

### <img src="https://api.iconify.design/lucide/activity.svg?color=%23eab308&width=18&height=18" width="18" height="18" align="absmiddle" /> 4. 双卡 2× RTX 3090 (24 GB) 硬件自适应与异构调度前瞻（v1.9 开发中）

> [!WARNING]
> 以下为正在开发中的 v1.9 硬件自适应与异构调度特性在远程 **2× NVIDIA GeForce RTX 3090 (24 GB, sm_86, 82 SMs)** 上的实测数据（全部 0 spills、0 泄漏、IC / RankIC 逐比特 0.0）。目前正进行大显存卡在线工作区动态预算修复后的双卡最终复验，完成后合入主干。

| 验证维度 | 场景（2× RTX 3090） | 实测表现 | 工程亮点 |
| :--- | :--- | :--- | :--- |
| **运行时微校准** | 自动探测 sm_86 排序切换阈值与 FP64/32 比值 | 热校准 84.9 ms / 缓存命中 **0.21 ms** | 彻底移除卡型硬编码，自动适配任意新卡，全程 0 spills |
| **同构双卡加速** | 日线 MACD (8,192) / 双 cs_rank (16,384) | MACD 54.85 s → 31.87 s（dispatch **1.88×**）<br>双 cs_rank 126.35 s → 67.60 s（dispatch **1.95×**） | 接近线性扩展，双卡尾差仅 12.3–12.7 ms |
| **WGSS 动态派块** | static vs guided 调度尾延迟对比 | MACD 198.8 → 8.6 ms；Top-K 32.1 → 1.1 ms；10 万组合 60.3 → 0.39 ms | 尾延迟收窄 **23×–30×**，10 万组合双卡收尾差仅 **0.39 ms** |
| **硬件级异构限显存** | 将 GPU1 显存强行限制为 GPU0 的 6% / 10% | Top-K：static 15.16 s → guided 14.55 s<br>1,035 因子：20.18 s → 16.06 s（dispatch 1.44×） | **零木桶退化**：GPU0 保持大微批/大缓存，GPU1 自动缩减微批与缓存，零 OOM |
| **多卡跨因子 CSE** | 435 开源因子 / 1,035 挖掘因子 | 435 因子冷 118.67 s → 23.01 s (**5.16×**)<br>1,035 因子 25.14 s → 13.10 s (**1.92×** E2E / 2.18× dispatch) | 每卡独立 Belady Stage 缓存，Stage 跳过率 49%–64% |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

## <img src="https://api.iconify.design/lucide/alert-triangle.svg?color=%23ff003c&width=22&height=22" width="22" height="22" align="absmiddle" /> 08 · 当前已知边界与使用提醒

1. **价格复权**：sdv.load() 读取原始行情字段，尚未内置 adj_factor 自动前复权；进行跨日策略研究前请先对 OHLC 做前复权处理。
2. **交易限制掩码**：当前 tradable_mask 为对称掩码（适合停牌锁仓），尚未原生支持 A 股非对称涨跌停（涨停可卖不可买 / 跌停可买不可卖）。
3. **动态窗口参数**：delay / shift 与 rolling_* 窗口长度目前需为静态整数（阈值、周期类有状态指标如 ema / rsi / macd 等已支持 sdv.param()）。
4. **分位数滚动算子**：rolling_quantile 尚未原生实现。
5. **Triton 版本**　旧版本的排序回退属于实验性功能。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/divider-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="./assets/divider-light.svg">
    <img alt="" src="./assets/divider-light.svg" width="100%">
  </picture>
</p>

<div align="center">

<img src="https://api.iconify.design/lucide/zap.svg?color=%23eab308&width=18&height=18" width="18" height="18" align="absmiddle" /> **WAKE UP, QUANT. WE HAVE FACTORS TO BURN.**<br />
觉得够爽？点个 **Star**，接上你的真实行情超频一把，随时来 **Issues** 扔 Bug 或聊优化！

</div>
