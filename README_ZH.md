<div align="left">
  <h1><img src="./assets/studio-mark.svg" width="32" height="36" align="absmiddle" alt=""> Sandevistan</h1>

[English](./README.md) · **简体中文** &nbsp; / &nbsp; **[安装](#install)** · [Python 示例](#quickstart) · [API](#api-reference) · [架构](#architecture) · [性能实测](#benchmarks) · [宣传片](#trailer) · [反馈](#community)

</div>

用 NVIDIA GPU 批量回测因子策略。可以直接在本机浏览器里使用 **Studio**，也可以用 **Python** 写因子表达式，由 Sandevistan [编译成 Triton 内核](#why)。

<a id="studio"></a>
## Sandevistan Studio

[策略工作台](#workbench) · [策略库](#library) · [数据库](#database) · [回测记录](#history) · [计算资源](#compute) · [回测报告](#reports) · [AI 助手](#assistant) · [因子挖掘](#rd-agent)

<a id="workbench"></a>
### 策略工作台 · 量价反转

在右上角的语言菜单选择**简体中文**。进入**回测配置**，选择包含 160 个标的的**模拟市场**，再打开**策略模板 → 量价反转策略**。这个因子给近期跌幅较大的标的打高分，遇到异常放量则扣分。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-workbench-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-workbench-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-workbench-dark.png">
  <img src="./assets/studio/zh-workbench-light.png" alt="因子编辑器、12 组参数，以及组合 #02 在 2024 年的策略收益曲线与等权基准" width="100%">
</picture>

点**设置时段**，把主时段设为 **2024-01-02 至 2025-12-31**，依次点**按年添加 → 应用区间 → 运行回测**。主时段和两个年度分别回测，共 **12 组 × 3 段 = 36 次**。选中 `#02` 和**时段 2**（2024 年），就能看到上图的曲线。

<details>
<summary>因子编辑器 · 算子库与参数网格</summary>

在**算子库**搜索 `rolling_`，点击函数即可插入光标所在位置。用 `score = ...` 输出最终分数。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-operators-dark.png">
  <img src="./assets/studio/zh-operators-light.png" alt="搜索滚动算子，查看移动平均、求和和标准差的用法" width="540" loading="lazy"></picture></p>

**编辑网格**支持枚举和范围。本例取 `window = 3, 5, 10`、`period = 10, 20`、`weight = 0.2, 0.4`。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-grid-editor-dark.png">
  <img src="./assets/studio/zh-grid-editor-light.png" alt="三个参数的取值与 12 组组合预览" width="660" loading="lazy"></picture></p>

</details>

<details>
<summary>回测配置 · 日历、对比时段、组合与费率</summary>

在日历里依次选起止日期，也可以点键盘图标直接输入。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-calendar-dark.png">
  <img src="./assets/studio/zh-calendar-light.png" alt="日历选择跨年区间，结束日期为 2025 年 12 月 31 日" width="377" loading="lazy"></picture></p>

**按年添加**会保留主时段，并为每一年另建一个独立的对比时段。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-dates-dark.png">
  <img src="./assets/studio/zh-dates-light.png" alt="主时段、两个年度对比时段和 36 次回测预览" width="660" loading="lazy"></picture></p>

在**组合构建**中选择**按比例多空**，分别填写做多和做空的选股比例。本例沿用五分组的默认值，做多因子排名前 20% 的标的，做空后 20%。两侧各自等权，每 5 个交易日调仓，单边费率 3 bp，信号滞后 1 个交易日。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-settings-dark.png">
  <img src="./assets/studio/zh-settings-light.png" alt="模拟日线、回测区间、做多和做空比例、调仓周期、单边费率与信号滞后" width="660" loading="lazy"></picture></p>

</details>

<a id="library"></a>
### 策略库 · 模板与草稿

从六个内置模板开始，收藏常用策略，或复制一份再修改公式。导出的策略 JSON 保留代码和配置，不包含行情、密钥和回测记录。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-library-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-library-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-library-dark.png">
  <img src="./assets/studio/zh-library-light.png" alt="策略卡片显示收藏状态、参数组数和组合配置" width="100%" loading="lazy">
</picture>

<details>
<summary>查看策略模板与策略编辑窗口</summary>

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-templates-dark.png">
  <img src="./assets/studio/zh-templates-light.png" alt="量价反转、双均线动量、低波动、MACD 趋势、RSI 反转和价格动量六个模板" width="540" loading="lazy"></picture></p>

点击**编辑**，可以修改其他草稿，工作台仍保留当前策略。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-library-editor-dark.png">
  <img src="./assets/studio/zh-library-editor-light.png" alt="直接从卡片编辑策略名、因子表达式、参数网格和回测配置" width="844" loading="lazy"></picture></p>

</details>

<a id="workspace"></a>
## 行情、回测记录与计算资源

<a id="database"></a>
### 数据库 · 检查行情

在**个股库**按 A 股、美股等市场或行情来源筛选，跨页勾选后点**添加到数据集**，可选已有数据集或新建。在**我的数据集**中可以重命名、增删个股或删除整份数据集。每份自建数据集都保留独立日线副本。

点**添加 CSV** 或**添加 Parquet**，在窗口里查看[字段格式](./studio/README.md#导入-csv-和-parquet)并下载示例。选择文件，确认名称和市场后点**提交导入**。检查日线覆盖范围，再点**用于回测**。图中的 `SDV-160.csv` 是为演示导入流程从模拟市场生成的文件。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-database-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-database-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-database-dark.png">
  <img src="./assets/studio/zh-database-light.png" alt="搜索结果中的 9 个标的及其数据时间段、近 60 日走势、收盘价和成交量" width="100%" loading="lazy">
</picture>

<details>
<summary>查看单个标的的日线并导出历史行情</summary>

打开 `SDV003`，点击走势图上的点即可定位到对应交易日。点**导出全部日线**只保存当前标的。

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-prices-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-prices-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-prices-dark.png">
  <img src="./assets/studio/zh-prices-light.png" alt="SDV003 收盘价走势及每日开盘价、最高价、最低价、收盘价、成交量和成交额" width="824" loading="lazy">
</picture></p>

</details>

<a id="history"></a>
### 回测记录 · 对比历史报告

勾选 2 至 4 份报告即可并排对比。每行展示该次回测在**主时段**内夏普比率最高的组合，因此这里的最优参数可能和单看 2024 年时不同。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-history-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-history-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-history-dark.png">
  <img src="./assets/studio/zh-history-light.png" alt="回测记录中已选中三份报告，准备并排对比" width="100%" loading="lazy">
</picture>

<details>
<summary>并排对比量价反转、双均线动量与低波动策略</summary>

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-compare-dark.png">
  <img src="./assets/studio/zh-compare-light.png" alt="三份回测在相同两年区间的收益、风险指标与曲线对比" width="860" loading="lazy"></picture></p>

</details>

<a id="compute"></a>
### 计算资源 · 选择显卡

先检查 CUDA 可用状态、显存占用和负载，再勾选显卡。本例只选中本机的 **RTX 4060 Laptop GPU**，按单卡执行。勾选两张及以上自动启用**智能多卡**，首批结果计入报告，后续任务按实测速度分配。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-compute-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-compute-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-compute-dark.png">
  <img src="./assets/studio/zh-compute-light.png" alt="计算资源页勾选了本机 RTX 4060 Laptop GPU，未添加远程节点" width="100%" loading="lazy">
</picture>

<details>
<summary>选择计算设备与添加远程 GPU</summary>

点击顶栏的显卡按钮，可以一起勾选本机和可信远程节点的显卡。未选显卡时无法运行回测。任务数少于已选显卡数时，后选的显卡待命。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-gpu-picker-dark.png">
  <img src="./assets/studio/zh-gpu-picker-light.png" alt="选择计算设备窗口，已勾选本机 GPU 0" width="540" loading="lazy"></picture></p>

点击**添加远程 GPU**，填写 SSH 连接信息并选择 Linux 或 Windows。新节点统一使用自动准备。确认传输前请阅读[多卡并行指南](./studio/README.md#本机和远程显卡一起回测)。回测确认框显示各参与节点的[行情预同步](./studio/README.md#提前同步日线行情)状态。使用自动准备节点时，远程单卡和多卡都需要当前版本的行情。缺失或过期时可在弹窗中同步，全部就绪后才能确认运行。提交时只核对本机同步记录，计算时由节点校验实际读取的行情切片。已有项目节点需手动更新行情目录，多卡回测时会单独核验。自建、CSV、Parquet 和 Twelve Data 行情即使只选一张卡，也须使用本机显卡或已同步的自动准备节点。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-node-dark.png">
  <img src="./assets/studio/zh-node-light.png" alt="添加远程 GPU 表单，可选择 SSH 认证方式和远端系统 Linux 或 Windows" width="540" loading="lazy"></picture></p>

</details>

<a id="reports"></a>
## 回测报告

[网格结果](#grid-results) · [时段对比](#periods) · [参数热图](#heatmap) · [因子分析](#factor-analysis) · [月度收益](#monthly) · [逐日明细](#daily) · [曲线与筛选](#report-details)

<a id="grid-results"></a>
### 网格结果 · 查看参数排名

选中 2024 年，按夏普比率降序排列 12 组参数。**`#02` 以 0.92 排在首位**。点击该行，工作台上方的收益曲线会同步切换。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-grid-results-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-grid-results-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-grid-results-dark.png">
  <img src="./assets/studio/zh-grid-results-light.png" alt="按 2024 年夏普比率排序，前三组依次为 #02、#06 和 #05" width="100%" loading="lazy">
</picture>

<a id="periods"></a>
### 时段对比 · 用同一组参数跨年验证

固定 `#02` 后，2024 年收益 **+6.69%**，2025 年 **−13.55%**，两年连续回测 **−6.77%**。三个时段各自独立建仓。在这里点**导出 CSV**，可以一次拿到所有时段和参数组合的 36 行结果。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-periods-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-periods-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-periods-dark.png">
  <img src="./assets/studio/zh-periods-light.png" alt="同一组参数在完整区间和两个年度的累计收益、最大回撤与夏普比率" width="100%" loading="lazy">
</picture>

<a id="heatmap"></a>
### 参数热图 · 看窗口变化的影响

切回 2024 年，固定 `weight = 0.4`。沿着 `period = 10` 这一行看，`window` 从 3 天增至 5 天、10 天时，夏普比率从 **0.92 降到 0.66，再降到 0.18**。点任意格子可查看对应曲线。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-heatmap-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-heatmap-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-heatmap-dark.png">
  <img src="./assets/studio/zh-heatmap-light.png" alt="固定权重 0.4 后，三个反转窗口与两个均量周期对应的 2024 年夏普比率" width="100%" loading="lazy">
</picture>

<a id="factor-analysis"></a>
### 因子分析 · 对照 IC 与 Rank IC

IC 衡量因子分数与未来收益的相关性，Rank IC 比较两者的排名。2024 年，平均 IC 最高的是 **`#03`**，组合夏普比率最高的则是 **`#02`**。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-factor-analysis-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-factor-analysis-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-factor-analysis-dark.png">
  <img src="./assets/studio/zh-factor-analysis-light.png" alt="12 组参数的平均 IC、ICIR、Rank IC、胜率和有效交易日数" width="100%" loading="lazy">
</picture>

<a id="monthly"></a>
### 月度收益 · 追踪跨年持仓

选回**主时段**与 `#02`。月表中 2025 年的扣费后累计收益为 **−12.61%**，因为年初沿用了 2024 年末的持仓。上面的 2025 年独立回测从空仓开始，收益为 **−13.55%**。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-monthly-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-monthly-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-monthly-dark.png">
  <img src="./assets/studio/zh-monthly-light.png" alt="两年连续回测中各月的扣费后复合收益与年内累计收益" width="100%" loading="lazy">
</picture>

<a id="daily"></a>
### 逐日明细 · 核对单日收益

按结算日对照策略和等权基准。以 **2025-12-31** 为例，策略当日收益 **−0.19%**，基准 **+1.00%**。从该页导出的是当前组合在所选时段内的逐日数据。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-daily-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-daily-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-daily-dark.png">
  <img src="./assets/studio/zh-daily-light.png" alt="组合 #02 的逐日策略与基准收益、回撤、双边换手、IC 和 Rank IC" width="100%" loading="lazy">
</picture>

<a id="report-details"></a>
## 报表操作与曲线图

<details>
<summary>筛选参数组合并新建策略</summary>

在 2024 年的网格结果中点**筛选**，把**最低夏普**设为 `0.5`，表格里会剩下 4 组。导出的 CSV 仍包含该时段全部 12 组参数。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-filter-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-filter-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-filter-dark.png">
  <img src="./assets/studio/zh-filter-light.png" alt="将最低夏普设为 0.5 后保留的 4 组参数" width="100%" loading="lazy">
</picture>

打开 `#02` 的**详情**，点**用此组合新建策略**，可把这组参数固定到一份新策略中。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-set-detail-dark.png">
  <img src="./assets/studio/zh-set-detail-light.png" alt="组合 #02 的风险收益、换手率与因子统计，以及用此组合新建策略的入口" width="540" loading="lazy"></picture></p>

</details>

<details>
<summary>横向比较全部组合的各时段收益</summary>

在**时段对比**中选择**全部组合**，对比指标选**累计收益**。点击一个数值即可查看该组参数在对应时段的曲线。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-all-sets-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-all-sets-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-all-sets-dark.png">
  <img src="./assets/studio/zh-all-sets-light.png" alt="每组参数的主时段、2024 年和 2025 年累计收益对照" width="100%" loading="lazy">
</picture>

</details>

<details>
<summary>放大查看回撤、日收益和 IC 曲线</summary>

切换到**主时段**的 `#02`，放大回测图表。聚焦曲线后可用左右方向键逐日浏览，按 `End` 定位到最后一个结算日。

**回撤**最深时为 **−18.15%**，最后一个结算日为 **−13.82%**。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-drawdown-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-drawdown-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-drawdown-dark.png">
  <img src="./assets/studio/zh-drawdown-light.png" alt="两年内策略与等权基准的回撤曲线，光标停在最后一个结算日" width="100%" loading="lazy">
</picture>

**日收益**逐日对照策略与等权基准的表现。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-daily-chart-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-daily-chart-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-daily-chart-dark.png">
  <img src="./assets/studio/zh-daily-chart-light.png" alt="策略和等权基准的日收益曲线，标出 2025 年 12 月 31 日的数值" width="100%" loading="lazy">
</picture>

**IC** 同时显示每日的 IC 与 Rank IC。

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-ic-chart-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-ic-chart-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-ic-chart-dark.png">
  <img src="./assets/studio/zh-ic-chart-light.png" alt="521 个结算日的 IC 与 Rank IC 波动" width="100%" loading="lazy">
</picture>

</details>

[返回六个报告页](#reports) · [返回工作台导览](#studio)

<a id="assistant"></a>
## AI 助手

打开 **AI 助手**，输入 `/skills` 查看可用操作。用 `/workspace` 查看当前策略，或用 `/backtest` 预览公式、参数网格、时段和显卡，确认后再启动回测。

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-assistant-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-assistant-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-assistant-dark.png">
  <img src="./assets/studio/zh-assistant-light.png" alt="AI 助手展示因子挖掘、回测当前策略和查看工作台三个快捷指令" width="620" loading="lazy">
</picture></p>

<details>
<summary>查看当前策略与回测确认卡片</summary>

发送 `/workspace 查看当前策略`，可核对公式、参数取值与组合规则。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-workspace-dark.png">
  <img src="./assets/studio/zh-workspace-light.png" alt="查看当前策略的回复，包含量价反转公式和三个参数的取值" width="620" loading="lazy"></picture></p>

**回测计划**还提供显卡选择与启动回测的确认按钮。

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-backtest-plan-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-backtest-plan-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-backtest-plan-dark.png">
  <img src="./assets/studio/zh-backtest-plan-light.png" alt="回测计划列出量价反转公式、12 组参数、3 个时段及所选本机显卡" width="660" loading="lazy">
</picture></p>

</details>

<details>
<summary>搜索聊天与查看研究记录</summary>

**聊天记录**保存在当前浏览器。点**查看研究记录**，可以回看已保存的因子研究。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-chat-history-dark.png">
  <img src="./assets/studio/zh-chat-history-light.png" alt="聊天记录搜索与研究记录入口，列表中有策略、研究、回测和技能对话" width="620" loading="lazy"></picture></p>

</details>

<details>
<summary>帮助与偏好 · 界面语言和主题</summary>

通过顶栏的语言菜单可切换**简体中文**、英语、日语或韩语。在**帮助与偏好**中选择浅色、深色或跟随系统。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-preferences-dark.png">
  <img src="./assets/studio/zh-preferences-light.png" alt="帮助与偏好界面，显示简体中文、主题切换、操作快捷键和报告说明" width="540" loading="lazy"></picture></p>

</details>

<a id="rd-agent"></a>
## RD-Agent 因子挖掘

试试 `/rd-agent 研究价格与成交量中的短期反转信号`。要启动研究，先配置兼容 Chat Completions 的模型，按提示安装 RD-Agent，再核对研究时段、目标指标与 API 调用预算。

<details>
<summary>查看 API 设置、研究请求和研究计划</summary>

在 **API 设置**里连接模型服务。服务商可能按请求收费。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-api-settings-dark.png">
  <img src="./assets/studio/zh-api-settings-light.png" alt="空白的模型服务配置，包含服务地址、可选密钥和模型 ID" width="540" loading="lazy"></picture></p>

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-rd-agent-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-rd-agent-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-rd-agent-dark.png">
  <img src="./assets/studio/zh-rd-agent-light.png" alt="基于价格与成交量的反转研究请求和模型设置提示" width="620" loading="lazy">
</picture></p>

在**调整研究计划**中设置两个研究期，末段留作验证。Studio 按两个研究期中较低的分数排名，名单确定后才在留出期测试入围者。

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-research-settings-dark.png">
  <img src="./assets/studio/zh-research-settings-light.png" alt="两个研究期、一个留出期、三轮研究、每轮三个候选及两个入围名额" width="660" loading="lazy"></picture></p>

</details>

本例由本机测试服务提供 9 个预设公式，RD-Agent 和 Studio 在模拟市场上实际评估。三日反转在研究期排名第一，但两个入围因子都没能在三个时段取得正的 Rank IC。

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/zh-research-result-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/zh-research-result-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/zh-research-result-dark.png">
  <img src="./assets/studio/zh-research-result-light.png" alt="9 个候选、2 个入围因子，以及排名第一的三日反转公式在研究期和留出期的指标" width="660" loading="lazy">
</picture></p>

[工作台指南](./studio/README.md) · [助手指令](./studio/README.md#ai-助手) · [RD-Agent 安装与数据范围](./studio/README.md#聊天里的-rd-agent-工具) · [返回工作台导览](#studio)

<a id="install"></a>
## 安装与启动

回测需要**支持 CUDA 的 NVIDIA 显卡**。没有可用显卡时仍可编辑策略、查看已保存的报告。从源码构建 Studio 需要 **Node.js 24 和 npm**。[Windows 与 Linux 预览版安装包](https://github.com/2077wateR/Sandevistan/releases/tag/v1.7.0-preview.1)可能尚未包含上图中的部分功能。

<a id="linux"></a>
### Linux x86-64

使用 Python 3.10 或更高版本。项目依赖 NumPy ≥ 1.24、`torch>=2.8,<2.16` 和 `triton>=3.4,<3.10`。让 PyTorch 选择[匹配的 Triton 版本](./docs/compatibility.md#如何选择版本)。

```bash
git clone https://github.com/2077wateR/Sandevistan.git
cd Sandevistan
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[io]"
./studio/start.sh
```

只使用 Python 时可以跳过最后一行。若要使用 Ray，将安装命令换成 `python -m pip install -e ".[io,cluster]"`。Triton 3.4 和 3.5 使用实验性排序回退路径，可能增加耗时和显存占用。

<a id="windows"></a>
### 原生 Windows x64 预览版

在仓库根目录打开 PowerShell。[Windows 指南](./docs/windows.md)推荐 Python 3.12、PyTorch 2.11.0+cu128 和 `triton-windows==3.6.0.post26`。无需 WSL。使用离线包时，将第一条命令换成 `.\install-offline.cmd`。

```powershell
.\install-windows.cmd
.\studio\start.cmd
```

打开 **[本机工作台](http://127.0.0.1:8796/)**，即可[跟着示例运行](#workbench)。本次回测无需准备行情文件或模型密钥。

<details>
<summary>检查 Windows 上的一张或两张显卡</summary>

安装脚本检查 GPU 0。若有两张可见显卡，可执行 `.\.venv\Scripts\python.exe -m sandevistan.check --devices 0 1`。SM 7.5 支持仍属实验性质。[预览版测试](https://github.com/2077wateR/Sandevistan/releases/tag/v1.7.0-preview.1)在两张 RTX 2080 Ti 上分别按两种设备顺序运行 52 组参数，并与单卡结果核对。

</details>

<a id="quickstart"></a>
## Python 快速上手

在仓库根目录用 Python 跑一遍 **`#02`** 的公式。示例读取日线 CSV，每个标的每天一行，包含 `date,code,close,volume` 四列。可以先生成下方的模拟行情，也可以换成自己的文件并调整日期。

<details>
<summary>用 Studio 内置的模拟市场生成 demo-daily.csv</summary>

在有 CUDA 的源码环境中执行一次即可。生成的数据包含 2024 年以前的行情，供滚动窗口预热。文件使用独占创建模式，已有同名文件时会停止写入。

```python
import csv
import torch
from studio.market import DEMO_DATES, demo

market = demo(torch.device("cuda"))
close = market["close"].cpu().numpy()
volume = market["volume"].cpu().numpy()
with open("demo-daily.csv", "x", newline="") as f:
    out = csv.writer(f)
    out.writerow(["date", "code", "close", "volume"])
    for day, prices, sizes in zip(DEMO_DATES, close, volume):
        for i, (price, size) in enumerate(zip(prices, sizes), 1):
            out.writerow([day, f"SDV{i:03}", price, size])
```

</details>

```python
import sandevistan as sdv

data = sdv.load("demo-daily.csv")
ret = sdv.pct_change(data.close, 3)
vol = data.volume / sdv.rolling_mean(data.volume, 10)
score = -sdv.cs_rank(ret) - 0.4 * sdv.cs_rank(vol)

report = sdv.quick_backtest(
    sdv.delay(score, 1),
    data,
    start="2024-01-02",
    end="2025-12-30",
    end_mode="signal",
    compute_dtype="float64",
    mode="long_short",
    quantiles=5,
    rebalance_every=5,
    fee_rate=0.0003,
)
report.show()
```

信号滞后一个交易日。设置 `end_mode="signal"` 后，最后一个持仓日为 12 月 30 日，对应收益在 12 月 31 日结算。本例两年的夏普比率为 **−0.44**，最大回撤幅度为 **18.15%**。如需使用文件的全部可用区间，去掉 `start`、`end` 和 `end_mode` 即可。

<a id="api-reference"></a>
## API

[Python 接口文档](./docs/api.md)介绍数据加载、编译、回测、参数搜索和导出。下面的示例使用自有行情，运行前请替换数据路径。

<details>
<summary>加载 CSV 或 Parquet、对分钟线降频并回测前 30 名等权组合</summary>

`sdv.load` 接受文件、目录、通配符或路径列表。时间列可自动识别 `trade_time`、`datetime`、`timestamp` 或 `date`，`vol` 会自动映射为 `volume`。单标的 CSV 缺少 `code` 时可用不带扩展名的文件名。只有按日分区的数据才适合启用 `date_partitioned=True`。

```python
import sandevistan as sdv

data = sdv.load(
    "path/to/your_market_data",
    column_map={"ts": "date", "symbol": "code", "turnover": "amount"},
    freq="1d",
    session="calendar",
    start_date="2022-01-01",
    end_date="2025-01-01",
    price_mode="close_to_close",
    cache_dir=".sdv_cache",
)
ret_20 = sdv.pct_change(data.close, 20)
liquid = sdv.where(sdv.ge(data.amount, 5e7), ret_20, float("nan"))
report = sdv.quick_backtest(
    sdv.delay(-sdv.cs_rank(liquid), 1),
    data,
    start="2022-06-01",
    end="2025-01-01",
    mode="top_k",
    top_k=30,
    rebalance_every=5,
    fee_rate=0.001,
)
report.show()
```

A 股分钟线按交易时段降频时使用 `session="cn_a"`。标准列名可去掉 `column_map`，保留原始频率可去掉 `freq`。安装 pandas 后，可调用 `report.to_dataframe()` 查看逐日收益、换手与净值。

</details>

<details>
<summary>在单卡上搜索 64 组 MACD 参数</summary>

`sdv.grid_search` 按相同下标对齐各个参数向量。先生成笛卡尔积，再按输入顺序读取各组的 ICIR 与组合夏普比率。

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

</details>

<details>
<summary>批量评估因子，用 Ray 分发参数网格或 Alpha101</summary>

只有最后两个调用需要 Ray 和两张显卡。每个工作进程都需要能读取行情文件。要直连本机或远程 GPU，请参阅[多卡指南](./docs/remote-grid.md)。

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
    data_source="path/to/your_daily_data.parquet",
    load_kwargs={"freq": "1d", "start_date": "2020-01-01"},
    metrics=("ic",),
    num_gpus=2,
)

# 3) 多卡批量评估内置 101 个 Alpha101（或你的自定义因子字典）
cluster_zoo = sdv.cluster_eval_factors(
    sdv.ALPHA101,
    data_source="path/to/your_daily_data.parquet",
    load_kwargs={"freq": "1d", "start_date": "2020-01-01"},
    metrics=("ic", "rank_ic"),
    num_gpus=2,
)
```

</details>

<a id="defaults"></a>
### 参数默认值与算子

前面的 Studio 示例单独指定了费率、信号滞后和调仓频率。直接调用 Python 时，请核对相应接口的默认值。

<details>
<summary>sdv.load · 字段、日期、交易时段与缓存</summary>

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

</details>

<details>
<summary>sdv.quick_backtest · 交易区间、组合与成本</summary>

| 参数 | 默认值 | 可选模式 / 说明 |
| :--- | :--- | :--- |
| **signal** | *(必填)* | 惰性 Expr、CUDA Tensor 或 NumPy 数组，形状 [T, N] |
| **data** | *(必填)* | sdv.load() 返回的 MarketData |
| **start / end** | None | 回测起止日期；start 为 None 时自动按 lookback 跳过预热期并从首个有效截面开仓 |
| **end_mode** | "settled" | 屏蔽截止日后结算的收益。设为 "signal" 保留按信号日归属的标签 |
| **return_mode** | "daily" | 逐行计收益。多期标签要求 "rebalance" 且 rebalance_every 等于 fwd_horizon |
| **mode** | "top_k" | 组合构建模式：<br>• **top_k**：等权做多得分最高的前 top_k 只（或前 top_pct 比例）<br>• **quantiles**：等分 quantiles 组并额外输出多空对冲 Q_top − Q_01<br>• **long_short**：仅输出多空组合，默认取最高组和最低组 |
| **top_k** | 30 | top_k 模式下的持股数量（传入 top_pct 时会被替代） |
| **top_pct** | None | top_k 模式下的头部选股比例，范围 (0, 1]（如 0.1 表示前 10%） |
| **quantiles** | 10 | quantiles / long_short 模式下的分层组数（≥ 2） |
| **long_pct / short_pct** | None / None | long_short 模式下可同时指定两端的选股比例，覆盖默认分组。例如 0.10 和 0.15 表示做多前 10%、做空后 15%。两值均为正，步长 0.0001，合计不超过 1 |
| **rebalance_every** | 1 | 调仓周期（每 k 根 Bar 调仓一次）；停牌期间自动锁仓不强行换手 |
| **fee_rate** | 0.001 | 单边换手费率（0.001 即千分之一） |
| **annual_periods** | None | 年化周期数；None 自动继承 data.annual_periods（日线默认 252） |
| **split_half** | True | 自动在报表中附带「前半段 / 后半段」样本稳定性拆解 |
| **slices** | None | 自定义统计切片，如 {"2024": ("2024-01-01", "2024-12-31")} |
| **compute_dtype** | "float32" | 执行精度：**float32**（极速）或 **float64**（高精度） |

> 报表对象 **StrategyReport** 提供 **report.show(digits=2)**、**report.to_dataframe()** 与 **report.metrics**（含 annual_return / annual_vol / sharpe / max_drawdown / calmar / avg_turnover / win_rate）。

</details>

<details>
<summary>sdv.PortfolioConfig · 参数搜索与因子评估</summary>

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| **mode** | "quantiles" | 可选 **quantiles** / **long_short** / **top_k** |
| **quantiles** | 5 | 分层组数（≥ 2） |
| **long_pct / short_pct** | None / None | long_short 模式下同时指定做多和做空比例，用法与 quick_backtest 相同。省略时按 quantiles 取首尾两组 |
| **top_k / top_pct** | None / None | 仅在 top_k 模式下二选一使用 |
| **rebalance_every** | 1 | 调仓间隔 Bar 数 |
| **fee_rate** | 0.001 | 换手交易费率 |
| **annual_periods** | 252 | 年化周期基数 |
| **return_mode** | "daily" | 收益记录模式：**daily**（逐 Bar 盯市）或 **rebalance**（调仓期口径） |

</details>

<details>
<summary>执行、编译、指标与多因子合成</summary>

| 函数 / 配置类 | 常用参数与默认值 | 模式与关键行为说明 |
| :--- | :--- | :--- |
| **sdv.compute** | (exprs, *, config=None, use_cuda_graph=None) | 编译并计算单个或多个表达式，返回 float32 CUDA Tensor；use_cuda_graph=True 开启静态形状 Graph 回放 |
| **sdv.CompileConfig** | compute_dtype="float64", block_n=128, pointwise_block=1024, fuse_epilogues=True, fuse_online_ic="auto", use_cuda_graph=False, locality_first=True, reuse_param_subgraphs=True | 精细控制融合精度、在线 IC 触发策略、局部性显存调度与参数子图复用；大规模探索推荐 float32 |
| **sdv.grid_search** | (expr, params, forward_returns, *, metrics=("ic",), slices=None, param_chunk_size="auto", config=None, warmup_bars=None, fuse_online_ic=None, portfolio_config=None, tradable_mask=None, aligned_params=False, dates=None) | metrics 支持任意组合：ic / rank_ic / portfolio / long_short / top_k；auto 分块根据空闲显存与 SM 数自动决策，纯 Pearson IC 压力下自动启用在线融合避免 OOM |
| **sdv.eval_factors** | (factors, forward_returns, *, data=None, metrics=("ic", "rank_ic"), slices=None, dates=None, warmup_bars=None, config=None, portfolio_config=None, tradable_mask=None, reuse_factor_stages="auto", cache_vram_mb=None, vram_safety_margin_mb=None) | 批量评估命名因子字典；reuse_factor_stages="auto" 自动开启跨因子公共阶段 CSE 与共享收益排序 |
| **sdv.cs_ic** | (x, fwd_ret, method="spearman") | 独立计算逐截面 IC；method 可选 **spearman**（默认）或 **pearson** |
| **sdv.combine_factors** | (factors, fwd_ret=None, *, method="icir", win=60, lag=None, shrinkage=0.1, min_periods=None) | 多因子合成，严格滞后防未来函数；method 支持 **equal**（等权）、**ic**（滚动 IC）、**icir**（默认）、**max_icir**（带收缩协方差最优 ICIR 权重） |

直接传入 load 返回的 data.fwd_ret 时，IC 权重默认滞后 h 行，次开盘标签滞后 h + 1 行。外部或变换后的张量可能没有标签信息，请显式传入安全的 lag。等权合成不读取标签。

</details>

<details>
<summary>sdv.cluster_grid_search 与 sdv.cluster_eval_factors · 调度与设备</summary>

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

</details>

<details>
<summary>内置算子与 Alpha101</summary>

| 分类 | 可用算子 |
| :--- | :--- |
| **基础与逻辑** | abs, exp, log, sqrt, power, signedpower, sign, maximum, minimum, where, eq, ne, gt, ge, lt, le, logical_and, logical_or, logical_not, ffill, cummax |
| **时间位移与有状态指标** | delay, shift, diff, pct_change, ema, ewm_mean, ewm_std, ewm_var, rsi, macd, trange, atr, bbands, drawdown |
| **滚动窗口算子** | rolling_sum, rolling_mean, rolling_std, rolling_prod, rolling_max, rolling_min (Van Herk O(1)), rolling_corr, rolling_cov (重锚定 O(1)), ts_rank, ts_argmax, ts_argmin, decay_linear |
| **宽截面算子** | cs_rank (支持 ties="first" / "average"), cs_demean, cs_zscore, cs_winsorize, cs_scale, cs_neutralize (岭回归中性化) |
| **多周期工具** | build_timeframe_index, resample_ohlcv, resample_series, align_to_base (mtf_mode="closed" / "live") |
| **内置因子库** | sdv.ALPHA101（全部 101 个 WorldQuant Alpha101 因子函数字典） |

</details>

<a id="why"></a>
## 引擎如何执行回测

Sandevistan 先把 Python 表达式转成惰性计算图，识别重复计算，再分阶段生成 Triton 内核。修改因子公式无需重新构建 C++ 扩展。

- **行情处理** · 读取 CSV 或 Parquet，按日期和标的对齐数据，降频后缓存行情面板，便于后续复用。
- **参数搜索** · 分批执行参数组合，在线汇总 Pearson IC，避免保存完整的时间 × 标的 × 参数三维张量。
- **批量因子评估** · 复用不同因子的公共计算。较大的任务可以通过[多卡直连](./docs/remote-grid.md)或 Ray 分发给多张显卡。

<a id="architecture"></a>
### 系统架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/architecture-dark.svg">
  <img src="./assets/architecture-light.svg" alt="从 CSV 与 Parquet 输入，经因子计算图、Triton 编译和 GPU 执行，得到组合回测和 IC 结果" width="100%" loading="lazy">
</picture>

[架构图集](./docs/architecture.md)展示引擎分层、Ray 部署拓扑、参数网格的数据流和模块依赖。

<a id="benchmarks"></a>
## GPU 性能实测

下表各行的任务不同，比较耗时请看同一项任务。[实测报告](./docs/benchmarks.md)记录了输入规模、缓存条件、显存占用与数值核对结果。

| 硬件 | 任务 | 实测耗时 |
| --- | --- | ---: |
| RTX 4060 Laptop · 8 GB | 435 个日线因子的 IC 与 Rank IC，热缓存，关闭 → 开启公共计算复用 | 15.709 秒 → **12.752 秒** |
| 2 × RTX 3080 · 每卡 10 GiB | 10 万组参数的在线 Pearson IC，单卡 → 双卡动态调度 | 248.740 秒 → **137.589 秒** |
| 2 × A100-SXM4 · 每卡 40 GB | 在同一个 Ray 会话连续运行 16 类策略，共 180,384 组参数 | **242.32 秒** |

[双 A100 实测](#a100-benchmarks) · [硬件兼容性](./docs/compatibility.md#如何选择版本)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/metrics-dark.svg">
  <img src="./assets/metrics-light.svg" alt="因子精度校验、参数搜索吞吐与显存实测结果" width="100%" loading="lazy">
</picture>

<details>
<summary>正确性 · 435 个因子与 709 个随机表达式</summary>

| 验证维度 | 覆盖范围 | 实测结论 |
| :--- | :--- | :--- |
| **开源因子全库精度对账** | WorldQuant Alpha101 (101/101) + Qlib Alpha158 (148/158，10 项分位数算子未实现) + GTJA Alpha191 (186/191)，均以 FP64 + FP32 双精度对比纯 NumPy / Pandas 参考实现 | **435 / 435 全数通过**；870 次执行全部 **0 spills**；有限值掩码一致率 **1.000000**；正常域最大误差（FP64 / FP32）：Alpha101 8.88e-16 / 3.05e-5、Alpha158 5.44e-6 / 9.97e-7、Alpha191 7.63e-6 / 3.05e-5 |
| **跨因子 CSE 逐比特等价** | 435 开源因子（FP64 / FP32）+ 200 随机复杂表达式（含 1 MiB 极限缓存驱逐） | 开启 vs 关闭跨因子 Stage 复用：**0 bits 差异**、0 新增核、0 spills、0 bytes 显存泄漏 |
| **随机表达式差分压力验证** | 覆盖全部 52 类算子与 1..5,718 共 9 种截面宽度，三路比对（纯 NumPy 解释器 vs 优化全开 vs 优化全关） | **709 / 709 通过**；优化开/关逐比特一致；所有排序核 **0 spills**；显存增长 **0 bytes** |

</details>

<a id="a100-benchmarks"></a>

<details>
<summary>双 A100 · 日线、5 分钟与 1 分钟反转策略网格</summary>

**硬件与软件环境**：2× NVIDIA A100-SXM4-40GB（sm_80，单卡 108 SMs / 40,536 MiB VRAM，卡间拓扑 PHB **无 NVLink**），Python 3.12.3，PyTorch 2.11.0+cu128，Triton 3.6.0，Ray 2.61.0。

**5,718 个标的的反转网格，v1.6.0 → v1.7.0**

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

</details>

<details>
<summary>双 A100 · 16 类策略的 180,384 组参数连续测试</summary>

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

<details>
<summary>RTX 4060 Laptop · 435 和 1,035 个因子的公共计算复用</summary>

| 场景 | 因子数 & 面板 | 评估指标 | 关闭复用（热态） | 开启复用（热态） | 加速比 | Stage 跳过率 | 峰值 VRAM | 逐比特误差 / 泄漏 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **开源全库** | 435 (1,523 × 5,718) | ic + rank_ic | 15.709 s (27.69 /s) | **12.752 s** (**34.11 /s**) | **1.232×** | **46.00%** | 5,004.0 MiB | **0 bits** / **0 B** |
| **挖掘规模** | 1,035 (1,024 × 2,048) | ic + rank_ic | 9.705 s (106.64 /s) | **5.949 s** (**173.98 /s**) | **1.631×** (复测 1.671×) | **66.13%** | 2,918.1 MiB | **0 bits** / **0 B** |
| **组合回测** | 101 (1,523 × 5,718) | ic + long_short | 3.456 s (29.23 /s) | **3.162 s** (31.94 /s) | **1.093×** | **14.45%** | 1,263.9 MiB | **0 bits** / **0 B** |

> 借助跨因子 Stage CSE（跳过 46% 重复阶段）与共享收益预排序，单张 **8 GB 笔记本 RTX 4060** 跑完 435 个全市场日线因子仅需 **12.75 s**。

</details>

<details>
<summary>RTX 4060 Laptop · 50,000 根行情与 17.86 亿行数据降频</summary>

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

<details>
<summary>双 RTX 3090 · v1.9 开发阶段的调度实测</summary>

这组较早的开发测试使用两张 24 GB 的 RTX 3090。另一组调度测试见 [RTX 3080 实测报告](./docs/benchmarks.md)。

| 验证维度 | 场景（2× RTX 3090） | 实测表现 | 工程亮点 |
| :--- | :--- | :--- | :--- |
| **运行时微校准** | 自动探测 sm_86 排序切换阈值与 FP64/32 比值 | 热校准 84.9 ms / 缓存命中 **0.21 ms** | 彻底移除卡型硬编码，自动适配任意新卡，全程 0 spills |
| **同构双卡加速** | 日线 MACD (8,192) / 双 cs_rank (16,384) | MACD 54.85 s → 31.87 s（dispatch **1.88×**）<br>双 cs_rank 126.35 s → 67.60 s（dispatch **1.95×**） | 接近线性扩展，双卡尾差仅 12.3–12.7 ms |
| **WGSS 动态派块** | static vs guided 调度尾延迟对比 | MACD 198.8 → 8.6 ms；Top-K 32.1 → 1.1 ms；10 万组合 60.3 → 0.39 ms | 尾延迟收窄 **23×–30×**，10 万组合双卡收尾差仅 **0.39 ms** |
| **硬件级异构限显存** | 将 GPU1 显存强行限制为 GPU0 的 6% / 10% | Top-K：static 15.16 s → guided 14.55 s<br>1,035 因子：20.18 s → 16.06 s（dispatch 1.44×） | **零木桶退化**：GPU0 保持大微批/大缓存，GPU1 自动缩减微批与缓存，零 OOM |
| **多卡跨因子 CSE** | 435 开源因子 / 1,035 挖掘因子 | 435 因子冷 118.67 s → 23.01 s (**5.16×**)<br>1,035 因子 25.14 s → 13.10 s (**1.92×** E2E / 2.18× dispatch) | 每卡独立 Belady Stage 缓存，Stage 跳过率 49%–64% |

</details>

<a id="limitations"></a>
## 研究假设与限制

- **价格处理** · 行情按原值读取。若研究需要复权，请在计算收益前处理。
- **交易约束** · 交易掩码对买卖双方采用相同规则。Studio 未模拟涨跌停导致的单侧交易限制、冲击成本和借券成本。
- **窗口参数** · Python 中的 `delay`、`shift` 与 `rolling_*` 使用固定整数窗口。Studio 会按固定窗口对网格分组。暂不支持原生 `rolling_quantile`。
- **独立验证** · 网格排名使用了历史数据。评估选出的策略时，请保留未参与筛选的独立时段。

<a id="trailer"></a>
## 项目宣传片

https://github.com/user-attachments/assets/db204672-33ae-4ddd-afaf-be81d5ebc6ab

<div align="center">

**48 秒宣传片** · 点击扬声器开启声音 · [下载原片（1080p60，46 MB）](https://github.com/2077wateR/Sandevistan/raw/refs/heads/media/Sandevistan.mp4) · [静音预览与测试说明](https://github.com/2077wateR/Sandevistan/blob/media/README.md)

</div>

项目封面 · [深色版](./assets/hero-dark.svg) · [浅色版](./assets/hero-light.svg)

<a id="community"></a>
## 反馈与贡献

遇到数值偏差、显存异常或性能回退时，请在 [Issues](https://github.com/2077wateR/Sandevistan/issues) 提供最小复现示例、预期和实际结果、显卡型号与显存、Python / PyTorch / Triton 版本和输入规模。界面问题请附浏览器、界面语言与复现步骤。

欢迎改进算子、交易模拟和多卡调度。提交 [Pull Request](https://github.com/2077wateR/Sandevistan/pulls) 时，请附正确性测试或可复现的性能对照。

[MIT 许可证](./LICENSE) · [返回工作台导览](#studio) · [English](./README.md)
