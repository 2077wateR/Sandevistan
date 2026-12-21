<div align="left">
  <h1><img src="./assets/studio-mark.svg" width="32" height="36" align="absmiddle" alt=""> Sandevistan</h1>

**English** · [简体中文](./README_ZH.md) &nbsp; / &nbsp; **[Install](#install)** · [Python quick start](#quickstart) · [API](#api-reference) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Trailer](#trailer) · [Feedback](#community)

</div>

Build and backtest factor strategies on NVIDIA GPUs. Use **Studio** in your browser or write **Python** expressions that Sandevistan [compiles into Triton kernels](#why).

<a id="studio"></a>
## Sandevistan Studio

[Workbench](#workbench) · [Strategies](#library) · [Database](#database) · [History](#history) · [Compute](#compute) · [Reports](#reports) · [AI assistant](#assistant) · [RD-Agent](#rd-agent)

<a id="workbench"></a>
### Workbench · Price–volume reversal

Choose **English** in the top-right language menu. In **Backtest settings**, select **Simulated market** with 160 instruments. Open **Templates → Price-volume reversal**. This strategy favors recent losers and lowers the score of instruments with unusually high volume.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-workbench-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-workbench-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-workbench-dark.png">
  <img src="./assets/studio/en-workbench-light.png" alt="Factor editor, 12 parameter sets and the 2024 return curve for set #02 against an equal-weight benchmark" width="100%">
</picture>

Open **Set periods** and choose **2024-01-02** through **2025-12-31**, then **By year → Apply dates → Run backtest**. Studio runs **12 sets × 3 periods = 36 backtests**. Select `#02` and **Period 2** (2024) to match the chart above.

<details>
<summary>Factor editor · Operators and parameter grid</summary>

Search for `rolling_` in **Operators** and select a function to insert it at the cursor. Finish the expression with `score = ...`.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-operators-dark.png">
  <img src="./assets/studio/en-operators-light.png" alt="Operator search with rolling mean, sum and standard deviation" width="540" loading="lazy"></picture></p>

**Edit grid** accepts lists or ranges. The example uses `window = 3, 5, 10`, `period = 10, 20` and `weight = 0.2, 0.4`.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-grid-editor-dark.png">
  <img src="./assets/studio/en-grid-editor-light.png" alt="Parameter names and values that generate the 12 combinations" width="660" loading="lazy"></picture></p>

</details>

<details>
<summary>Backtest settings · Calendar, comparison periods, portfolio and fees</summary>

Choose both dates in the calendar or use the keyboard button to type them.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-calendar-dark.png">
  <img src="./assets/studio/en-calendar-light.png" alt="Date picker with a two-year range ending in December 2025" width="377" loading="lazy"></picture></p>

**By year** keeps the full period and adds one independent test for each year.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-dates-dark.png">
  <img src="./assets/studio/en-dates-light.png" alt="Main period, two annual comparisons and a preview of the 36 backtests" width="660" loading="lazy"></picture></p>

Select **Long/short by rank** and set each side independently. This example keeps the default top 20% long and bottom 20% short, with equal weights within each side. Rebalance every five trading days, charge 3 basis points per side and lag the signal by one trading day.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-settings-dark.png">
  <img src="./assets/studio/en-settings-light.png" alt="Simulated daily data, dates, long and short percentages, rebalance frequency, fees and signal lag" width="660" loading="lazy"></picture></p>

</details>

<a id="library"></a>
### Strategies · Templates and drafts

Start from one of six templates, star a draft or duplicate it before changing the formula. Export a strategy as JSON to share its code and settings without the data, credentials or run history.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-library-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-library-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-library-dark.png">
  <img src="./assets/studio/en-library-light.png" alt="Saved strategy cards with favorites, parameter counts and portfolio settings" width="100%" loading="lazy">
</picture>

<details>
<summary>Browse templates and edit a saved strategy</summary>

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-templates-dark.png">
  <img src="./assets/studio/en-templates-light.png" alt="Six templates for reversal, momentum, volatility, MACD and RSI strategies" width="540" loading="lazy"></picture></p>

Choose **Edit** to change a draft in place while keeping the current strategy open in the workbench.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-library-editor-dark.png">
  <img src="./assets/studio/en-library-editor-light.png" alt="Edit a strategy name, expression, grid and backtest settings from its card" width="844" loading="lazy"></picture></p>

</details>

<a id="workspace"></a>
## Data, history and compute

<a id="database"></a>
### Database · Inspect market data

Filter the **Stock library** by market or source. Select stocks across pages and choose **Add to dataset** to create or update a local dataset. In **My datasets**, you can rename it, add or remove members, or delete it. Each dataset keeps its own copy of daily prices.

**Add CSV** and **Add Parquet** open a form showing required fields, optional columns and a downloadable example. Choose a file, confirm its name and market, then select **Import file**. Check date coverage before selecting **Use for backtest**. The example file `SDV-160.csv` was generated from the simulated market for this tour.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-database-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-database-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-database-dark.png">
  <img src="./assets/studio/en-database-light.png" alt="Nine matching instruments with date ranges, 60-day price trends, closing prices and volume" width="100%" loading="lazy">
</picture>

<details>
<summary>Inspect an instrument’s daily prices and export its history</summary>

Open `SDV003` and select a point on the chart to jump to the corresponding row. **Export all daily prices** saves just this instrument.

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-prices-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-prices-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-prices-dark.png">
  <img src="./assets/studio/en-prices-light.png" alt="SDV003 closing prices and daily open, high, low, close, volume and trading value" width="824" loading="lazy">
</picture></p>

</details>

<a id="history"></a>
### History · Compare saved runs

Select two to four runs to compare them side by side. Each row shows the parameter set with the highest Sharpe ratio over that run’s **main period**. The winner can differ from the one you picked for 2024.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-history-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-history-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-history-dark.png">
  <img src="./assets/studio/en-history-light.png" alt="Three saved backtests selected for comparison in History" width="100%" loading="lazy">
</picture>

<details>
<summary>Compare price–volume reversal, moving average momentum and low volatility</summary>

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-compare-dark.png">
  <img src="./assets/studio/en-compare-light.png" alt="Side-by-side returns, risk metrics and charts for three strategies over the same two years" width="860" loading="lazy"></picture></p>

</details>

<a id="compute"></a>
### Compute · Select GPUs

Check CUDA availability, memory usage and load, then select your GPUs. This example uses one **RTX 4060 Laptop GPU**. Selecting two or more GPUs turns on **Adaptive** scheduling. The first batch counts toward the results, and Studio assigns later batches by measured speed.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-compute-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-compute-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-compute-dark.png">
  <img src="./assets/studio/en-compute-light.png" alt="A local RTX 4060 Laptop GPU selected in Compute with no remote nodes" width="100%" loading="lazy">
</picture>

<details>
<summary>Select compute devices and configure a remote GPU</summary>

Use the GPU picker in the top bar to combine local GPUs with GPUs on trusted remote nodes. With no GPU selected, the Run button is disabled. When there are fewer tasks than GPUs, the last GPUs selected stay on standby.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-gpu-picker-dark.png">
  <img src="./assets/studio/en-gpu-picker-light.png" alt="Device picker with GPU 0 checked" width="540" loading="lazy"></picture></p>

Choose **Add remote GPU**, enter the SSH details and select Linux or Windows. Studio sets up new nodes automatically. Review the [multi-GPU setup guide](./studio/README.md#本机和远程显卡一起回测) before approving a transfer. The backtest dialog shows the [market data sync status](./studio/README.md#提前同步日线行情) of each participating auto-setup node. Single- and multi-GPU runs require up-to-date copies on these nodes. You can sync missing or outdated copies from the dialog. Once all copies are ready, confirm to submit the job. Studio checks the local sync records and the workers verify the slices they read. Existing projects still require a manual data update and a separate check for multi-GPU runs. Custom, CSV, Parquet and Twelve Data backtests require local GPUs or synced auto-setup nodes even for a single GPU.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-node-dark.png">
  <img src="./assets/studio/en-node-light.png" alt="Remote GPU form with SSH authentication and Linux or Windows selection" width="540" loading="lazy"></picture></p>

</details>

<a id="reports"></a>
## Backtest reports

[Grid results](#grid-results) · [Period comparison](#periods) · [Heatmap](#heatmap) · [Factor analysis](#factor-analysis) · [Monthly returns](#monthly) · [Daily results](#daily) · [Charts and filters](#report-details)

<a id="grid-results"></a>
### Grid results · Rank parameter sets

Select 2024 and sort the 12 rows by Sharpe ratio. **`#02`** ranks first at **0.92**. Select the row to update the return curve in the workbench.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-grid-results-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-grid-results-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-grid-results-dark.png">
  <img src="./assets/studio/en-grid-results-light.png" alt="2024 Sharpe ranking with set #02 first, followed by #06 and #05" width="100%" loading="lazy">
</picture>

<a id="periods"></a>
### Period comparison · Test the same set across years

Keep `#02` fixed. It returned **+6.69% in 2024**, **−13.55% in 2025** and **−6.77% over the full two years**. Each run starts with fresh positions. **Export CSV** here includes all 36 combinations of parameters and periods.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-periods-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-periods-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-periods-dark.png">
  <img src="./assets/studio/en-periods-light.png" alt="Full-period and annual returns, drawdowns and Sharpe ratios for the same parameters" width="100%" loading="lazy">
</picture>

<a id="heatmap"></a>
### Heatmap · Change one parameter at a time

Return to 2024 and fix `weight = 0.4`. At `period = 10`, increasing `window` from 3 to 5 to 10 lowers the Sharpe ratio from **0.92** to **0.66** and then **0.18**. Select any cell to inspect its curve.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-heatmap-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-heatmap-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-heatmap-dark.png">
  <img src="./assets/studio/en-heatmap-light.png" alt="2024 Sharpe ratios across three reversal windows and two volume periods with weight fixed at 0.4" width="100%" loading="lazy">
</picture>

<a id="factor-analysis"></a>
### Factor analysis · Compare IC and Rank IC

Compare scores with forward returns using the information coefficient (IC) and their ranks using Rank IC. **`#03`** leads on mean IC in 2024, while **`#02`** leads on portfolio Sharpe.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-factor-analysis-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-factor-analysis-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-factor-analysis-dark.png">
  <img src="./assets/studio/en-factor-analysis-light.png" alt="Mean IC, ICIR, Rank IC, win rates and valid trading days for the 12 parameter sets" width="100%" loading="lazy">
</picture>

<a id="monthly"></a>
### Monthly returns · Follow a continuous run

Choose the **Main period** and `#02`. The 2025 row totals **−12.61%** after fees because positions carry over from 2024. The separate 2025 test above starts from cash and returns **−13.55%**.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-monthly-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-monthly-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-monthly-dark.png">
  <img src="./assets/studio/en-monthly-light.png" alt="Monthly compounded returns after fees and annual totals for the continuous two-year run" width="100%" loading="lazy">
</picture>

<a id="daily"></a>
### Daily results · Check a settlement date

Look up a settlement date to check the strategy against the equal-weight benchmark. On **2025-12-31** the strategy returned **−0.19%** and the benchmark **+1.00%**. Export this tab for the selected set and period.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-daily-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-daily-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-daily-dark.png">
  <img src="./assets/studio/en-daily-light.png" alt="Daily strategy and benchmark returns, drawdown, two-way turnover, IC and Rank IC for set #02" width="100%" loading="lazy">
</picture>

<a id="report-details"></a>
## Report controls and charts

<details>
<summary>Filter the grid and turn a parameter set into a strategy</summary>

In the 2024 grid, choose **Filter** and set **Min. Sharpe** to `0.5`. Four sets remain visible. The CSV export still includes all 12 sets for this period.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-filter-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-filter-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-filter-dark.png">
  <img src="./assets/studio/en-filter-light.png" alt="Four sets meet the minimum Sharpe ratio of 0.5 in 2024" width="100%" loading="lazy">
</picture>

Open **Details** on `#02`. **Create strategy from set** saves the chosen values in a new strategy.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-set-detail-dark.png">
  <img src="./assets/studio/en-set-detail-light.png" alt="Set #02 with its risk, performance, turnover and factor statistics and an option to create a strategy" width="540" loading="lazy"></picture></p>

</details>

<details>
<summary>Compare all parameter sets across periods</summary>

Under **Period comparison**, choose **All sets** and **Total return**. Select a value to open the curve for that parameter set and period.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-all-sets-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-all-sets-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-all-sets-dark.png">
  <img src="./assets/studio/en-all-sets-light.png" alt="Full-period, 2024 and 2025 returns for each parameter set in the grid" width="100%" loading="lazy">
</picture>

</details>

<details>
<summary>Explore drawdown, daily returns and IC in the expanded chart</summary>

Expand the chart for `#02` over the **Main period**. Focus the plot and use the arrow keys to move one settlement day at a time, or press `End` to inspect the final day.

**Drawdown** reached **−18.15%** at its deepest and ended at **−13.82%**.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-drawdown-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-drawdown-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-drawdown-dark.png">
  <img src="./assets/studio/en-drawdown-light.png" alt="Two-year drawdown for the strategy and equal-weight benchmark, with the final day selected" width="100%" loading="lazy">
</picture>

**Daily** compares the strategy and benchmark one session at a time.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-daily-chart-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-daily-chart-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-daily-chart-dark.png">
  <img src="./assets/studio/en-daily-chart-light.png" alt="Daily strategy and equal-weight returns with the December 31, 2025 values highlighted" width="100%" loading="lazy">
</picture>

**IC** overlays the daily information coefficient and Rank IC.

<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-ic-chart-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-ic-chart-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-ic-chart-dark.png">
  <img src="./assets/studio/en-ic-chart-light.png" alt="IC and Rank IC fluctuations across 521 settlement days" width="100%" loading="lazy">
</picture>

</details>

[Back to the report tabs](#reports) · [Back to Studio](#studio)

<a id="assistant"></a>
## AI assistant

Open **AI assistant** and type `/skills`. Use `/workspace` to inspect the current strategy or `/backtest` to review the expression, grid, periods and GPU before confirming a run.

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-assistant-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-assistant-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-assistant-dark.png">
  <img src="./assets/studio/en-assistant-light.png" alt="AI assistant showing the RD-Agent, backtest and workspace commands for the current strategy" width="620" loading="lazy">
</picture></p>

<details>
<summary>Inspect the current strategy and preview a backtest</summary>

Send `/workspace Show the current strategy` to check the formula, parameter values and portfolio rules.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-workspace-dark.png">
  <img src="./assets/studio/en-workspace-light.png" alt="Response to the workspace command with the reversal formula and three parameter lists" width="620" loading="lazy"></picture></p>

**Backtest plan** adds a GPU selection and the confirmation button.

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-backtest-plan-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-backtest-plan-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-backtest-plan-dark.png">
  <img src="./assets/studio/en-backtest-plan-light.png" alt="Backtest plan with the reversal formula, 12 parameter sets, three periods and local GPU selection" width="660" loading="lazy">
</picture></p>

</details>

<details>
<summary>Search past chats and open research history</summary>

**Chat history** is stored in this browser. Use **View research history** to revisit saved studies.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-chat-history-dark.png">
  <img src="./assets/studio/en-chat-history-light.png" alt="Searchable chat history with strategy, research, backtest and skills conversations" width="620" loading="lazy"></picture></p>

</details>

<details>
<summary>Help &amp; preferences · Language and appearance</summary>

Use the language menu in the top bar to switch from Simplified Chinese to **English**, Japanese or Korean. In **Help & preferences**, choose a light or dark theme or follow the system setting.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-preferences-dark.png">
  <img src="./assets/studio/en-preferences-light.png" alt="Help and preferences with English selected, theme controls, shortcuts and report guidance" width="540" loading="lazy"></picture></p>

</details>

<a id="rd-agent"></a>
## RD-Agent research

Try `/rd-agent Research a short-term reversal signal using price and volume`. To start a study, configure a Chat Completions model, install RD-Agent when prompted and review the dates, objective and API call budget.

<details>
<summary>Set up a model, preview the request and adjust the research plan</summary>

**API settings** connects Studio to a model. Requests may incur charges from your provider.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-api-settings-dark.png">
  <img src="./assets/studio/en-api-settings-light.png" alt="Blank API settings with service URL, optional key and model ID" width="540" loading="lazy"></picture></p>

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-rd-agent-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-rd-agent-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-rd-agent-dark.png">
  <img src="./assets/studio/en-rd-agent-light.png" alt="Proposed price–volume research task and its model setup prompt" width="620" loading="lazy">
</picture></p>

In **Edit research plan**, choose two research periods and reserve the final dates for validation. Studio ranks candidates by their weaker research score and tests only the finalists on the holdout.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-research-settings-dark.png">
  <img src="./assets/studio/en-research-settings-light.png" alt="Two research windows, one holdout, three rounds, three candidates per round and two finalists" width="660" loading="lazy"></picture></p>

</details>

A local test service supplied nine predefined formulas for this example. RD-Agent and Studio evaluated them on the simulated market. Three-day reversal ranked first in research. Neither finalist had positive Rank IC in all three periods.

<p align="center"><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="./assets/studio/en-research-result-mobile-dark.png">
  <source media="(max-width: 600px)" srcset="./assets/studio/en-research-result-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="./assets/studio/en-research-result-dark.png">
  <img src="./assets/studio/en-research-result-light.png" alt="Nine candidates and two finalists, with the first-ranked reversal formula and its research and holdout metrics" width="660" loading="lazy">
</picture></p>

[Studio guide (Chinese)](./studio/README.md) · [Assistant commands (Chinese)](./studio/README.md#ai-助手) · [RD-Agent setup and data access (Chinese)](./studio/README.md#聊天里的-rd-agent-工具) · [Back to Studio](#studio)

<a id="install"></a>
## Installation

Backtests require an **NVIDIA GPU with CUDA**. You can edit strategies and read saved reports without one. To build Studio from source, install **Node.js 24 and npm**. The [Windows and Linux preview installers](https://github.com/2077wateR/Sandevistan/releases/tag/v1.7.0-preview.1) may predate some features shown above.

<a id="linux"></a>
### Linux x86-64

Use Python 3.10 or newer. The project specifies NumPy ≥ 1.24, `torch>=2.8,<2.16` and `triton>=3.4,<3.10`. Let PyTorch select a [matching Triton version](./docs/compatibility.md#choosing-a-build).

```bash
git clone https://github.com/2077wateR/Sandevistan.git
cd Sandevistan
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[io]"
./studio/start.sh
```

For Python only, stop after installation. To use Ray, install `python -m pip install -e ".[io,cluster]"` instead. Triton 3.4 and 3.5 use an experimental sorting fallback that may need more memory and time.

<a id="windows"></a>
### Windows x64 preview

Open PowerShell at the repository root. The [Windows guide](./docs/windows.md#english) recommends Python 3.12, PyTorch 2.11.0+cu128 and `triton-windows==3.6.0.post26`. WSL is optional. For an offline kit, replace the first command with `.\install-offline.cmd`.

```powershell
.\install-windows.cmd
.\studio\start.cmd
```

Open **[Studio on this machine](http://127.0.0.1:8796/)** and [run the example](#workbench). No data subscription or model API key is required for the backtest.

<details>
<summary>Check one or two Windows GPUs</summary>

The installer checks GPU 0. With two visible GPUs, run `.\.venv\Scripts\python.exe -m sandevistan.check --devices 0 1`. SM 7.5 support is experimental. The [preview tests](https://github.com/2077wateR/Sandevistan/releases/tag/v1.7.0-preview.1) compared 52 parameter sets on two RTX 2080 Ti GPUs in both device orders against a single-GPU reference.

</details>

<a id="quickstart"></a>
## Python quick start

Run the formula behind **`#02`** from the repository root. The example reads a daily CSV with `date,code,close,volume` and one row per instrument per day. Use the simulated data below or substitute your own file and adjust the dates.

<details>
<summary>Generate demo-daily.csv from Studio’s built-in market</summary>

With the source checkout and CUDA available, run this once. It includes data before 2024 to warm up the rolling window. The file opens in exclusive creation mode to protect any existing copy.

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

The score is delayed by one trading day. With `end_mode="signal"`, the last position date is December 30 and its return settles on December 31. In the illustrated run, the two-year Sharpe ratio was **−0.44** and maximum drawdown was **18.15%**. To use the entire file, omit `start`, `end` and `end_mode`.

<a id="api-reference"></a>
## API

The [Python reference](./docs/api.md) covers loading, compilation, backtesting, parameter sweeps and exports. The examples below use your own market data. Replace the sample paths before running them.

<details>
<summary>Load CSV or Parquet, resample intraday bars and backtest a Top-30 portfolio</summary>

`sdv.load` reads a file, a directory, a glob pattern or a list of paths. It detects `trade_time`, `datetime`, `timestamp` or `date`, recognizes `vol` as `volume` and can use the filename stem for a single-instrument CSV without `code`. Set `date_partitioned=True` only for files partitioned by day.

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

Use `session="cn_a"` for intraday Chinese A-share sessions. Drop `column_map` for standard column names and `freq` for native bars. With pandas installed, `report.to_dataframe()` returns daily returns, turnover and net asset value.

</details>

<details>
<summary>Search 64 MACD parameter sets on one GPU</summary>

`sdv.grid_search` takes aligned parameter vectors. Form the Cartesian product first, then read ICIR and portfolio Sharpe in the same order as the input combinations.

```python
import itertools
import sandevistan as sdv

data = sdv.load("path/to/your_daily_data.parquet", start_date="2021-01-01")

# Parameterized MACD histogram expression
_, _, hist = sdv.macd(
    data.close,
    fast=sdv.param("fast"),
    slow=sdv.param("slow"),
    signal=sdv.param("signal"),
)

# Aligned per-combination parameter vectors (MACD requires fast <= slow)
combos = list(itertools.product([6, 8, 12, 16], [20, 26, 36, 52], [5, 7, 9, 12]))
params = {
    "fast": [f for f, _, _ in combos],
    "slow": [s for _, s, _ in combos],
    "signal": [q for _, _, q in combos],
}

# Jointly evaluate IC and Top-30 portfolio metrics on GPU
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
<summary>Evaluate multiple factors, then distribute a grid or Alpha101 with Ray</summary>

Only the last two calls require Ray and two GPUs. Each worker needs access to the source files. For direct access to local or remote GPUs, see the [multi-GPU guide](./docs/remote-grid.md#running-the-example).

```python
import sandevistan as sdv

# 1) Single-GPU batch factor evaluation (auto Multi-Factor Stage CSE + shared return sort)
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

# 2) Multi-GPU parameter grid search (workers load directly from your data_source)
cluster_grid = sdv.cluster_grid_search(
    lambda d: sdv.macd(d.close, fast=sdv.param("fast"), slow=sdv.param("slow"), signal=sdv.param("signal"))[2],
    params={"fast": [6, 8, 12, 16], "slow": [20, 26, 36, 52], "signal": [5, 7, 9]},
    data_source="path/to/your_daily_data.parquet",
    load_kwargs={"freq": "1d", "start_date": "2020-01-01"},
    metrics=("ic",),
    num_gpus=2,
)

# 3) Multi-GPU evaluation of all 101 built-in Alpha101 factors (or your own factor dict)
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
### Parameters and operators

The Studio example sets its own fees, signal lag and rebalance interval. When using Python, check the defaults for the function you call.

<details>
<summary>sdv.load · Fields, dates, sessions and caching</summary>

Returns a **MarketData** object exposing data.dates, data.codes, data.close (or data["field"]), data.fwd_ret, data.tradable_mask, and data.annual_periods.

| Parameter | Default | Modes & Description |
| :--- | :--- | :--- |
| **sources** | *(required)* | Single CSV / Parquet file, directory (recursive scan), glob pattern, or list of paths |
| **fields** | ("open", "high", "low", "close", "volume", "amount") | Numeric fields to load; missing fields are skipped while label price & volume are read internally |
| **date_col** | None | Timestamp column name; None auto-detects trade_time / datetime / timestamp / date |
| **code_col** | "code" | Asset identifier column; single-asset CSVs missing this column fall back to filename stem |
| **column_map** | None | Source-to-target rename dict, e.g. {"ts": "date", "vol": "volume"}; auto-maps vol when None |
| **freq** | None | Target resample frequency such as "5m", "15m", "60m", "1d"; None keeps native bars |
| **session** | "calendar" | Calendar bins by default. Intraday cn_a uses Shanghai time, keeps 09:25–11:30 and 13:00–15:00, and assigns the opening auction to the first bin |
| **agg_map** | None | Custom per-field aggregations: first / max / min / last / sum / mean |
| **start_date / end_date** | None | Filter by row timestamps, including both dates |
| **date_partitioned** | False | Skip files by date only for guaranteed daily partitions |
| **fwd_horizon** | 1 | Forward return label horizon in bars |
| **price_mode** | "close_to_close" | Label formula: **close_to_close** or **next_open_to_open** |
| **cache_dir** | ".sdv_cache" | mmap cache directory (cache hits skip Polars entirely); set None to disable caching |
| **device** | "cuda" | Target PyTorch device ("cuda", "cuda:0", "cpu", etc.) |

</details>

<details>
<summary>sdv.quick_backtest · Trading dates, portfolio and costs</summary>

| Parameter | Default | Modes & Description |
| :--- | :--- | :--- |
| **signal** | *(required)* | Lazy Expr, CUDA Tensor, or NumPy array of shape [T, N] |
| **data** | *(required)* | MarketData returned by sdv.load() |
| **start / end** | None | Backtest date bounds; start=None automatically skips expression lookback to the first finite score row |
| **end_mode** | "settled" | Mask returns settling after end. Set "signal" to retain labels by signal date |
| **return_mode** | "daily" | Multi-bar labels require "rebalance" and rebalance_every equal to fwd_horizon |
| **mode** | "top_k" | Portfolio construction mode:<br>• **top_k**: equal-weight long top top_k (or top top_pct fraction) names<br>• **quantiles**: quantiles long-only buckets plus long-short spread Q_top − Q_01<br>• **long_short**: returns only the top-minus-bottom portfolio |
| **top_k** | 30 | Fixed holding count in top_k mode (overridden if top_pct is supplied) |
| **top_pct** | None | Top fraction in (0, 1] for top_k mode (e.g. 0.1 for top 10%) |
| **quantiles** | 10 | Number of quantile buckets (≥ 2) for quantiles / long_short modes |
| **long_pct / short_pct** | None / None | In long_short mode, set both fractions to override the outer buckets. For example, 0.10 and 0.15 select the top 10% and bottom 15%. Use positive multiples of 0.0001 with a sum of at most 1 |
| **rebalance_every** | 1 | Rebalance cadence in bars; suspended assets lock positions cleanly without forced turnover |
| **fee_rate** | 0.001 | One-way transaction cost rate (0.001 = 10 bps) |
| **annual_periods** | None | Annualization periods; None inherits data.annual_periods (252 for daily) |
| **split_half** | True | Automatically includes first-half / second-half stability breakdown in the report |
| **slices** | None | Custom evaluation windows, e.g. {"2024": ("2024-01-01", "2024-12-31")} |
| **compute_dtype** | "float32" | Execution precision: **float32** (fastest) or **float64** (highest precision) |

> **StrategyReport** exposes **report.show(digits=2)**, **report.to_dataframe()**, and **report.metrics** (annual_return, annual_vol, sharpe, max_drawdown, calmar, avg_turnover, win_rate).

</details>

<details>
<summary>sdv.PortfolioConfig · Grid search and factor evaluation</summary>

| Parameter | Default | Description |
| :--- | :--- | :--- |
| **mode** | "quantiles" | **quantiles** / **long_short** / **top_k** |
| **quantiles** | 5 | Number of quantile groups (≥ 2) |
| **long_pct / short_pct** | None / None | Same fractions as in quick_backtest. Omit both to use the outer quantile groups in long_short mode |
| **top_k / top_pct** | None / None | Mutually exclusive selectors for top_k mode |
| **rebalance_every** | 1 | Rebalance interval in bars |
| **fee_rate** | 0.001 | Transaction cost rate |
| **annual_periods** | 252 | Annualization factor |
| **return_mode** | "daily" | Return accounting mode: **daily** (mark-to-market every bar) or **rebalance** |

</details>

<details>
<summary>Execution, compilation, metrics and factor combination</summary>

| Function / Config | Parameters & Defaults | Modes & Behavior |
| :--- | :--- | :--- |
| **sdv.compute** | (exprs, *, config=None, use_cuda_graph=None) | Compiles and evaluates one or more expressions into float32 CUDA tensors; set use_cuda_graph=True for static-shape Graph replay |
| **sdv.CompileConfig** | compute_dtype="float64", block_n=128, pointwise_block=1024, fuse_epilogues=True, fuse_online_ic="auto", use_cuda_graph=False, locality_first=True, reuse_param_subgraphs=True | Controls fusion precision, online IC routing, locality-first VRAM scheduling, and partial-param subgraph reuse; use float32 for large sweeps |
| **sdv.grid_search** | (expr, params, forward_returns, *, metrics=("ic",), slices=None, param_chunk_size="auto", config=None, warmup_bars=None, fuse_online_ic=None, portfolio_config=None, tradable_mask=None, aligned_params=False, dates=None) | metrics accepts any subset of ic / rank_ic / portfolio / long_short / top_k; auto chunking adapts to live VRAM & SM count and enables online IC fusion under memory pressure |
| **sdv.eval_factors** | (factors, forward_returns, *, data=None, metrics=("ic", "rank_ic"), slices=None, dates=None, warmup_bars=None, config=None, portfolio_config=None, tradable_mask=None, reuse_factor_stages="auto", cache_vram_mb=None, vram_safety_margin_mb=None) | Evaluates a named factor dictionary; reuse_factor_stages="auto" enables cross-factor Stage CSE & shared return pre-sorting |
| **sdv.cs_ic** | (x, fwd_ret, method="spearman") | Cross-sectional IC per bar; method is **spearman** (default) or **pearson** |
| **sdv.combine_factors** | (factors, fwd_ret=None, *, method="icir", win=60, lag=None, shrinkage=0.1, min_periods=None) | Strictly lagged multi-factor combination; method supports **equal**, **ic**, **icir** (default), and **max_icir** (shrunk-covariance optimal ICIR weights) |

With unmodified data.fwd_ret from load, IC weights lag by h bars for close-to-close or h + 1 for next-open labels. Supply a safe lag for external or transformed tensors. Equal weighting ignores labels.

</details>

<details>
<summary>sdv.cluster_grid_search and sdv.cluster_eval_factors · Scheduling and devices</summary>

| Parameter | Default | Modes & Description |
| :--- | :--- | :--- |
| **data_source** | *(required)* | Path/directory of CSV or Parquet files (paired with load_kwargs), or an in-memory panel dict |
| **load_kwargs** | None | Dict forwarded to sdv.load (e.g. {"freq": "1d", "start_date": "2020-01-01"}) |
| **num_gpus** | 2 for Ray, inferred for direct grids | If specified, match the selected local device count plus the number of SSH targets. |
| **local_devices** | None | Grid search only. Pass `[0, 1]` for two local GPUs without Ray. Can be combined with `remote_gpu`. |
| **remote_gpu** | None | Grid search only. Pass one [RemoteGPU](./docs/remote-grid.md) or a list of targets to use Linux, WSL 2 or Windows workers without Ray. On trusted Linux, WSL and native Windows accounts, `RemoteGPU(..., cache=True)` retains inputs and kernels and enables incremental uploads. |
| **metrics** | ("ic",) | Same options as grid_search (ic / rank_ic / portfolio / long_short / top_k) |
| **micro_batch_size** | None | Combos per dispatched chunk; None auto-tunes per GPU |
| **scheduling** | "guided" | `cluster_grid_search` uses measured rates for **guided** batches. **static** assigns even contiguous ranges. With `remote_gpu`, **auto** estimates costs before SSH and can skip remote workers. |
| **reuse_factor_stages** | True | cluster_eval_factors only: enables per-GPU cross-factor Stage CSE caching |
| **out_memmap_path** | None | Optional .npy path for streaming huge grid summaries directly to disk (zero-copy mmap read) |
| **placement** | "auto" | Ray placement strategy; auto spans cluster nodes when the local node has no GPUs |

</details>

<details>
<summary>Operator catalog and Alpha101</summary>

| Category | Available Operators |
| :--- | :--- |
| **Pointwise & Logic** | abs, exp, log, sqrt, power, signedpower, sign, maximum, minimum, where, eq, ne, gt, ge, lt, le, logical_and, logical_or, logical_not, ffill, cummax |
| **Lags & Stateful Indicators** | delay, shift, diff, pct_change, ema, ewm_mean, ewm_std, ewm_var, rsi, macd, trange, atr, bbands, drawdown |
| **Rolling Time-Series** | rolling_sum, rolling_mean, rolling_std, rolling_prod, rolling_max, rolling_min (Van Herk O(1)), rolling_corr, rolling_cov (re-anchored O(1)), ts_rank, ts_argmax, ts_argmin, decay_linear |
| **Cross-Sectional** | cs_rank (ties="first" / "average"), cs_demean, cs_zscore, cs_winsorize, cs_scale, cs_neutralize (batched Ridge neutralization) |
| **Multi-Timeframe** | build_timeframe_index, resample_ohlcv, resample_series, align_to_base (mtf_mode="closed" / "live") |
| **Factor Library** | sdv.ALPHA101 (dictionary of all 101 WorldQuant Alpha101 factor builders) |

</details>

<a id="why"></a>
## How the engine works

Sandevistan builds a lazy graph from your Python expressions. It finds repeated calculations, splits the graph into stages and generates Triton kernels. You can change a formula without building a C++ extension.

- **Market data** · Load CSV or Parquet, align dates and symbols, resample bars and cache the panel for later runs.
- **Grid search** · Process parameter sets in batches and accumulate Pearson IC without storing the full time × instrument × parameter tensor.
- **Factor batches** · Reuse shared calculations across factors. For larger jobs, distribute work across GPUs with [direct scheduling](./docs/remote-grid.md#running-the-example) or Ray.

<a id="architecture"></a>
### Engine architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/architecture-en-dark.svg">
  <img src="./assets/architecture-en-light.svg" alt="CSV and Parquet inputs flow through the factor graph, Triton compilation and GPU execution to portfolio and IC results" width="100%" loading="lazy">
</picture>

Explore the [architecture diagrams](./docs/architecture.md#architecture-en) for the engine layers, Ray deployment, grid search and module dependencies.

<a id="benchmarks"></a>
## GPU benchmarks

The runs below measure different workloads. Compare timings within a workload. The [benchmark report](./docs/benchmarks.md#benchmarks-en) records input sizes, cache conditions, memory use and checks against reference outputs.

| Hardware | Workload | Measured time |
| --- | --- | ---: |
| RTX 4060 Laptop · 8 GB | 435 daily factors, IC and Rank IC, warm cache, shared stages off → on | 15.709 s → **12.752 s** |
| 2 × RTX 3080 · 10 GiB each | 100,000 combinations, online Pearson IC, one GPU → two with guided scheduling | 248.740 s → **137.589 s** |
| 2 × A100-SXM4 · 40 GB each | 16 strategy families, 180,384 combinations in one Ray session | **242.32 s** |

[Dual A100 results](#a100-benchmarks) · [Hardware compatibility](./docs/compatibility.md#choosing-a-build)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./assets/metrics-en-dark.svg">
  <img src="./assets/metrics-en-light.svg" alt="Factor accuracy checks, parameter search throughput and GPU memory measurements" width="100%" loading="lazy">
</picture>

<details>
<summary>Correctness · 435 factors and 709 randomized expressions</summary>

| Verification Scope | Coverage | Audited Result |
| :--- | :--- | :--- |
| **Open-Source Factor Zoo** | WorldQuant Alpha101 (101/101) + Qlib Alpha158 (148/158, 10 quantile ops unimplemented) + GTJA Alpha191 (186/191), verified in both FP64 & FP32 vs independent pure NumPy / Pandas oracles | **435 / 435 PASS**; all **870** runs recorded **0 spills**; finite-mask exactness **1.000000**; max normal-domain error (FP64 / FP32): Alpha101 8.88e-16 / 3.05e-5, Alpha158 5.44e-6 / 9.97e-7, Alpha191 7.63e-6 / 3.05e-5 |
| **Cross-Factor CSE Bitwise Parity** | All 435 open factors (FP64 / FP32) + 200 random complex expressions (including 1 MiB extreme cache eviction) | Reuse ON vs OFF: **0 bits mismatch**, 0 new kernels, **0 spills**, **0 bytes** VRAM leak |
| **Random Expression Differential Fuzzing** | Covers all 52 operator classes and 9 widths (1..5,718), 3-way verified (pure NumPy interpreter vs optimizations ON vs OFF) | **709 / 709 PASS**; bitwise identical ON vs OFF; **0 spills** across all sorting kernels; **0 bytes** VRAM growth |

</details>

<a id="a100-benchmarks"></a>

<details>
<summary>Two A100 GPUs · Daily, five-minute and one-minute reversal grids</summary>

**Environment**: 2× NVIDIA A100-SXM4-40GB (sm_80, 108 SMs / 40,536 MiB VRAM per GPU, PHB interconnect **without NVLink**), Python 3.12.3, PyTorch 2.11.0+cu128, Triton 3.6.0, Ray 2.61.0.

**Reversal grid at 5,718 instruments, v1.6.0 → v1.7.0**

Workload: 2× wide cross-sectional ranking (average tie) + 3-slice Pearson IC (FP32). v1.7.0 combines Partial-Param CSE + 1-Slot prefix cache, pure Gluon 4-bit LSD Radix Sort (0 spills), and double-buffered async pinned DMA.

| Tier | Shape [T, N] | Cells / Panel | Grid P | v1.6.0 E2E / Compute | v1.7.0 E2E / Compute | Speedup (E2E / Compute) | v1.7 Throughput (B cells/s) | v1.7 Peak VRAM (% of 40,536 MiB) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| **Tier 1 · 6y Daily** | 1,523 × 5,718 | 8.71M | 16,384 | 73.880 s / 68.510 s | **23.571 s** / **17.988 s** | **3.134×** / **3.809×** | **6.053** / **7.932** | 17,336.56 MiB (42.77%) |
| **Tier 2 · 6y 5m** | 73,104 × 5,718 | 418M | 512 | 121.239 s / 103.229 s | **51.692 s** / **31.556 s** | **2.345×** / **3.271×** | **4.140** / **6.782** | 25,534.90 MiB (62.99%) |
| **Tier 3 · 2y 1m** | 120,000 × 5,718 | 686M | 512 | 198.971 s / 171.126 s | **74.499 s** / **56.188 s** | **2.671×** / **3.046×** | **4.716** / **6.252** | 31,436.71 MiB (77.55%) |
| **Single-GPU Ref · RTX 4060** | 1,523 × 5,718 | 8.71M | 512 | 12.726 s | **4.549 s** | **2.80×** | 0.980 | 8 GB Laptop GPU |

- **Prefix Cache & Async DMA**: On Tier 3 (1m), the 1-Slot prefix cache hit **448 / 512** times (exact theoretical 87.5% ceiling), while double-buffered pinned DMA cut panel load time from 22.15 s to **13.00 s (−41.3%)**.
- **Isolated Radix Sort Ablation (A100)**: Enabling Gluon Radix Sort alone cut Tier 1 compute from 68.510 s to 32.881 s (**2.084×**); kernel-level N = 5,718 speedups hit 2.08×–2.25× (masked), 2.64×–3.10× (tied), and **2.22×–3.63×** (spearman), all **0 spills**.
- **Dual-GPU 435-Factor Evaluation (1,523 × 5,718)**: cold 45.96 s (9.46 factors/s), warm **17.90 s** (**24.31 factors/s**), peak VRAM 2,338.73 MiB, single- vs dual-GPU error **0.0**.

</details>

<details>
<summary>Two A100 GPUs · 180,384 parameter sets across 16 strategy families</summary>

16 strategy families (**180,384** total combos) executed back-to-back in a single Ray session in **242.32 s**. Continuous 50 ms nvidia-smi polling (4,844 samples/GPU) recorded physical peaks of **GPU 0: 33,076 MiB / GPU 1: 33,020 MiB** (< 34,000 MiB), with steady-state memory locked at **[634.375, 578.375] MiB** (**zero leak**).

| Strategy Family | Operator / Workload Profile | Shape [T, N] | Combos P | Throughput | Key Accuracy & Memory Evidence |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **100k Online IC Grid** | Online reduction + mmap output | Daily wide panel | **100,000** | **6,022.9 combos/s** | Wall time **16.60 s**; Driver RSS delta **0.95 MiB**; peak VRAM 1,847.27 MiB |
| **Dual MA + Drawdown Stop** | Stateful fusion | Daily wide panel | Grid | **2,475.6 combos/s** | Single- vs dual-GPU IC diff 0.0 |
| **ATR Momentum / RSI + EMA** | Stateful TA fusion | Daily wide panel | Grid | **1,935.8 / 1,863.4 combos/s** | Max error vs TA-Lib ≤ 2.07e-5 |
| **decay_linear + ts_rank** | Rolling time-series fusion | Daily wide panel | Grid | **1,505.0 combos/s** | Zero-spill execution |
| **Cross-Sectional Pipeline** | winsorize + zscore + scale | Daily wide panel | Grid | **968.7 combos/s** | Max error vs Pandas 4.60e-9 |
| **Top-K Suspension Backtest** | Ranking + locked holdings + fees | Daily wide panel | Grid | **936.7 combos/s** | Single- vs dual-GPU Sharpe max diff 1.33e-15 |
| **Multi-Timeframe Fusion** | Lookahead-free single-loop MTF | 12,000 × 2,048 | Grid | **575.5 combos/s** | Compressed VRAM footprint |
| **Dual cs_rank Reversal** | Wide cross-sectional ranking | 1,523 × 5,718 | 16,384 | **338.9 combos/s** | Max error vs Pandas 0.0 |
| **5-Factor Neutralization** | Ridge cross-sectional regression | Daily wide panel | Grid | **67.5 combos/s** | Stable batched linear solve |
| **5m Full-Market High-Freq** | rolling_corr / MACD / Reversal | 73,104 × 5,718 | 5m grid | **58.2 / 42.4 / 14.9 combos/s** | Peak actor allocation 31,895.44 MiB (zero OOM) |

</details>

<details>
<summary>RTX 4060 Laptop · Reuse across 435 and 1,035 factors</summary>

| Workload | Factors & Panel | Metrics | Reuse OFF (Warm) | Reuse ON (Warm) | Speedup | Stage Skip Rate | Peak VRAM | Bitwise Diff / Leak |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Open Zoo** | 435 (1,523 × 5,718) | ic + rank_ic | 15.709 s (27.69 /s) | **12.752 s** (**34.11 /s**) | **1.232×** | **46.00%** | 5,004.0 MiB | **0 bits** / **0 B** |
| **Mining Scale** | 1,035 (1,024 × 2,048) | ic + rank_ic | 9.705 s (106.64 /s) | **5.949 s** (**173.98 /s**) | **1.631×** (1.671× repro) | **66.13%** | 2,918.1 MiB | **0 bits** / **0 B** |
| **Backtest** | 101 (1,523 × 5,718) | ic + long_short | 3.456 s (29.23 /s) | **3.162 s** (31.94 /s) | **1.093×** | **14.45%** | 1,263.9 MiB | **0 bits** / **0 B** |

> Combining cross-factor Stage CSE (46% stages skipped) with shared return pre-sorting lets a single **8 GB laptop RTX 4060** finish all 435 full-market daily factors in **12.75 s**.

</details>

<details>
<summary>RTX 4060 Laptop · 50,000 bars and resampling 1.786 billion rows</summary>

**50,000-Bar Stress Tracks (RTX 4060 Laptop 8 GB + 16-Core i9-12900HX)**

| Track | Workload & Shape | Sandevistan Result | Comparison / Memory |
| :--- | :--- | :--- | :--- |
| **Long-Series Grid E2E** | 50,000 × 2,048, P = 256 MACD | FP32 **9.09 s** / FP64 **15.47 s** (err 7.45e-09) | **6.15×** faster than 16-core VectorBT TA-Lib (55.84 s); **8.42×** faster than 16-core KunQuant AOT (76.46 s); resident VRAM **232.84 MiB** |
| **3-TF MTF Fusion** | 50,000 × 2,048 | **1.093×** speedup (live single-loop) | **4.00×** (live) / **4.60×** (closed) VRAM compression |
| **Large-Window Rolling** | 50,000 × 2,048, d = 250 | rolling_corr err 2.44e-08; Van Herk max/min err **0** | rolling_corr extra workspace 0 MiB; Van Herk suffix workspace **64.0 MiB** (down from 1.24 GiB) |
| **Full Alpha101** | 50,000 × 1,024, 101 factors | Resident **23.39 s** (E2E 29.70 s) | 101/101 zero OOM, zero inf, 0 spills |

**Native Multi-Frequency Resampling & mmap Loading (28.5 GiB / 1.786B-Row Minute Parquet)**

| Workload | Source → Output Panel | Cold Load (Resample + CUDA Upload + Cache) | Warm mmap Hit (Zero Polars) | Peak Host RSS |
| :--- | :--- | ---: | ---: | ---: |
| 322-Day Daily (1d) | 415M rows → 322 × 5,436 | **5.624 s** | **0.025 s** (222×) | 2,449 MiB |
| 1,523-Day Full (1d) | **1.786B rows** → 1,523 × 5,718 | **26.908 s** (66.39M rows/s) | **0.249 s** | **3,111 MiB** (zero OOM) |
| 1-Month 15m (cn_a) | 28.4M rows → 352 × 5,349 | **1.174 s** | — | 1,750 MiB |
| 1-Month 60m (cn_a) | 28.4M rows → 88 × 5,349 | **0.762 s** | — | 1,380 MiB |

</details>

<details>
<summary>Two RTX 3090 GPUs · v1.9 development measurements</summary>

These earlier development results used two RTX 3090 GPUs with 24 GB each. See the [RTX 3080 report](./docs/benchmarks.md#benchmarks-en) for a separate test of the scheduler.

| Capability | Scenario (2× RTX 3090) | Measured Result | Engineering Highlight |
| :--- | :--- | :--- | :--- |
| **Runtime Micro-Calibration** | Auto-probe sm_86 sort crossovers & FP64/32 ratio | Warm timing 84.9 ms / cache hit **0.21 ms** | Zero GPU-model hardcoding; adapts cleanly to any CUDA GPU, 0 spills |
| **Dual-GPU Scaling** | Daily MACD (8,192) / Dual cs_rank (16,384) | MACD 54.85 s → 31.87 s (**1.88×** dispatch)<br>Dual cs_rank 126.35 s → 67.60 s (**1.95×** dispatch) | Near-linear scaling with 12.3–12.7 ms tail skew |
| **WGSS Guided Scheduling** | static vs guided tail-latency gap | MACD 198.8 → 8.6 ms; Top-K 32.1 → 1.1 ms; 100k grid 60.3 → 0.39 ms | **23×–30×** tighter tail latency; 100k dual-GPU finish gap down to **0.39 ms** |
| **Heterogeneous VRAM Cap** | Hardware-capped GPU1 VRAM to 6% / 10% of GPU0 | Top-K: static 15.16 s → guided 14.55 s<br>1,035 factors: 20.18 s → 16.06 s (1.44× dispatch) | **Zero straggler bottleneck**: GPU0 keeps full batch/cache while GPU1 auto-scales down, zero OOM |
| **Multi-GPU Factor CSE** | 435 open factors / 1,035 mining factors | 435 cold 118.67 s → 23.01 s (**5.16×**)<br>1,035 factors 25.14 s → 13.10 s (**1.92×** E2E / 2.18× dispatch) | Per-GPU Belady Stage cache, 49%–64% stages skipped |

</details>

<a id="limitations"></a>
## Research assumptions

- **Prices** · Data loads as supplied. Apply any required price adjustments before calculating returns.
- **Trading** · The tradability mask treats buys and sells symmetrically. Studio does not model asymmetric price limits, market impact or borrow costs.
- **Windows** · Use fixed integer windows for `delay`, `shift` and `rolling_*` in Python. Studio groups grid entries by fixed windows. Native `rolling_quantile` is unavailable.
- **Validation** · A parameter search selects on historical data. Reserve an independent period when evaluating a chosen strategy.

<a id="trailer"></a>
## Project trailer

https://github.com/user-attachments/assets/db204672-33ae-4ddd-afaf-be81d5ebc6ab

<div align="center">

**48-second trailer** · Unmute for sound · [Download MP4 (1080p60, 46 MB)](https://github.com/2077wateR/Sandevistan/raw/refs/heads/media/Sandevistan.mp4) · [Silent preview and benchmark notes](https://github.com/2077wateR/Sandevistan/blob/media/README.md)

</div>

Project artwork · [Dark cover](./assets/hero-dark.svg) · [Light cover](./assets/hero-light.svg)

<a id="community"></a>
## Feedback and contributions

For a numerical discrepancy, memory spike or performance regression, [open an issue](https://github.com/2077wateR/Sandevistan/issues) with a minimal example, expected and observed results, GPU and VRAM, Python/PyTorch/Triton versions and the input dimensions. For UI issues, include the browser, language and steps to reproduce.

Contributions to operators, market simulation and multi-GPU scheduling are welcome. Include a correctness test or a reproducible timing comparison with your [pull request](https://github.com/2077wateR/Sandevistan/pulls).

[MIT license](./LICENSE) · [Back to Studio](#studio) · [简体中文](./README_ZH.md)
