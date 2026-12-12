# Sandevistan · 48 秒宣传片 / Trailer

**[下载有声版 · Download the film with sound](https://github.com/2077wateR/Sandevistan/raw/refs/heads/media/Sandevistan.mp4)** · MP4 · 1080p60 · 46 MB

静音预览 · Silent preview

[![静音预览 · Silent preview of Sandevistan computing 100,000 information coefficients and backtesting a portfolio](./preview.webp)](https://github.com/2077wateR/Sandevistan/raw/refs/heads/media/Sandevistan.mp4)

[项目主页](https://github.com/2077wateR/Sandevistan/blob/main/README_ZH.md) · [Quick start](https://github.com/2077wateR/Sandevistan/blob/main/README.md#quickstart) · [测试数据 / Benchmarks](https://github.com/2077wateR/Sandevistan/blob/main/README.md#a100-benchmarks) · [封面 / Poster](./cover.jpg)

## 十万组参数，要算多久？

片中计时按 1 倍速重现 S16 测试的实测用时。两张 NVIDIA A100 40 GB 在 1,523 个交易日、5,718 只标的的合成日线数据上，用 **16.60 秒**算完 100,000 组参数的在线信息系数（IC）。点阵中每个点对应一组参数，颜色和高度表示平均 IC。

片尾的 20 日反转回测是独立示例。它使用合成行情，每 5 个交易日调仓，持有排名前 30 的标的，费率为 0.1%。图中的净值和回撤只用于演示。

## How long to score 100,000 parameter sets?

The clock replays the measured S16 runtime at actual speed. Two NVIDIA A100 40 GB GPUs computed online information coefficients (ICs) for **100,000 parameter sets in 16.60 seconds** on a synthetic panel of 1,523 days and 5,718 assets. Each point represents one parameter set. Color and height encode its mean IC.

The separate 20-day reversal example rebalances a top-30 portfolio every five trading days with a 0.1% fee rate. Its net asset value and drawdown come from synthetic data and illustrate the backtest workflow.
