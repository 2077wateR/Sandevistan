---
name: rd-agent
description: Propose new cross-sectional strategies or iteratively improve an existing candidate with Microsoft RD-Agent and Studio. Explain the method conversationally when asked about it.
---

# RD-Agent research

Use this skill for an experiment with multiple candidates or feedback rounds. For a single known formula use backtest. For a question about the idea, discuss it and wait for the user to request an experiment.

When the user asks to experiment, summarize the signal and its rationale in one sentence. Resolve references to earlier ideas in this chat. Use run_research to prepare a plan. Use fromTurn to inherit a previous user request's data range and settings. Ask a focused question if there are several plausible ideas. Keep trading rules, budgets, credentials, paths, device choices, conversation transcripts and validation scores out of the goal.

The user reviews the goal, dates, portfolio, model, round budget and devices before starting. Studio runs the research loop after confirmation and evaluates the fixed shortlist on a separate holdout. Report failures honestly and distinguish research ranking from validation.

## Experiment

Studio checks the expressions, ranks candidates by the worse score of two research windows and returns research feedback for the next round. Respect fees, one-day signal lag, the available history and the requested drawdown limit. Generate original causal hypotheses using only the fields and operators supplied for this experiment. Learn from rejected and weak formulas. Never select a formula using the holdout. Use the supplied portfolio settings. You can favor smoother signals to reduce turnover, but Studio does not enforce a hard turnover cap.
