import pytest
import torch

from studio import engine, server
from studio.templates import EDITOR_TEMPLATES, default_config


def strategy(code, **settings):
    return default_config("demo") | {
        "start": "2025-03-03", "end": "2025-04-30", "axes": [], "code": code, **settings,
    }


def test_declaration_is_authoritative_and_templates_are_runnable():
    cfg = strategy("score = close\nportfolio = long_top_k(score, k=7, rebalance_every=3)")
    assert server.post("/api/validate", cfg)["strategy"] == {
        "mode": "top_k", "topK": 7, "rebalance": 3, "longPct": 20, "shortPct": 20,
    }
    for template in EDITOR_TEMPLATES:
        formula = engine.validate(cfg | template, stream=True)
        assert formula.signals or formula.portfolio["mode"] == "long_short"
    cfg = strategy("buy = close > open\nsell = close < open")
    assert server.post("/api/validate", cfg)["strategy"]["mode"] == "signals"


@pytest.mark.parametrize("code", [
    "score = close",
    "buy = close > open\nsell = close < open\nscore = close",
    "buy = close > open\nsell = close < open\nclose",
])
def test_legacy_signal_mode_keeps_validation_until_a_portfolio_is_defined(code):
    with pytest.raises(ValueError, match="条件交易|仅支持"):
        engine.validate(strategy(code, mode="signals"))
    cfg = strategy("score = close\nportfolio = long_top_k(score, k=7)", mode="signals")
    assert engine.validate(cfg).portfolio["mode"] == "top_k"


@pytest.mark.parametrize(("code", "message"), [
    ("portfolio = long_top_k(close, k=0)", "k 应为"),
    ("portfolio = long_top_k(close, k=1.0)", "k 应为"),
    ("portfolio = long_top_k(close, k=True)", "k 应为"),
    ("portfolio = long_top_k(close, k=k)", "固定数值"),
    ("portfolio = long_top_k(close, k=1, k=2)", "关键字"),
    ("portfolio = long_top_k(close, k=1, rebalance_every=253)", "rebalance_every"),
    ("portfolio = long_top_k(close)", "需要参数 k"),
    ("portfolio = long_top_k(k=10)", "传入因子"),
    ("portfolio = long_short(close, long_pct=10, short_pct=0.1)", "四位小数"),
    ("portfolio = long_short(close, long_pct=0.9999, short_pct=0.001)", "比例之和"),
    ("portfolio = long_top_k(close, k=1)\nscore = close", "最后一条语句"),
    ("portfolio = long_top_k(close, k=1)\nportfolio = long_top_k(close, k=2)", "只能定义一次"),
])
def test_invalid_declaration_identifies_editor_line(code, message):
    with pytest.raises(ValueError, match=f"第 [12] 行 · .*{message}"):
        engine.validate(strategy(code))


def test_legacy_expression_and_assistant_edits():
    legacy = strategy("portfolio = close / open\nscore = portfolio")
    assert not engine.validate(legacy).portfolio
    assert not engine.validate(strategy("buy = close\nsell = open\nscore = buy / sell")).signals
    cfg = strategy("score = close; portfolio = long_top_k(score, k=8)  # allocation\n")
    updated = cfg | engine.portfolio_patch(cfg, {"mode": "long_short", "longPct": 7.13, "rebalance": 4})
    assert updated["code"] == (
        "score = close; portfolio = long_short(score, long_pct=0.0713, short_pct=0.2000, "
        "rebalance_every=4)  # allocation\n"
    )
    assert engine.validate(updated).portfolio == {
        "mode": "long_short", "rebalance": 4, "longPct": 7.13, "shortPct": 20,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("declaration", "code", "settings"), [
    ("long_top_k(score, k=7, rebalance_every=3)", "score = close / open",
     {"mode": "top_k", "topK": 7, "rebalance": 3}),
    ("long_short(long_pct=0.0713, short_pct=0.1525, rebalance_every=2)", "close / open",
     {"mode": "long_short", "longPct": 7.13, "shortPct": 15.25, "rebalance": 2}),
])
def test_code_and_legacy_match_in_local_backtest(declaration, code, settings):
    legacy = engine.evaluate(strategy(code, **settings), 0)
    scripted = engine.evaluate(strategy(code + "\nportfolio = " + declaration), 0)
    assert scripted["dates"] == legacy["dates"]
    assert scripted["rows"] == legacy["rows"]
    assert all(scripted["config"][key] == value for key, value in settings.items())
