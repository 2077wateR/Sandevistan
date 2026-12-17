"""Studio's bundled, non-executable skill registry. No user-supplied imports or paths."""

from functools import lru_cache
from pathlib import Path

# A file can describe a capability. Only this code can bind it to a Studio operation.
SKILLS = {
    "rd-agent": ("run_research",),
    "backtest": ("run_backtest", "run_grid_search", "propose_edit"),
    "workspace": (
        "list_datasets",
        "list_devices",
        "get_current_strategy",
        "list_research",
        "get_backtest_result",
        "compare_strategies",
    ),
}
OPERATIONS = {action: name for name, actions in SKILLS.items() for action in actions}


@lru_cache(maxsize=len(SKILLS))
def read(name):
    if name not in SKILLS:
        raise ValueError("请求格式无效")
    lines = (Path(__file__).with_name("skills") / name / "SKILL.md").read_text(encoding="utf-8").splitlines()
    if (
        len(lines) < 5
        or lines[:2] != ["---", "name: " + name]
        or not lines[2].startswith("description: ")
        or lines[3] != "---"
    ):
        raise ValueError("技能说明无效，请检查 Studio 安装")
    return lines[2].removeprefix("description: "), "\n".join(lines[4:]).strip()


def catalog():
    return "\n".join(
        f"{name} ({'show_workspace' if name == 'workspace' else ', '.join(actions)}) — {read(name)[0]}"
        for name, actions in SKILLS.items()
    )


def _function(name, description, properties, required=()):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


def functions(*, read_only=False):
    """All operation calls end at a local preview. Only two read tools can return to the model."""
    tools = [
        _function(
            "read_skill",
            "Read a bundled skill's instructions when relevant.",
            {
                "name": {"type": "string", "enum": list(SKILLS)},
            },
            ("name",),
        ),
        _function(
            "inspect_workbench",
            "Read the active formula, allowed operators and selected non-research metrics only when needed.",
            {},
        ),
    ]
    if read_only:
        return tools
    earlier = {
        "type": "integer",
        "minimum": 1,
        "maximum": 6,
        "description": "1-based earlier user turn providing market, dates and settings. Omit for a fresh request.",
    }
    strategy = {
        "mode": {"type": "string", "enum": ["long_short", "top_k", "signals"]},
        "name": {"type": "string"},
        "code": {
            "type": "string",
            "description": "Complete Studio expression. Omit to use the current strategy.",
        },
        "axes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "values"],
                "properties": {
                    "name": {"type": "string"},
                    "values": {"type": "array", "items": {"type": "number"}},
                },
            },
        },
    }
    return tools + [
        _function(
            "run_research",
            read("rd-agent")[0],
            {
                "goal": {
                    "type": "string",
                    "description": "One sentence describing the signal and rationale in the user's language. Omit trading rules, numerical portfolio constraints and run settings.",
                },
                "fromTurn": earlier,
                "objective": {"type": "string", "enum": ["rank_ic_mean", "ic_mean", "rank_icir", "sharpe"]},
            },
            ("goal",),
        ),
        _function(
            "run_backtest",
            "Propose a backtest of a specific formula or the current draft.",
            {**strategy, "fromTurn": earlier},
        ),
        _function(
            "run_grid_search",
            "Propose a parameter sweep, not an open-ended study.",
            {**strategy, "fromTurn": earlier},
        ),
        _function(
            "propose_edit",
            "Suggest a reviewable change to the current draft.",
            {
                "summary": {"type": "string"},
                **strategy,
                "topK": {"type": "integer"},
                "longPct": {"type": "number", "description": "Top-ranked share in percent, e.g. 10"},
                "shortPct": {"type": "number", "description": "Bottom-ranked share in percent, e.g. 15"},
                "feeBps": {"type": "number"},
                "rebalance": {"type": "integer"},
                "lag": {"type": "integer"},
            },
            ("summary",),
        ),
        _function(
            "show_workspace",
            "Display the requested information locally, without sending the entries to the model.",
            {"view": {"type": "string", "enum": list(SKILLS["workspace"])}},
            ("view",),
        ),
    ]
