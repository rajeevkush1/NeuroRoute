"""Tests for safe AST calculator tool and natural-language math parsing."""

from __future__ import annotations

import pytest

from core.config import CalculatorToolConfig
from tools.calculator import SafeCalculatorTool, normalize_math_expression, safe_eval_ast


async def test_calculator_natural_language_expressions() -> None:
    tool = SafeCalculatorTool(
        CalculatorToolConfig(allowed_functions=["abs", "round", "min", "max", "sqrt", "pow"])
    )
    res1 = await tool.run("What is 18.5% of 2,340 plus 127?")
    assert res1.ok is True
    assert float(res1.output) == pytest.approx(559.9)

    res2 = await tool.run("Compute sqrt(625) * 14")
    assert res2.ok is True
    assert res2.output == "350"

    res3 = await tool.run("What is pow(3, 5) - 43?")
    assert res3.ok is True
    assert res3.output == "200"


def test_calculator_blocks_unsafe_ast() -> None:
    allowed = {"abs", "sqrt"}
    for bad in [
        "__import__('os').system('echo hi')",
        "eval('1+1')",
        "(1).__class__",
        "9 ** 99999",
        "1 / 0",
    ]:
        with pytest.raises((ValueError, ZeroDivisionError, OverflowError, SyntaxError)):
            safe_eval_ast(bad, allowed)


def test_non_computational_query_returns_none() -> None:
    assert normalize_math_expression("What happened in 2024?") is None
