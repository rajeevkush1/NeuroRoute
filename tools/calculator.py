"""Safe AST-based calculator tool for NeuroRoute.

Uses Python's ast module with an explicit node and function allowlist rather
than bare eval/exec, protecting against arbitrary code execution or resource
exhaustion.
"""

from __future__ import annotations

import ast
import asyncio
import math
import operator
import re
from typing import Any, Callable

from core.config import CalculatorToolConfig
from core.types import ToolResult

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pow": pow,
}

_MAX_ABS_VALUE = 1e15
_MAX_EXPONENT = 1000.0


def normalize_math_expression(text: str) -> str | None:
    """Extract and normalize an arithmetic expression from natural language.

    Returns None when no unambiguous arithmetic expression is found so a lone
    year or identifier inside prose does not falsely trigger calculation.
    """
    cleaned = text.strip()
    if not cleaned:
        return None

    # Remove thousands separators inside numbers: 2,340 -> 2340
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cleaned)

    # Expand percentage phrasing: "18.5% of 2340" -> "((18.5/100)*2340)"
    cleaned = re.sub(
        r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(-?\d+(?:\.\d+)?|\([^()]+\))",
        r"((\1/100)*\2)",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Standalone percent: "18.5%" -> "(18.5/100)"
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", cleaned)

    # Verbal math connectors
    replacements = [
        (r"\bsquare root of\s+(-?\d+(?:\.\d+)?|\([^()]+\))", r"sqrt(\1)"),
        (r"\bmultiplied by\b", "*"),
        (r"\bdivided by\b", "/"),
        (r"\bplus\b", "+"),
        (r"\bminus\b", "-"),
        (r"\btimes\b", "*"),
        (r"\bover\b", "/"),
        (r"\bto the power of\b", "**"),
        (r"\bsquared\b", "**2"),
        (r"\bcubed\b", "**3"),
        (r"\^", "**"),
    ]
    for pattern, repl in replacements:
        cleaned = re.sub(pattern, repl, cleaned, flags=re.IGNORECASE)

    # Strip common question prefixes/suffixes
    cleaned = re.sub(
        r"^(?:what\s+is|calculate|compute|evaluate|find|solve)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = cleaned.rstrip(" ?.!")

    # If exact cleaned text parses as AST with at least one operation/call, use it
    if _looks_computational(cleaned):
        return cleaned

    # Otherwise search for the longest math-like substring
    candidates = re.findall(
        r"(?:(?:abs|round|min|max|sqrt|log|sin|cos|tan|pow)\s*\([^()]+\)|[\d\.\(\)\+\-\*/\s]+){2,}",
        cleaned,
    )
    for cand in sorted((c.strip() for c in candidates), key=len, reverse=True):
        if _looks_computational(cand):
            return cand
    return None


def _looks_computational(expr: str) -> bool:
    """Ensure expression parses via AST and performs at least one calculation."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    has_op = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.Call)):
            has_op = True
            break
    return has_op


def safe_eval_ast(expr: str, allowed_functions: set[str]) -> float:
    """Safely evaluate an arithmetic AST without exec/eval."""
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            op_fn = _UNARY_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return op_fn(_eval(node.operand))
        if isinstance(node, ast.BinOp):
            op_fn = _BINARY_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
                raise ValueError("Exponent exceeds safe limit")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("Division by zero")
            res = float(op_fn(left, right))
            if abs(res) > _MAX_ABS_VALUE or math.isnan(res) or math.isinf(res):
                raise OverflowError("Result out of safe numeric bounds")
            return res
        if isinstance(node, ast.Call):
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed")
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct function calls are allowed")
            fname = node.func.id
            if fname not in allowed_functions or fname not in _SAFE_FUNCTIONS:
                raise ValueError(f"Function '{fname}' is not allowed")
            args = [_eval(arg) for arg in node.args]
            return float(_SAFE_FUNCTIONS[fname](*args))
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    return _eval(tree)


def _format_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


class SafeCalculatorTool:
    """AST-backed Tool implementation honoring config allowlists and timeouts."""

    def __init__(self, config: CalculatorToolConfig) -> None:
        self.config = config
        self.allowed_functions = set(config.allowed_functions or _SAFE_FUNCTIONS.keys())

    async def run(self, input: str, **params: Any) -> ToolResult:
        if not self.config.enabled:
            return ToolResult(output="", ok=False, error="calculator tool is disabled")

        expr = params.get("expression") or normalize_math_expression(input)
        if not expr:
            return ToolResult(
                output="",
                ok=False,
                error="No arithmetic expression extracted from query",
            )

        try:
            value = await asyncio.wait_for(
                asyncio.to_thread(safe_eval_ast, expr, self.allowed_functions),
                timeout=self.config.timeout_s,
            )
            formatted = _format_number(value)
            return ToolResult(
                output=formatted,
                ok=True,
                meta={"expression": expr, "numeric_value": value},
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(
                output="",
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                meta={"expression": expr},
            )
