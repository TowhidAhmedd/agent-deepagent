"""
AgentForge AI — Calculator Tool
Safe mathematical expression evaluator using Python's ast module.
No eval() — fully sandboxed.
"""

import ast
import math
import logging
import operator
from typing import Union

logger = logging.getLogger(__name__)

# Allowed operators
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Allowed math functions
_FUNCTIONS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pi": math.pi,
    "e": math.e,
    "inf": math.inf,
}


def calculate(expression: str) -> Union[float, int, str]:
    """
    Safely evaluate a mathematical expression.

    Args:
        expression: Math expression string, e.g. "2 * (3 + 4) / sqrt(2)"

    Returns:
        Numeric result or error message string

    Examples:
        >>> calculate("2 + 2")
        4
        >>> calculate("sqrt(144)")
        12.0
        >>> calculate("2 ** 10")
        1024
    """
    expression = expression.strip()
    if not expression:
        return "Error: Empty expression"

    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)

        # Round floats that are effectively integers
        if isinstance(result, float) and result.is_integer():
            result = int(result)

        logger.info(f"[Calculator] '{expression}' = {result}")
        return result

    except ZeroDivisionError:
        return "Error: Division by zero"
    except ValueError as e:
        return f"Error: {e}"
    except (TypeError, KeyError, AttributeError) as e:
        return f"Error: Unsupported operation — {e}"
    except Exception as e:
        return f"Error: {e}"


def _eval_node(node: ast.AST) -> Union[float, int]:
    """Recursively evaluate an AST node."""

    # Numbers
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise TypeError(f"Unsupported constant type: {type(node.value)}")

    # Named constants (pi, e, inf)
    if isinstance(node, ast.Name):
        name = node.id
        if name in _FUNCTIONS:
            val = _FUNCTIONS[name]
            if callable(val):
                raise TypeError(f"'{name}' is a function, not a value")
            return val
        raise KeyError(f"Unknown name: '{name}'")

    # Binary operations: a + b, a * b, etc.
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _OPERATORS:
            raise TypeError(f"Unsupported operator: {op_type.__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return _OPERATORS[op_type](left, right)

    # Unary operations: -x, +x
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _OPERATORS:
            raise TypeError(f"Unsupported unary operator: {op_type.__name__}")
        operand = _eval_node(node.operand)
        return _OPERATORS[op_type](operand)

    # Function calls: sqrt(x), round(x, 2), etc.
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise TypeError("Only simple function calls are supported")
        func_name = node.func.id
        if func_name not in _FUNCTIONS:
            raise KeyError(f"Unknown function: '{func_name}'")
        func = _FUNCTIONS[func_name]
        if not callable(func):
            raise TypeError(f"'{func_name}' is not callable")
        args = [_eval_node(arg) for arg in node.args]
        return func(*args)

    raise TypeError(f"Unsupported AST node: {type(node).__name__}")
