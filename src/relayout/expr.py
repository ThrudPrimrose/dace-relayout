# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Index expressions: the integer arithmetic a request's factors, grid extents and shuffles are written
in, and every layout's index maps (:mod:`relayout.layout`) are generated in. Python syntax over
non-negative integers, so ``//`` and ``%`` are also C's ``/`` and ``%``."""

import ast
import operator
from collections.abc import Callable, Mapping
from typing import Any

__all__ = [
    "BINOP_FUNCTIONS",
    "INDEX_CALLS",
    "MAX_SHIFT",
    "check_index_expr",
    "eval_index",
    "evaluate",
    "evaluate_tree",
    "index_function",
    "int_root",
    "is_root",
    "node_names",
]

#: The operators an index expression may use: integer arithmetic, floor and mod, and the bitwise ones
#: XOR swizzles need.
BINOP_FUNCTIONS: dict[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.BitXor: operator.xor,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}


def int_root(value: int, degree: int) -> int:
    """The floor of the ``degree``-th root of ``value`` (``root(P, 2)`` is a square grid's edge), in exact
    integer arithmetic: no float rounding or overflow, and a huge ``degree`` costs nothing."""
    if value < 0 or degree < 1:
        raise ValueError(f"root({value}, {degree}) needs a non-negative value and a degree >= 1")
    if value < 2 or degree == 1:
        return value
    if degree >= value.bit_length():
        return 1  # 2 ** degree > value
    low, high = 1, 1 << (value.bit_length() // degree + 1)  # low ** degree <= value < high ** degree
    while high - low > 1:
        middle = (low + high) // 2
        if middle**degree <= value:
            low = middle
        else:
            high = middle
    return low


#: Function name -> (arity, implementation).
INDEX_CALLS: dict[str, tuple[int, Callable[..., int]]] = {
    "min": (2, min),
    "max": (2, max),
    "root": (2, int_root),
}


#: The widest left shift an index expression may take: beyond it the value is no index or extent any
#: machine holds, and ``1 << (1 << 40)`` would allocate the whole memory.
MAX_SHIFT = 1024


def binop(op: type[ast.operator], left: Any, right: Any, text: str, where: str) -> Any:
    """``left op right``; a division by zero or an oversized shift is a request fault, not a crash."""
    if op in (ast.LShift, ast.RShift) and isinstance(right, int) and right < 0:
        raise ValueError(f"{where}: {text!r} shifts by {right}; a shift count must be >= 0")
    if op is ast.LShift and isinstance(right, int) and right > MAX_SHIFT:
        raise ValueError(f"{where}: {text!r} shifts by {right}, more than {MAX_SHIFT} bits")
    try:
        return BINOP_FUNCTIONS[op](left, right)
    except ZeroDivisionError:
        raise ValueError(f"{where}: {text!r} divides by zero") from None


def is_root(node: ast.AST) -> bool:
    """Whether ``node`` calls ``root``."""
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "root"


def node_names(node: ast.AST) -> set[str]:
    """The names ``node``'s arguments read (a call's function name aside)."""
    calls = {id(walked.func) for walked in ast.walk(node) if isinstance(walked, ast.Call)}
    return {walked.id for walked in ast.walk(node) if isinstance(walked, ast.Name) and id(walked) not in calls}


def check_index_expr(text: str, where: str) -> str:
    """``text`` when it is an integer expression of the allowed form, else a request fault."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise ValueError(f"{where}: {text!r} is not an expression") from None
    for walked in ast.walk(tree.body):
        node = walked.op if isinstance(walked, (ast.BinOp, ast.UnaryOp)) else walked
        allowed = (
            isinstance(node, (ast.Name, ast.Load, ast.USub, *BINOP_FUNCTIONS))
            or (isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool))
            or (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in INDEX_CALLS
                and len(node.args) == INDEX_CALLS[node.func.id][0]
                and not node.keywords
            )
        )
        if not allowed:
            raise ValueError(
                f"{where}: {text!r} uses {type(node).__name__}; an index expression takes ints, names, "
                f"+ - * // % ^ & | << >> and min(a, b), max(a, b), root(a, k)"
            )
    return text


def evaluate(text: str, names: Mapping[str, Any], calls: Mapping[str, Callable[..., Any]], where: str) -> Any:
    """``text`` over ``names``, each an int or a numpy array (evaluated elementwise), with ``calls`` for
    ``min`` / ``max`` / ``root``; a ``<`` comparison (a layout's live condition) is allowed too."""
    return evaluate_tree(ast.parse(text, mode="eval").body, text, names, calls, where)


def evaluate_tree(
    tree: ast.expr, text: str, names: Mapping[str, Any], calls: Mapping[str, Callable[..., Any]], where: str
) -> Any:
    """:func:`evaluate` of ``text`` already parsed to ``tree``."""

    def value(node: ast.expr) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in names:
                raise ValueError(f"{where}: {text!r} names {node.id!r}, which is not bound here ({sorted(names)})")
            return names[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in BINOP_FUNCTIONS:
            return binop(type(node.op), value(node.left), value(node.right), text, where)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Lt):
            return value(node.left) < value(node.comparators[0])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in calls:
            arguments = [value(arg) for arg in node.args]
            try:
                return calls[node.func.id](*arguments)
            except ValueError as exc:  # root() of a negative value: a request fault naming the expression
                raise ValueError(f"{where}: {text!r}: {exc}") from None
        raise ValueError(f"{where}: {text!r} is not an index expression")

    return value(tree)


def eval_index(text: str, names: Mapping[str, int], where: str) -> int:
    """The value of the index expression ``text`` (:func:`check_index_expr`'s form) with ``names`` bound;
    ``//`` and ``%`` floor like Python's."""
    return index_function(text, where)(names)


def index_function(text: str, where: str) -> Callable[[Mapping[str, int]], int]:
    """:func:`eval_index` of ``text`` checked and parsed once, for evaluating it at many points."""
    tree = ast.parse(check_index_expr(text, where), mode="eval").body
    calls = {name: function for name, (_, function) in INDEX_CALLS.items()}
    return lambda names: int(evaluate_tree(tree, text, names, calls, where))
