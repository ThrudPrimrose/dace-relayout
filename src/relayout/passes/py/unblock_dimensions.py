# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Merge blocked dimension pairs of a Python function back into one dimension, ``outer*factor + inner``.

``masks`` and ``factors`` describe each array over its unblocked rank. The inner dimensions follow the outer ones.
Every use must be an element access of the blocked rank (:func:`unblock_is_safe`). A local allocation takes the
unblocked shape. The caller passes arguments unblocked. :mod:`relayout.passes.sdfg.unblock_dimensions` is the SDFG
counterpart.
"""

import ast
from collections.abc import Mapping, Sequence

from relayout.passes.py.common import (
    LayoutError,
    allocation,
    arguments,
    assignments_to,
    definition,
    kernel,
    named_subscripts,
    parse,
    scalar_indices,
    set_allocation_shape,
    where,
)

__all__ = ["BlockedArrays", "unblock_dimensions", "unblock_is_safe"]

#: ``{array: (masks, factors)}``: the same mapping the Block transform used.
type BlockedArrays = Mapping[str, tuple[Sequence[bool], Sequence[int]]]


def inner_slot(masks: Sequence[bool], d: int) -> int:
    """The appended inner dimension of masked dimension ``d``."""
    return len(masks) + sum(1 for m in masks[:d] if m)


def blocked_rank(masks: Sequence[bool]) -> int:
    return len(masks) + sum(1 for m in masks if m)


def recover_extent(blocked: ast.expr, factor: int) -> str:
    """The original extent of a blocked dimension, read from ``E // factor`` or its ceiling form."""
    if isinstance(blocked, ast.BinOp) and isinstance(blocked.op, ast.FloorDiv):
        right = blocked.right
        if isinstance(right, ast.Constant) and right.value == factor:
            return ast.unparse(ceiling_operand(blocked.left, factor) or blocked.left)
    return f"({ast.unparse(blocked)}) * {factor}"


def ceiling_operand(left: ast.expr, factor: int) -> ast.expr | None:
    """``E`` when ``left`` is the numerator of a ceiling division by ``factor``, else None."""
    if not isinstance(left, ast.BinOp):
        return None
    if isinstance(left.op, ast.Add) and isinstance(left.right, ast.Constant) and left.right.value == factor - 1:
        return left.left
    total = left.left
    if (
        isinstance(left.op, ast.Sub)
        and isinstance(left.right, ast.Constant)
        and left.right.value == 1
        and isinstance(total, ast.BinOp)
        and isinstance(total.op, ast.Add)
        and isinstance(total.right, ast.Constant)
        and total.right.value == factor
    ):
        return total.left
    return None


def uses(func: ast.FunctionDef, name: str) -> list[ast.AST]:
    """Every use of ``name``: the subscript for an element access, else the name."""
    subscripts = named_subscripts(ast.walk(func))
    accessed = {id(n.value) for n, base in subscripts if base == name}
    out: list[ast.AST] = [n for n, base in subscripts if base == name]
    out += [n for n in ast.walk(func) if isinstance(n, ast.Name) and n.id == name and id(n) not in accessed]
    return out


def unblock_is_safe(func: ast.FunctionDef, blocked: BlockedArrays) -> bool:
    """Whether :func:`unblock_dimensions` can rewrite every use of every array in ``blocked``.

    A use is an element access of the blocked rank or a local allocation of that rank.
    """
    for name, (masks, _) in blocked.items():
        expected = blocked_rank(masks)
        local = name not in arguments(func)
        definition_target = None
        if not local and len(list(assignments_to(func, name))) != 1:
            return False  # a nested function has a parameter of the name
        if local:
            try:
                body, index = definition(func, name)
                stmt = body[index]
            except LayoutError:
                return False
            alloc = allocation(stmt.value) if isinstance(stmt, ast.Assign) else None
            shape = None if alloc is None else alloc.shape
            if not (isinstance(shape, ast.Tuple) and len(shape.elts) == expected):
                return False
            definition_target = stmt.targets[0] if isinstance(stmt, ast.Assign) else None
        for use in uses(func, name):
            if use is definition_target:
                continue
            if not isinstance(use, ast.Subscript):
                return False
            indices = scalar_indices(use)
            if indices is None or len(indices) != expected:
                return False
    return True


def unblock_dimensions(tree: ast.Module, blocked: BlockedArrays, function: str | None = None) -> int:
    """Unblock every array of ``blocked`` in ``tree``'s function (see the module docstring). Returns the number
    of accesses rewritten."""
    func = kernel(tree, function)
    if not unblock_is_safe(func, blocked):
        raise LayoutError(f"unblock of {sorted(blocked)}: a use is no element access of the blocked rank")
    rewritten = 0
    for name, (masks, factors) in blocked.items():
        if name not in arguments(func):
            body, index = definition(func, name)
            stmt = body[index]
            assert isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call)
            alloc = allocation(stmt.value)
            assert alloc is not None and isinstance(alloc.shape, ast.Tuple)  # unblock_is_safe checked both
            extents = [
                recover_extent(alloc.shape.elts[d], factors[d]) if m else ast.unparse(alloc.shape.elts[d])
                for d, m in enumerate(masks)
            ]
            set_allocation_shape(stmt.value, parse(f"({', '.join(extents)},)"))
        for use in uses(func, name):
            if not isinstance(use, ast.Subscript):
                continue
            indices = scalar_indices(use)
            if indices is None:
                raise LayoutError(f"{where(use)}: {name!r} is no element access")
            merged = [
                ast.BinOp(
                    ast.BinOp(indices[d], ast.Mult(), ast.Constant(factors[d])),
                    ast.Add(),
                    indices[inner_slot(masks, d)],
                )
                if m
                else indices[d]
                for d, m in enumerate(masks)
            ]
            use.slice = merged[0] if len(merged) == 1 else ast.Tuple(merged, ast.Load())
            rewritten += 1
    return rewritten
