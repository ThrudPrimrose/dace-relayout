# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``cast`` changes the element type of an array of a Python function.

A local is cast at its definition. An argument keeps its array for the caller. The function then works on a local
``<name>_<element>``, converted at entry and exit. With ``convert=False`` the caller passes it already cast. The
SDFG passes take the same cast through :mod:`relayout.passes.sdfg.apply_requests`.
"""

import ast
from collections.abc import Collection, Mapping

from relayout.layout import IndexMap
from relayout.ops import COMPLEX_OF, Precision
from relayout.passes.py.common import (
    Array,
    LayoutError,
    allocation,
    arguments,
    definition,
    ensure_numpy,
    keep_sizes,
    kernel,
    parse,
    refuse_view,
    statement,
    tuple_text,
)
from relayout.passes.py.exchange_types import keep_exchange_types
from relayout.passes.py.placement import Laid
from relayout.passes.py.rewrite_accesses import move_array

__all__ = ["NUMPY_PRECISIONS", "cast_array", "cast_element"]

#: The precisions numpy has an element type for.
NUMPY_PRECISIONS = (Precision.FP64, Precision.FP32, Precision.FP16)


def cast_element(element: str | None, precision: Precision) -> str | None:
    """The numpy element type after a cast to ``precision``, or None when numpy has none.

    A complex array, the native struct ``(re, im)``, gives the complex type of that precision.
    """
    real = precision.element if precision in NUMPY_PRECISIONS else None
    if real is None or element is None or not element.startswith("complex"):
        return real
    return COMPLEX_OF.get(real)


def cast_array(
    tree: ast.Module,
    name: str,
    precision: Precision,
    arrays: Mapping[str, Array],
    function: str | None = None,
    convert: bool = True,
    alike: Collection[str] = (),
) -> str:
    """Cast array ``name`` to the element type of ``precision``. Returns the name the function now uses.

    ``arrays`` holds shape and element type. With ``convert`` False, the caller passes the argument already cast.
    ``alike`` names the other arrays with the same cast. An MPI exchange among them moves the cast type
    (:func:`~relayout.passes.py.exchange_types.keep_exchange_types`).
    """
    spec = arrays.get(name)
    target = None if spec is None else cast_element(spec.element, precision)
    if target is None or spec is None:
        raise LayoutError(f"cast of {name!r} to {precision.value}: no such array, or no such element type in numpy")
    if spec.element == target:
        return name
    func = kernel(tree, function)
    ensure_numpy(tree)
    keep_exchange_types(func, name, spec, alike)
    if not convert and name in arguments(func):
        return name
    dtype = f"np.{target}"
    if name not in arguments(func):
        body, index = definition(func, name)
        stmt = body[index]
        assert isinstance(stmt, ast.Assign)
        refuse_view(stmt, name)
        alloc = allocation(stmt.value)
        if alloc is not None and isinstance(stmt.value, ast.Call):
            stmt.value.keywords = [k for k in stmt.value.keywords if k.arg != "dtype"]
            positional = 2 if alloc.kind == "full" else 1
            stmt.value.args = stmt.value.args[:positional]
            stmt.value.keywords.append(ast.keyword("dtype", parse(dtype)))
        else:
            stmt.value = parse(f"({ast.unparse(stmt.value)}).astype({dtype})")
        return name
    cast = f"{name}_{target}"
    shape = keep_sizes(func, name, spec.shape)

    def allocate(_: str) -> list[ast.stmt]:
        return [statement(f"{cast} = np.empty({tuple_text(shape)}, dtype={dtype})")]

    move_array(func, name, cast, Laid(IndexMap.identity(shape)), shape, allocate)
    return cast
