# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``cast``: an array of a Python function in another element type, the Python counterpart of the SDFG cast a
caller injects into :mod:`relayout.passes.sdfg.apply_requests`. A local is cast in place at its definition; an
argument keeps its array for the caller, and the function works on a local ``<name>_<element>`` converted in at
the entry and out at the exit (numpy casts on each assignment), unless the caller passes it cast
(``convert=False``).
"""

import ast
from collections.abc import Collection, Mapping

from relayout.layout import IndexMap
from relayout.ops import Precision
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

__all__ = ["PRECISION_TYPES", "cast_array", "cast_element"]

#: The element type a ``cast`` asks for, as numpy has it.
PRECISION_TYPES = {
    Precision.FP64: "float64",
    Precision.FP32: "float32",
    Precision.FP16: "float16",
}


#: The complex element type of each real one numpy has: a cast of a complex array sets both parts.
COMPLEX_TYPES = {"float64": "complex128", "float32": "complex64"}


def cast_element(element: str | None, precision: Precision) -> str | None:
    """The numpy element type an array of ``element`` takes under a cast to ``precision``: a real type, or for a
    complex array (the native struct ``(re, im)``) the complex type of that precision; None when numpy has
    none."""
    real = PRECISION_TYPES.get(precision)
    if real is None or element is None or not element.startswith("complex"):
        return real
    return COMPLEX_TYPES.get(real)


def cast_array(
    tree: ast.Module,
    name: str,
    precision: Precision,
    arrays: Mapping[str, Array],
    function: str | None = None,
    convert: bool = True,
    alike: Collection[str] = (),
) -> str:
    """Array ``name`` of ``tree``'s function (shape and element type in ``arrays``) in the element type of
    ``precision``; returns the name the function now works on. An argument with ``convert`` False arrives cast
    from the caller and stays as it is. ``alike`` names the other arrays that take the same cast: an MPI exchange among
    them moves the cast type (:func:`~relayout.passes.py.exchange_types.keep_exchange_types`)."""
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
