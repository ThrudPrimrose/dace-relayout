# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``zip`` fuses arrays of one shape into one new local.

Arrays of one element type stack along a new dimension. Otherwise the result is a structured array. Arguments are
converted in and out (:func:`~relayout.passes.py.rewrite_accesses.move_array`). A local moves in at its definition.
:mod:`relayout.passes.sdfg.zip_arrays` is the SDFG counterpart.
"""

import ast
from collections.abc import Mapping, Sequence

from relayout.passes.py.common import (
    Array,
    LayoutError,
    add_entry,
    arguments,
    ensure_numpy,
    keep_sizes,
    kernel,
    statement,
    tuple_text,
)
from relayout.passes.py.placement import Field, Member, Placement
from relayout.passes.py.rewrite_accesses import move_array

__all__ = ["zip_arrays", "zipped_array"]


def zip_arrays(
    tree: ast.Module,
    fields: Sequence[str],
    into: str,
    arrays: Mapping[str, Array],
    dim: int | None = None,
    function: str | None = None,
) -> str:
    """Fuse ``fields`` into the new local ``into``. Returns ``into``.

    One element type stacks along a new dimension at ``dim``, so ``into[..., k]`` is ``fields[k]``. None means last.
    Different types give one struct member per field (:func:`zipped_array`).
    """
    func = kernel(tree, function)
    if len(set(fields)) != len(fields):
        raise LayoutError(f"zip of {list(fields)}: a field is named twice")
    missing = [field for field in fields if field not in arrays]
    if missing:
        raise LayoutError(f"zip of {list(fields)}: no array {missing}")
    if into in {n.id for n in ast.walk(func) if isinstance(n, ast.Name)} | set(arguments(func)):
        raise LayoutError(f"zip of {list(fields)}: {into!r} is already a name in {func.name!r}")
    zipped, dtype, placements = zipped_array(fields, arrays, dim)
    ensure_numpy(tree)
    for field, placement in zip(fields, placements, strict=True):
        move_array(func, field, into, placement, keep_sizes(func, field, arrays[field].shape))
    add_entry(func, [statement(f"{into} = np.zeros({tuple_text(zipped.shape)}, dtype={dtype})")])
    return into


def zipped_array(
    fields: Sequence[str], arrays: Mapping[str, Array], dim: int | None
) -> tuple[Array, str, list[Placement]]:
    """The zipped array, its element type as a numpy expression, and the place of each field."""
    specs = [arrays[field] for field in fields]
    shapes = {spec.shape for spec in specs}
    if len(shapes) != 1:
        raise LayoutError(f"zip of {list(fields)}: the arrays must share one shape")
    (shape,) = shapes
    elements = [spec.element for spec in specs]
    placements: list[Placement]
    if len(set(elements)) == 1 and elements[0] is not None:
        stacked = list(shape)
        stacked.insert(len(stacked) if dim is None else dim, str(len(fields)))
        zipped = Array(tuple(stacked), elements[0])
        dtype = f"np.dtype({elements[0]!r})"
        placements = [Field(k, dim) for k in range(len(fields))]
    else:
        if dim is not None:
            raise LayoutError(
                f"zip of {list(fields)}: arrays of different element types make a struct, which has no dim"
            )
        if any(element is None for element in elements):
            raise LayoutError(f"zip of {list(fields)}: a struct is no member of another struct")
        zipped = Array(shape, None)
        dtype = (
            "[" + ", ".join(f"({field!r}, {element!r})" for field, element in zip(fields, elements, strict=True)) + "]"
        )
        placements = [Member(field) for field in fields]
    return zipped, dtype, placements
