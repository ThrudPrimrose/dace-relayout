# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Carry out a request on a Python function.

``cast``, ``zip`` and ``unzip`` run in program order. Then every array that a digit operation touched gets its
layout. The MPI buffers are packed last. :mod:`relayout.passes.sdfg.apply_requests` does the same on an SDFG.

The boundary fields of a request mean:

- ``resident`` names arguments that the caller passes laid out and cast. The function works on them in place.
- ``keep_layout`` names functions that keep the original layout and element type. Their calls get row-major copies
  of the requested arrays. The copies go back after the call.
- ``schedule_cleanup`` runs :func:`~relayout.passes.py.canonicalize_schedule.canonicalize_schedule` at the end.
"""

import ast
from collections.abc import Mapping, Sequence

from relayout.layout import IndexMap
from relayout.ops import ArraySpec, Cast, DigitOperation, Requests, Unzip, UnzipComplex, Zip, ZipComplex
from relayout.passes.py.canonicalize_schedule import canonicalize_schedule
from relayout.passes.py.cast_array import cast_array, cast_element
from relayout.passes.py.common import (
    METADATA,
    Array,
    LayoutError,
    arguments,
    augment_in_place,
    ensure_numpy,
    fresh_name,
    keep_sizes,
    kernel,
    locate,
    names_in,
    scalar_indices,
    statement,
    tuple_text,
    where,
)
from relayout.passes.py.pack_mpi_buffers import MpiBuffer, pack_mpi_buffers
from relayout.passes.py.placement import Laid
from relayout.passes.py.relayout_array import relayout_array
from relayout.passes.py.rewrite_accesses import transfer
from relayout.passes.py.unzip_array import unzip_array
from relayout.passes.py.zip_arrays import zip_arrays, zipped_array
from relayout.passes.single_node import unapplied

__all__ = ["apply_requests"]


def apply_requests(
    tree: ast.Module, requests: Requests, arrays: Mapping[str, Array], function: str | None = None
) -> dict[str, str]:
    """Apply single-node layout, cast, zip and unzip ``requests`` to a module in place.

    :param tree: Parsed Python AST containing the target function.
    :param requests: Validated :class:`~relayout.ops.Requests`. The module docstring explains its boundary fields.
    :param arrays: Mapping from array name to logical :class:`~relayout.passes.py.common.Array` descriptor.
    :param function: Optional function name in ``tree`` (defaults to the sole function definition).
    :return: Mapping from each requested array name to its active working variable name.
    :raises LayoutError: For an unsupported operation. Also for a ``resident`` name that is no whole laid-out
        argument. Also for a ``keep_layout`` name that nothing calls or that a copy cannot wrap.
    """
    refusal = unapplied(requests)
    if refusal is not None:
        raise LayoutError(refusal)
    sdfg_only = sorted({op.action.value for op in requests.operations if isinstance(op, (UnzipComplex, ZipComplex))})
    if sdfg_only:
        raise LayoutError(f"{sdfg_only} rewrite tasklets; apply them to the SDFG (relayout.passes.sdfg.apply_requests)")
    func = kernel(tree, function)
    laid_out = {op.array for op in requests.operations if isinstance(op, DigitOperation)}
    regrouped = {op.array for op in requests.operations if isinstance(op, Unzip)}
    regrouped |= {name for op in requests.operations if isinstance(op, Zip) for name in op.arrays}
    wrong = [
        name for name in requests.resident if name not in laid_out or name not in arguments(func) or name in regrouped
    ]
    if wrong:
        raise LayoutError(
            f"resident {wrong} are no laid-out arguments of {func.name!r} the request leaves whole (laid out: "
            f"{sorted(laid_out)}, zipped or unzipped: {sorted(regrouped)})"
        )
    requested = {op.array for op in requests.operations if isinstance(op, (Cast, DigitOperation))} | regrouped
    augment_in_place(func, requested)
    keep_calls(tree, func, requests.keep_layout, {name: arrays[name] for name in sorted(requested) if name in arrays})
    known = dict(arrays)
    state = requests.run([ArraySpec(name, len(a.shape), element=a.element) for name, a in known.items()])
    working: dict[str, str] = {}
    stacked: dict[str, int] = {}  # a zipped array's field dimension, which its unzip splits along by default
    for op in requests.operations:
        if isinstance(op, Cast):
            source = working.get(op.array, op.array)
            convert = op.array not in requests.resident
            others = {o.array for o in requests.operations if isinstance(o, Cast) and o.to == op.to}
            alike = others | {working[other] for other in others if other in working}
            target = cast_array(tree, source, op.to, known, function, convert, alike)
            known[target] = Array(known[source].shape, cast_element(known[source].element, op.to))
            working[op.array] = target
        elif isinstance(op, Zip):
            fields = [working.pop(name, name) for name in op.arrays]
            zipped, _, _ = zipped_array(fields, known, op.dim)
            zip_arrays(tree, fields, op.into, known, op.dim, function)
            known[op.into] = zipped
            if zipped.element is not None:
                stacked[op.into] = len(zipped.shape) - 1 if op.dim is None else op.dim
        elif isinstance(op, Unzip):
            source = working.pop(op.array, op.array)  # a cast array splits as cast
            spec = known[source]
            dim = stacked.get(op.array, len(spec.shape) - 1) if op.dim is None else op.dim
            unzip_array(tree, source, op.into, dim, known, function)
            rest = tuple(extent for k, extent in enumerate(spec.shape) if k != dim) or ("1",)
            known.update({part: Array(rest, spec.element) for part in op.into})
    pending: list[MpiBuffer] = []
    for name in sorted(laid_out):
        target = working.get(name, name)
        layout = state.layout(name, list(known[target].shape))
        working[name] = relayout_array(tree, target, layout, function, pending, name not in requests.resident)
    pack_mpi_buffers(func, pending)
    if requests.schedule_cleanup:
        canonicalize_schedule(tree, function)
    return working


#: The statements a ``keep_layout`` call may sit in: its copy runs before the statement and back after it.
SIMPLE_STATEMENTS = (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr)


def own_calls(stmt: ast.stmt, keep: Sequence[str]) -> list[ast.Call]:
    """The calls to the functions ``keep`` in ``stmt`` itself. Statements of its body do not count."""
    parts = [part for part in ast.iter_child_nodes(stmt) if not isinstance(part, ast.stmt)]
    return [n for part in parts for n in ast.walk(part) if isinstance(n, ast.Call) and ast.unparse(n.func) in keep]


def cells_of(node: ast.AST, arrays: Mapping[str, Array]) -> set[str]:
    """The arrays that ``node`` reads other than one element at a time.

    Metadata (``A.shape``) and single elements (``A[i, j]``) are values. No layout changes them.
    """
    if isinstance(node, ast.Name):
        return {node.id} & arrays.keys()
    if isinstance(node, ast.Attribute) and node.attr in METADATA and isinstance(node.value, ast.Name):
        return set()
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in arrays:
        indices = scalar_indices(node)
        if indices is not None and len(indices) == len(arrays[node.value.id].shape):
            return set().union(*(cells_of(index, arrays) for index in indices))
    return set().union(*(cells_of(child, arrays) for child in ast.iter_child_nodes(node)))


def keep_calls(tree: ast.Module, func: ast.FunctionDef, keep: Sequence[str], arrays: Mapping[str, Array]) -> None:
    """Give each call to a ``keep`` function the original of every array it takes.

    The original is a local row-major copy in the original element type. It is filled before the statement and
    copied back after it, because the callee may write it. The copies are element loops, so later passes rewrite
    them like other accesses. An array that the statement also uses outside these calls is refused. That use would
    miss what the callee writes.
    """
    if not keep:
        return
    calls: list[tuple[ast.stmt, list[ast.Call]]] = [
        (stmt, own_calls(stmt, keep)) for stmt in ast.walk(func) if isinstance(stmt, ast.stmt) and stmt is not func
    ]
    absent = [name for name in keep if not any(ast.unparse(call.func) == name for _, found in calls for call in found)]
    if absent:
        raise LayoutError(f"keep_layout {absent} are called nowhere in {func.name!r}")
    taken = names_in(tree)
    for stmt, found in calls:
        passed: dict[str, list[ast.Name]] = {}
        for call in found:
            for arg in [*call.args, *(k.value for k in call.keywords)]:
                if isinstance(arg, ast.Name) and arg.id in arrays:
                    passed.setdefault(arg.id, []).append(arg)
                    continue
                parts = sorted(cells_of(arg, arrays))
                if parts:
                    raise LayoutError(
                        f"{where(stmt)}: keep_layout call {ast.unparse(call.func)} takes {ast.unparse(arg)}, a part "
                        f"of {parts}; pass the whole array, which is copied into its original layout"
                    )
        if not passed:
            continue
        callees = sorted({ast.unparse(call.func) for call in found})
        if not isinstance(stmt, SIMPLE_STATEMENTS):
            raise LayoutError(
                f"{where(stmt)}: keep_layout call {', '.join(callees)} sits in a {type(stmt).__name__.lower()}; "
                "assign its result in a statement of its own first"
            )
        named = [node.id for node in ast.walk(stmt) if isinstance(node, ast.Name)]
        mixed = [name for name, args in passed.items() if named.count(name) != len(args)]
        if mixed:
            raise LayoutError(
                f"{where(stmt)}: {mixed} also occur beside the keep_layout call {', '.join(callees)}, which works on a "
                "copy; move the call into a statement of its own"
            )
        ensure_numpy(tree)
        before: list[ast.stmt] = []
        after: list[ast.stmt] = []
        for name, args in passed.items():
            spec = arrays[name]
            if spec.element is None:
                raise LayoutError(f"{where(stmt)}: {name!r} has no numpy element type to pass to a keep_layout call")
            copy = fresh_name(taken, f"kept_{name}")
            taken.add(copy)
            shape = keep_sizes(func, name, spec.shape)
            row_major = Laid(IndexMap.identity(shape))
            before.append(statement(f"{copy} = np.empty({tuple_text(shape)}, dtype=np.{spec.element})"))
            before += transfer(name, row_major, copy, row_major, shape)
            after += transfer(copy, row_major, name, row_major, shape)
            for arg in args:  # one copy per array, so a call that takes it twice still sees one array
                arg.id = copy
        body, at = locate(func, stmt)
        body[at : at + 1] = [*before, stmt, *after]
