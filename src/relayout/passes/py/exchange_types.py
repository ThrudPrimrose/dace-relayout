# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The element type an mpi4py call moves when an array of it is cast. The two sides of an exchange have one type in the
program, so a cast of one side alone would send bytes the other side reads as another type.

:func:`keep_exchange_types` decides per exchange: a collective call, or all point-to-point calls of the function
together, as the pass cannot pair them. Where every buffer takes the cast type (cast alike, or computed from such an
array) the exchange moves it. Else each cast array goes through a buffer of its original type.
"""

import ast
from collections.abc import Collection

from relayout.layout import IndexMap
from relayout.passes.py.common import (
    METADATA,
    MPI_BUFFERS,
    MPI_UNPACKED,
    RECV_KEYWORDS,
    SEND_KEYWORDS,
    Array,
    LayoutError,
    Uses,
    allocation,
    names_in,
    where,
)
from relayout.passes.py.logical_order import unflatten_buffers
from relayout.passes.py.pack_mpi_buffers import MpiBuffer, pack_mpi_buffers
from relayout.passes.py.placement import Laid
from relayout.passes.py.rewrite_accesses import Rewriter

__all__ = ["keep_exchange_types"]


def exchange(method: str) -> tuple[tuple[int, ...], bool]:
    """The positions of the buffers of mpi4py's ``method``, and whether it is point to point."""
    base = method.removesuffix("_init").removesuffix("_replace")
    if base[0] == "I" and base[1:].capitalize() in MPI_BUFFERS | dict.fromkeys(MPI_UNPACKED):
        base = base[1:].capitalize()
    if base in MPI_BUFFERS or base[:-1] in MPI_BUFFERS:
        sends, receives = MPI_BUFFERS[base if base in MPI_BUFFERS else base[:-1]]
        slots = (*sends, *receives)
    else:
        slots = (0, 1) if "eighbor" in base or "educe" in base else (0,)
    return slots, "send" in base.lower() or "recv" in base.lower()


def takes_type(node: ast.AST, names: Collection[str]) -> bool:
    """Whether the element type of what ``node`` computes may come from an array of ``names``."""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Attribute) and node.attr in METADATA - {"dtype"}:
        return False
    if isinstance(node, ast.Compare):
        return False
    if isinstance(node, ast.Subscript):
        return takes_type(node.value, names)
    if isinstance(node, ast.Call):
        if ast.unparse(node.func) in ("float", "int", "len", "bool", "range"):
            return False
        stated = [k.value for k in node.keywords if k.arg == "dtype"]
        if isinstance(node.func, ast.Attribute) and node.func.attr == "astype":
            stated = stated or node.args[:1]
        made = allocation(node)
        if made is not None:
            stated = stated or ([made.dtype] if made.dtype is not None else [ast.Constant(None)])
        if stated:
            return takes_type(stated[0], names)
    return any(takes_type(child, names) for child in ast.iter_child_nodes(node))


def typed_like(func: ast.FunctionDef, cast: Collection[str]) -> set[str]:
    """The names of ``func`` bound to a value whose element type comes from an array of ``cast``."""
    out: set[str] = set()
    while True:
        found = set()
        for node in ast.walk(func):
            if isinstance(node, ast.Assign) and takes_type(node.value, {*cast, *out}):
                found |= {n for t in node.targets if not isinstance(t, ast.Subscript) for n in names_in(t)}
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                if takes_type(node.value, {*cast, *out}) and not allocated(func, node.target.id):
                    found.add(node.target.id)
        if found <= out | set(cast):
            return out
        out |= found - set(cast)


def allocated(func: ast.FunctionDef, name: str) -> bool:
    """Whether ``name`` is bound to a numpy allocation, whose type an augmented assignment keeps."""
    return any(
        isinstance(node, ast.Assign) and allocation(node.value) is not None and name in names_in(node.targets[0])
        for node in ast.walk(func)
    )


class CastBuffers(Rewriter):
    """The buffers of ``name`` in ``calls``, taken out for :func:`pack_mpi_buffers`; every other access stays."""

    calls: Collection[int]

    def visit_Call(self, node: ast.Call) -> ast.AST:
        return super().visit_Call(node) if id(node) in self.calls else self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        return self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return node


def keep_exchange_types(func: ast.FunctionDef, name: str, spec: Array, alike: Collection[str]) -> None:
    """Move every buffer of ``name`` (``spec``: its shape and original element type), about to be cast, in its
    original type where another buffer of the exchange keeps that type. ``alike`` are the arrays of the same cast."""
    unflatten_buffers(func, name, len(spec.shape))
    cast = {name, *alike}
    derived = typed_like(func, cast)
    exchanges: dict[int, list[tuple[ast.Call, ast.expr]]] = {}
    for call in [n for n in ast.walk(func) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]:
        assert isinstance(call.func, ast.Attribute)
        if call.func.attr not in MPI_BUFFERS and call.func.attr not in MPI_UNPACKED:
            continue
        slots, paired_elsewhere = exchange(call.func.attr)
        given = [a for k, a in enumerate(call.args) if k in slots]
        given += [k.value for k in call.keywords if k.arg in SEND_KEYWORDS | RECV_KEYWORDS]
        buffers = [a for a in given if not isinstance(a, ast.Constant) and not ast.unparse(a).endswith("IN_PLACE")]
        exchanges.setdefault(0 if paired_elsewhere else id(call), []).extend((call, a) for a in buffers)
    mixed: set[int] = set()
    for buffers_of in exchanges.values():
        kept = [a for _, a in buffers_of if isinstance(a, (ast.List, ast.Tuple)) or not takes_type(a, cast | derived)]
        own = [(call, a) for call, a in buffers_of if takes_type(a, {name})]
        if not kept or not own and not any(takes_type(a, derived) for _, a in buffers_of):
            continue
        for call, buffer in buffers_of:
            array = buffer.elts[0] if isinstance(buffer, (ast.List, ast.Tuple)) and buffer.elts else buffer
            assert isinstance(call.func, ast.Attribute)
            unpacked = call.func.attr in MPI_UNPACKED and takes_type(buffer, {name})
            if unpacked or (takes_type(buffer, cast | derived) and Uses.root(array) not in cast):
                raise LayoutError(
                    f"{where(call)}: {call.func.attr} takes {ast.unparse(buffer)}, whose element type the cast of "
                    f"{name!r} changes, and {ast.unparse(kept[0])} keeps its type; cast both, or give the buffer its type"
                )
        mixed |= {id(call) for call, _ in own}
    if not mixed:
        return
    found: list[MpiBuffer] = []
    rewriter = CastBuffers(name, name, Laid(IndexMap.identity(spec.shape)), spec.shape, found, (), spec.element)
    rewriter.calls = mixed
    func.body = rewriter.statements(func.body)
    pack_mpi_buffers(func, found)
