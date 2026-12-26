# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The element type an mpi4py call moves when an array of it is cast. The two sides of an exchange have one type in the
program, so a cast of one side alone would send bytes the other side reads as another type.

:func:`keep_exchange_types` decides per exchange: a collective call, or all point-to-point calls of the function
together, as the pass cannot pair them. Where the call names every buffer itself and all are cast alike, the exchange
moves the cast type. Else each buffer goes through a copy of its original type: the array's own, or for one computed
from a cast array what numpy makes of the two.
"""

import ast
from collections.abc import Collection

from relayout.layout import IndexMap
from relayout.passes.py.common import (
    METADATA,
    MPI_BLOCKING,
    MPI_BUFFERS,
    MPI_UNPACKED,
    RECV_KEYWORDS,
    SEND_KEYWORDS,
    Array,
    LayoutError,
    Uses,
    allocation,
    buffer_role,
    called,
    foreign,
    names_in,
    run_on_copy,
    where,
)
from relayout.passes.py.pack_mpi_buffers import MpiBuffer, pack_mpi_buffers
from relayout.passes.py.placement import Laid
from relayout.passes.py.rewrite_accesses import Rewriter

__all__ = ["keep_exchange_types"]


def takes_type(node: ast.AST, names: Collection[str]) -> bool:
    """Whether the element type of what ``node`` computes may come from an array of ``names``."""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Compare) or (isinstance(node, ast.Attribute) and node.attr in METADATA - {"dtype"}):
        return False
    if isinstance(node, ast.Subscript):
        return takes_type(node.value, names)
    if isinstance(node, ast.Call):
        if ast.unparse(node.func) in ("float", "int", "len", "bool", "range"):
            return False
        stated = [k.value for k in node.keywords if k.arg == "dtype"]
        if isinstance(node.func, ast.Attribute) and node.func.attr == "astype":
            stated += node.args[:1]
        made = allocation(node)
        if made is not None:
            stated = [ast.Constant(None) if made.dtype is None else made.dtype]
        if stated:
            return takes_type(stated[0], names)
    return any(takes_type(child, names) for child in ast.iter_child_nodes(node))


def typed_like(func: ast.FunctionDef, cast: Collection[str]) -> tuple[set[str], set[str]]:
    """The names of ``func`` whose element type may come from an array of ``cast``, and those of them whose original
    type numpy's promotion does not give: another function made them, or the pass cannot pair them with a value."""
    bound: list[tuple[ast.expr, ast.expr]] = []
    added: list[tuple[ast.Name, ast.expr]] = []
    own: set[str] = set()
    for node in ast.walk(func):
        match node:
            case ast.Assign(targets=targets, value=value):
                bound += [(target, value) for target in targets if not isinstance(target, ast.Subscript)]
                own |= names_in(targets[0]) if allocation(value) is not None else set()
            case ast.For(target=target, iter=value):
                bound.append((target, value))
            case ast.comprehension(target=target, iter=value):  # out of reach of a copy made before the statement
                bound.append((ast.Tuple([target]), value))
            case ast.AnnAssign(target=target, value=ast.expr() as value) | ast.NamedExpr(target=target, value=value):
                bound.append((target, value))
            case ast.AugAssign(target=ast.Name() as target, value=value):
                added.append((target, value))
    bound += [(target, value) for target, value in added if target.id not in own]  # ``+=`` keeps an array's type
    found: set[str] = set()
    unsure: set[str] = set()
    size = -1
    while size < len(found) + len(unsure):
        size = len(found) + len(unsure)
        for target, value in bound:
            names = names_in(target)
            if takes_type(value, {*cast, *found}):
                found |= names
                sure = isinstance(target, ast.Name) and not foreign(value) and not names_in(value) & unsure
                unsure |= set() if sure else names
    return found - set(cast), unsure - set(cast)


def buffers(call: ast.Call, method: str) -> list[ast.expr]:
    """The buffer arguments of the mpi4py call ``call`` of ``method``."""
    base = method.removesuffix("_init").removeprefix("I").capitalize()
    second = (1,) if "eighbor" in base or "educe" in base else ()
    sends, receives = MPI_BUFFERS.get(base) or MPI_BUFFERS.get(base[:-1]) or ((0,), second)
    given = [arg for k, arg in enumerate(call.args) if k in (*sends, *receives)]
    given += [k.value for k in call.keywords if k.arg in SEND_KEYWORDS | RECV_KEYWORDS]
    return [arg for arg in given if not isinstance(arg, ast.Constant) and not ast.unparse(arg).endswith("IN_PLACE")]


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
    original type unless all buffers of the exchange are arrays of the same cast (``alike``) the call names."""
    cast = {name, *alike}
    computed, unsure = typed_like(func, cast)
    exchanges: dict[ast.AST, list[tuple[ast.Call, ast.expr]]] = {}
    for call in [n for n in ast.walk(func) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]:
        method, _ = called(call)
        if method in MPI_BUFFERS or method in MPI_UNPACKED:
            paired = "send" in method.lower() or "recv" in method.lower()
            exchanges.setdefault(func if paired else call, []).extend((call, arg) for arg in buffers(call, method))
    # an array of the same cast, or the buffer the cast before this one packed it in
    alike = cast | {n for n in computed if n.startswith("relayout_packed_")}
    mixed = [
        item
        for group in exchanges.values()
        if not all(isinstance(arg, (ast.Name, ast.Subscript)) and Uses.root(arg) in alike for _, arg in group)
        for item in group
    ]
    real = {"complex128": "float64", "complex64": "float32"}.get(spec.element or "", spec.element)
    for call, arg in mixed:
        first = arg.elts[0] if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts else arg
        array = first.value if isinstance(first, ast.Subscript) else first
        direct = isinstance(array, ast.Name) and array.id == name and called(call)[0] in MPI_BUFFERS
        for changed in sorted(names_in(first) & {name, *computed}) if not direct else ():
            if changed.startswith("relayout_") or not takes_type(first, {changed}):
                continue
            receive = buffer_role(call, arg)[1]
            if changed in unsure or (receive and called(call)[0] not in MPI_BLOCKING):
                raise LayoutError(
                    f"{where(call)}: {ast.unparse(call.func)} takes {ast.unparse(arg)}, whose element type the cast of "
                    f"{name!r} may change; give {changed!r} its type (dtype=...)"
                )
            stmt = next(s for s in reversed([*ast.walk(func)]) if isinstance(s, ast.stmt) and call in ast.walk(s))
            dtype = f"np.result_type({changed}, np.{real}) if {changed}.dtype.kind in 'fc' else {changed}.dtype"
            nodes = [n for n in ast.walk(stmt) if isinstance(n, ast.Name) and n.id == changed]
            run_on_copy(func, stmt, nodes, receive, dtype=f"np.{spec.element}" if changed == name else dtype)
    found: list[MpiBuffer] = []
    rewriter = CastBuffers(name, name, Laid(IndexMap.identity(spec.shape)), spec.shape, found, (), spec.element)
    rewriter.calls = {id(call) for call, _ in mixed}
    func.body = rewriter.statements(func.body)
    pack_mpi_buffers(func, found)
