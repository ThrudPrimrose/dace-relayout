# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a whole-array use sees beyond the cells: their order in memory, and which other arrays share them.

The logical view of a permuted array is Fortran-ordered and that of a padded or zipped one has gaps, so ``A * 2`` gets
another memory order (which mpi4py sends) and ``A.reshape(-1)`` copies where the program shared the cells.
:func:`keep_order` leaves the view to the uses that are blind to both: elements and slices, stores to them, names bound
to them, reductions to a scalar, results stored into an array, packed mpi4py buffers. Every other use gets a row-major
copy, stored back after the statement unless the use only reads.
"""

import ast
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from relayout.passes.py.common import (
    METADATA,
    MPI_BLOCKING,
    MPI_BUFFERS,
    MPI_UNPACKED,
    VIEW_MAKERS,
    LayoutError,
    arguments,
    augment_in_place,
    buffer_role,
    called,
    foreign,
    index_elements,
    is_written,
    names_in,
    parse,
    range_args,
    replace_node,
    run_on_copy,
    shifts_axes,
    where,
)

__all__ = ["keep_order"]

#: numpy functions and array methods that write an operand.
WRITERS = frozenset(
    """at byteswap copyto fill fill_diagonal itemset partition place put put_along_axis putmask resize setfield
    setflags shuffle sort""".split()
)
#: Called with the array alone these give a scalar, or cells in logical order.
ORDERLESS = frozenset("all any argmax argmin copy flatten item max mean min prod std sum tobytes tolist var".split())
#: Further numpy functions whose result has cells of its own.
FRESH = ORDERLESS | frozenset("concatenate dot empty_like full_like ones_like stack where zeros_like".split())
#: Builtins that read an array to a plain value, to an array of its own, and to its rows.
SCALARS = frozenset({"bool", "float", "int", "isinstance", "len", "print", "repr", "str"})
FOLDS = frozenset({"abs", "all", "any", "max", "min", "sorted", "sum"})
READERS = frozenset({"enumerate", "list", "reversed", "tuple", "zip"})


def is_names(target: ast.expr) -> bool:
    """Whether ``target`` is a tuple or list of plain names."""
    return isinstance(target, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in target.elts)


class Kind(IntEnum):
    """What an expression made of the array is (a slice of it, another view or a container of views, what a call that
    copies gapped cells returned, or a call that may return a view, an array of its own), or what the program does with
    it: read it, read or write only the cells, or run anything."""

    SLICE, VIEW, FLAT, CALL, OWN, READ, BLIND, WRITE, RUN = range(9)


@dataclass(slots=True)
class Use:
    node: ast.Name
    stmt: ast.stmt
    round: ast.stmt  # the outermost loop around it, else ``stmt``
    cells: ast.expr  # the name, or one subscript of it
    kind: Kind = Kind.BLIND
    names: dict[str, int | None] = field(default_factory=dict)  # the names bound to it, with their rank if known


def kept_rank(node: ast.Subscript, rank: int) -> int | None:
    """The dimensions of a subscript of an array of ``rank`` dimensions, an index array counted as a scalar."""
    elements = index_elements(node)
    dots = [ast.unparse(element) for element in elements].count("...")
    added = sum(shifts_axes(element) for element in elements) > dots
    return None if added else rank + dots - sum(not isinstance(element, ast.Slice) for element in elements)


class Scan:
    """The uses of the array ``name`` and of every name the function binds to a view of it."""

    def __init__(self, func: ast.FunctionDef, name: str, target: str, order: Sequence[int], done: set[ast.AST]) -> None:
        self.func, self.name, self.done, self.rank = func, name, done, len(order)
        self.permuted = list(order) != sorted(order)
        self.parents: dict[ast.AST, ast.AST] = {}
        self.found: list[Use] = []
        for stmt in func.body:
            self.index(stmt, stmt, None, frozenset())
        self.at = {node: k for k, node in enumerate(self.parents)}
        # a loop over anything but a range binds arrays, and ``+=`` binds nothing: a name so shared keeps its rank
        loops = [n for n in self.at if isinstance(n, ast.For) and range_args(n.iter) is None]
        kept = {n for loop in loops for n in ast.walk(loop.target)}
        kept |= {n.target for n in self.at if isinstance(n, ast.AugAssign)}
        names = [n for n in self.at if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
        stores = [n.id for n in names if n not in kept]
        calls = [(n.targets[0], n.value) for n in self.at if isinstance(n, ast.Assign)]
        made = [ast.unparse(t) for t, value in calls if isinstance(value, ast.Call) and called(value)[1]]
        self.arrays = {target, name, *arguments(func), *(n for n in made if made.count(n) == stores.count(n))}
        self.ranks: dict[str, int | None] = {name: self.rank}
        known: dict[str, int | None] = {}
        while known != self.ranks:
            known = dict(self.ranks)
            self.uses = [use for use in self.found if use.node.id in known]
            for use in self.uses:
                use.names, use.cells = {}, use.node
                use.kind = self.climb(use)
            views = [use for use in self.uses if use.kind < Kind.OWN]
            for alias in {alias for use in views for alias in use.names}:
                ranks = {use.names[alias] for use in views if alias in use.names}
                binds = {use.stmt for use in self.uses if alias in use.names and not isinstance(use.stmt, ast.For)}
                self.ranks[alias] = (
                    ranks.pop() if len(ranks) == 1 and len(binds) + made.count(alias) == stores.count(alias) else None
                )

    def index(self, node: ast.AST, stmt: ast.stmt, loop: ast.stmt | None, hidden: frozenset[str]) -> None:
        """Note the parents and the array names under ``node``, but the parameters ``hidden`` of nested functions."""
        self.parents.setdefault(node, self.func)
        if isinstance(node, ast.stmt):
            stmt, loop = node, loop or (node if isinstance(node, (ast.For, ast.While)) else None)
        if isinstance(node, (ast.Lambda, ast.FunctionDef)):
            hidden |= {n.arg for n in ast.walk(node.args) if isinstance(n, ast.arg)}
        if isinstance(node, ast.Name) and node.id not in hidden:
            if isinstance(node.ctx, ast.Load) or isinstance(self.parents[node], ast.AugAssign):
                self.found.append(Use(node, stmt, loop or stmt, node))
        for child in ast.iter_child_nodes(node):
            self.parents[child] = node
            self.index(child, stmt, loop, hidden)

    def stored(self, target: ast.expr) -> bool:
        """Whether an assignment to ``target`` copies cells into an array, and binds no name or entry of a dict."""
        if not isinstance(target, ast.Subscript):
            return False
        base: ast.expr = target
        while isinstance(base, (ast.Subscript, ast.Attribute, ast.Call)):
            base = base.func if isinstance(base, ast.Call) else base.value
        known = isinstance(base, ast.Name) and (base.id in self.arrays or bool(self.ranks.get(base.id)))
        key = ast.unparse(target.slice)
        return (known or ":" in key) and key[0] not in "'\""

    def climb(self, out: Use) -> Kind:
        """What the program does with the array ``out.node`` names, from there up to the statement."""
        node: ast.expr = out.node
        rank = self.ranks[out.node.id]
        kind = Kind.VIEW if rank is None else Kind.SLICE
        while (parent := self.parents[node]) not in self.done:
            write = Kind.WRITE if kind <= Kind.VIEW else Kind.RUN
            match parent:
                case ast.Subscript(value=value, ctx=ctx) if value is node:
                    if not isinstance(ctx, ast.Load):
                        return write
                    left = kept_rank(parent, self.rank if rank is None else rank)
                    if (kind <= Kind.VIEW and left == 0) or (
                        kind is Kind.FLAT and rank == 1 and kept_rank(parent, 1) == 0
                    ):
                        return Kind.BLIND
                    if kind is Kind.SLICE:
                        out.cells, rank = parent if node is out.node else out.cells, left
                        kind = Kind.VIEW if rank is None else kind
                case ast.Subscript(ctx=ctx):  # node is the index
                    return Kind.READ if isinstance(ctx, ast.Load) and not isinstance(node, ast.Compare) else Kind.BLIND
                case ast.Attribute(attr=attr) if attr in METADATA:
                    return Kind.BLIND
                case ast.Attribute(attr="__array_interface__" | "ctypes" | "data"):
                    raise LayoutError(
                        f"{where(out.stmt)}: {ast.unparse(parent)} is the address of the cells of {self.name!r}, which "
                        f"its layout moves; use a copy (np.array({self.name}))"
                    )
                case ast.Attribute(attr="T" | "real" | "imag"):
                    kind = max(kind, Kind.VIEW)
                case ast.Attribute(attr=attr) if vars(self.parents[parent]).get("func") is not parent:
                    return write if attr == "flat" else Kind.RUN
                case ast.Attribute() | ast.Call() | ast.keyword():
                    call = parent if isinstance(parent, ast.Call) else self.parents[parent]
                    assert isinstance(call, ast.Call)
                    loop, name = self.parents[call], called(call)[0]
                    if (
                        isinstance(loop, ast.For)
                        and isinstance(loop.target, ast.Tuple)
                        and name in ("enumerate", "zip")
                    ):
                        rows = loop.target.elts[1 if name == "enumerate" else call.args.index(node)]
                        return self.bind(out, [rows], kind, rank and rank - 1)
                    kind = self.enter(out, call, node, kind)
                    parent, rank = call, 1 if ast.unparse(call).endswith((".ravel()", ".reshape(-1)")) else rank
                case ast.BinOp() | ast.UnaryOp() | ast.Compare():
                    if isinstance(parent, ast.Compare) and isinstance(parent.ops[0], (ast.Is, ast.IsNot)):
                        return Kind.BLIND
                    kind = Kind.OWN
                case ast.If() | ast.While() | ast.Assert() | ast.FormattedValue():
                    return Kind.BLIND
                case ast.Tuple(elts=items) if any(self.paired(parent)):
                    return self.bind(out, [elts[items.index(node)] for elts in self.paired(parent)], kind, rank)
                case ast.IfExp(test=test, body=body, orelse=orelse) if test is node or not (
                    isinstance(body, ast.Constant) or isinstance(orelse, ast.Constant)
                ):  # a choice of arrays is one
                    if test is node:
                        return Kind.BLIND
                case ast.Tuple() | ast.List() | ast.Dict() | ast.Starred() | ast.BoolOp() | ast.IfExp():
                    kind = max(kind, Kind.VIEW)
                case ast.AugAssign(target=target):
                    return write if target is node else Kind.BLIND if self.stored(target) else Kind.READ
                case ast.Assign() | ast.AnnAssign() | ast.For():
                    targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
                    return self.bind(out, targets, kind, rank and rank - isinstance(parent, ast.For))
                case ast.comprehension(iter=rows) if rows is not node or (kind is Kind.SLICE and rank == 1):
                    return Kind.BLIND
                case ast.Return() | ast.Lambda() | ast.Expr():
                    return Kind.READ
                case _:
                    return Kind.READ if kind is Kind.OWN else Kind.RUN
            if kind > Kind.OWN:
                return kind
            assert isinstance(parent, ast.expr)
            node = parent
        return Kind.BLIND

    def paired(self, values: ast.Tuple) -> list[list[ast.expr]]:
        """The names each target of ``a, b = values`` gives the values, if ``values`` is so assigned."""
        stmt = self.parents[values]
        targets = stmt.targets if isinstance(stmt, ast.Assign) else []
        found = [t.elts for t in targets if isinstance(t, ast.Tuple) and len(t.elts) == len(values.elts)]
        starred = any(isinstance(e, ast.Starred) for elts in [values.elts, *found] for e in elts)
        return found if len(found) == len(targets) and not starred else []

    def bind(self, out: Use, targets: Sequence[ast.expr], kind: Kind, rank: int | None) -> Kind:
        """An expression of the array assigned to ``targets``, each of ``rank`` dimensions if it is a slice."""
        kept = [target for target in targets if not self.stored(target)]
        if not kept or (kind is Kind.SLICE and rank == 0):
            return Kind.BLIND
        if kind is not Kind.OWN and all(
            ast.unparse(t).startswith(("relayout_flat_", "relayout_packed_")) for t in kept
        ):
            return Kind.BLIND  # the copy of a pass
        if kind is Kind.SLICE and rank == 1 and all(is_names(t) for t in kept):
            return Kind.BLIND  # a row unpacked into its elements
        for target in kept:
            if (
                not isinstance(target, ast.Name) and kind is not Kind.OWN
            ):  # an object the pass does not follow may hold the array
                kind = max(kind, Kind.VIEW if isinstance(target, (ast.Tuple, ast.List)) else Kind.FLAT)
            out.names |= dict.fromkeys(names_in(target))
        if kind is Kind.SLICE:
            out.names = dict.fromkeys(out.names, rank)
        return kind

    def enter(self, out: Use, call: ast.Call, node: ast.expr, kind: Kind) -> Kind:
        """What ``call`` makes of its operand ``node``, an expression of kind ``kind``."""
        name, numpy = called(call)
        slot = call.args.index(node) if node in call.args else 0
        alone = len(call.args) == int(numpy) and not call.keywords
        if name in MPI_BUFFERS or name in MPI_UNPACKED:
            send, receive = buffer_role(call, node)
            first = node.elts[0] if isinstance(node, (ast.List, ast.Tuple)) else node
            packed = name in MPI_BUFFERS and first is out.cells and out.node.id == self.name
            if not packed and (name in MPI_BLOCKING or not receive):
                return Kind.RUN if receive else Kind.READ
            if self.permuted and not packed:
                raise LayoutError(
                    f"{where(out.stmt)}: {name} uses {ast.unparse(node)} after it returns, and the layout reorders the "
                    f"cells of {self.name!r}; pass {self.name!r} or one subscript of it alone to a call that waits"
                )
            return Kind.WRITE if receive else Kind.BLIND
        if not numpy and not (isinstance(call.func, ast.Attribute) and call.func.value is node):
            rows = name in ("max", "min", "sorted") and self.ranks[out.node.id] != 1  # which it returns or lists
            made = Kind.VIEW if rows or name in READERS else Kind.OWN if name in FOLDS else Kind.RUN
            made = Kind.READ if made is Kind.RUN and kind is Kind.OWN else made
            return Kind.BLIND if name in SCALARS else max(kind, made)
        if name in ORDERLESS and alone and not (numpy and name == "copy"):  # np.copy keeps the stored order
            return Kind.BLIND
        function = np.__dict__.get(name)
        operands = function.nin if isinstance(function, np.ufunc) else 9 if name in ("einsum", "where") else 2
        given = {k.arg for k in call.keywords}
        written = slot >= operands or any(k.arg == "out" and k.value is node for k in call.keywords)
        if isinstance(function, np.ufunc) and "out" in given and isinstance(self.parents[call], ast.Expr):
            return Kind.BLIND if not written else Kind.WRITE if kind <= Kind.VIEW else Kind.RUN
        if any(
            isinstance(n, ast.Constant) and n.value in ("K", "A")
            for n in [*call.args, *(k.value for k in call.keywords)]
        ):
            return Kind.READ
        if written or name in WRITERS or given & {"copy", "op_flags", "out"}:
            return Kind.RUN
        if name in ("asanyarray", "asarray") and alone:
            return kind
        if name in VIEW_MAKERS:
            return max(kind, Kind.FLAT if name in ("ascontiguousarray", "ravel", "require", "reshape") else Kind.VIEW)
        return max(kind, Kind.OWN if name in FRESH or isinstance(function, np.ufunc) else Kind.CALL)

    def later(self, use: Use) -> bool:
        """Whether the array may be written, also through the names ``use`` binds, while these are in use."""
        first, at = self.at[use.round], self.at[use.stmt]
        if not any(first <= self.at[u.stmt] <= at for u in self.uses if u.node.id in use.names):
            first = at + (use.kind is Kind.RUN)  # else the next round of the loop reads what this one bound
        return any(self.at[u.stmt] >= first for u in self.uses if u.kind >= Kind.WRITE)


def keep_order(func: ast.FunctionDef, name: str, target: str, order: Sequence[int]) -> None:
    """Give every use of ``name`` in ``func`` what it saw in the program (see the module docstring), before its accesses
    move to ``target``. Dimension ``d`` of the array is axis ``order[d]`` of its buffer."""
    augment_in_place(func, {name})
    done: set[ast.AST] = set()
    while True:
        scan = Scan(func, name, target, order, done)
        settled = (Kind.SLICE, Kind.BLIND, Kind.WRITE)
        todo = [
            u
            for u in scan.uses
            if u.kind not in settled and not (u.kind is Kind.VIEW and (scan.ranks[u.node.id] is None or scan.later(u)))
        ]
        if not todo:
            return
        # what a statement binds may settle the uses of the name, and a read beside a write has to see it
        order_of = {Kind.RUN: 1, Kind.OWN: 2, Kind.READ: 2}
        use = min(todo, key=lambda u: (scan.ranks[u.node.id] is None, order_of.get(u.kind, 0)))
        alias, later = use.node.id, scan.later(use)
        beside = [u for u in scan.uses if u.stmt is use.stmt and (u.node.id == alias or use.kind is Kind.RUN)]
        others = sorted({u.node.id for u in beside} - {alias})
        if use.kind is Kind.RUN and others and scan.ranks[alias] is not None:
            raise LayoutError(
                f"{where(use.stmt)}: {alias!r} and {others} are views of {name!r} in one statement that calls a function, "
                f"which would get a copy of each; name one of them there"
            )
        if scan.ranks[alias] is None:
            raise LayoutError(
                f"{where(use.stmt)}: {alias!r} is a view of {name!r}, whose layout reorders its cells; use {name!r} itself "
                f"here, and no other name for it"
            )
        if use.kind is Kind.FLAT and later:
            raise LayoutError(
                f"{where(use.stmt)}: {sorted(use.names)} is a flattened {name!r}, which the layout of {name!r} makes a "
                f"copy, and one of them is written later; index {name!r} itself, or flatten np.array({name})"
            )
        if use.kind < Kind.RUN and not (use.kind is Kind.CALL and later):
            copied = parse("np.ascontiguousarray()")
            assert isinstance(copied, ast.Call)
            replace_node(func, use.cells, copied)
            copied.args = [use.cells]
            done.add(copied)
            continue
        bound = {n.id for n in ast.walk(use.stmt) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        holders = bound | (names_in(use.stmt) - {alias, "np", *scan.arrays})
        returned = ast.unparse(use.stmt).startswith(("return", "relayout_value_"))
        shares = (bound or foreign(use.stmt)) and not returned
        kept = bool(shares) and (later or any(is_written(func, holder) for holder in holders))
        run_on_copy(
            func, use.stmt, [u.node for u in beside], back=any(u.kind >= Kind.WRITE for u in beside), unshared=kept
        )
