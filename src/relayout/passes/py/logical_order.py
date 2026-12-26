# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a whole-array use sees beyond the cells: their order in memory, and whether a result shares them.

The logical view of a permuted array is Fortran-ordered, and numpy gives a result the order of its operand:
``T = A * 2`` would be Fortran-ordered too, which ``comm.Send(T)`` shows. The view of a permuted, padded or zipped
array is no single run of cells either, so ``A.reshape(-1)`` copies, and a write to it would miss the array.
:func:`keep_order` rewrites those uses before the accesses move:

- a use whose result keeps the order somewhere visible reads ``np.ascontiguousarray(A)``. A result that is only
  stored into another array (``B[:] = A * 2``) or reduced to a scalar shows no order and reads the view;
- a statement that may write through a flattened array runs on a row-major copy, stored back after it;
- a flattened array bound to a name is refused when it or the array is written afterwards.

A function the program calls with the array itself gets the view (``keep_layout`` gives it the original).
"""

import ast
from collections.abc import Sequence
from dataclasses import dataclass, field

from relayout.passes.py.common import (
    METADATA,
    MPI_BUFFERS,
    MPI_UNPACKED,
    VIEW_MAKERS,
    LayoutError,
    OuterScope,
    fresh_name,
    index_elements,
    keyword_role,
    locate,
    names_in,
    parse,
    shifts_axes,
    statement,
    where,
)

__all__ = ["keep_order", "unflatten_buffers"]

#: Calls that share the cells of a contiguous array and copy those of any other.
FLATTENING = frozenset({"ascontiguousarray", "ravel", "require", "reshape"})
#: Views with the array's axes in the array's order.
SAME_AXES = frozenset({"asanyarray", "asarray", "flip", "view"})
#: numpy functions and array methods that write their first operand.
WRITERS = frozenset(
    """at byteswap copyto fill fill_diagonal itemset partition place put put_along_axis putmask resize setfield setflags
    shuffle sort""".split()
)
#: Called with the array alone these give a scalar, or cells in logical order.
ORDERLESS = frozenset("all any argmax argmin flatten item max mean min prod std sum tobytes tolist var".split())
#: Builtins that read an array.
READERS = frozenset({"abs", "all", "any", "enumerate", "float", "int", "len", "list", "max", "min", "print", "sum"})
#: Attributes that show how the cells lie in memory.
MEMORY = frozenset({"__array_interface__", "base", "ctypes", "data", "flags", "strides"})


@dataclass(slots=True)
class Use:
    """One use of an array beyond reading an element. ``cells`` is the expression that names them, the array or one
    subscript of it, with ``rank`` dimensions (None = unknown). ``flat`` is the outermost flattening call on them, and
    ``buffer`` the mpi4py argument they are in, ``memory`` an attribute that shows how they lie. ``reordered``: a view the pass cannot follow the axes of."""

    cells: ast.expr
    stmt: ast.stmt
    rank: int | None
    names: set[str] = field(default_factory=set)
    writes: bool = False
    visible: bool = False
    flat: ast.Call | None = None
    buffer: ast.expr | None = None
    memory: ast.expr | None = None
    transposed: bool = False
    reordered: bool = False


class Occurrences(OuterScope):
    """The places the function's own scope reads the variable ``name``."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.found: list[ast.Name] = []

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id == self.name and isinstance(node.ctx, ast.Load):
            self.found.append(node)
        return node


def occurrences(body: Sequence[ast.stmt], name: str) -> list[ast.Name]:
    visitor = Occurrences(name)
    for stmt in body:
        visitor.visit(stmt)
    return visitor.found


def called(call: ast.Call) -> tuple[str, bool]:
    """The name ``call`` calls, and whether numpy has it (``np.f``, ``np.linalg.f``)."""
    if not isinstance(call.func, ast.Attribute):
        return ast.unparse(call.func), False
    return call.func.attr, ast.unparse(call.func).startswith(("np.", "numpy."))


def keeps_memory_order(call: ast.Call) -> bool:
    """Whether ``call`` asks for the order the cells have in memory (``order="K"`` or ``"A"``)."""
    values = [*call.args, *(k.value for k in call.keywords)]
    return any(isinstance(v, ast.Constant) and v.value in ("K", "A") for v in values)


class Climb:
    """Follows an array from where it is named up to what its statement does with it."""

    def __init__(self, func: ast.FunctionDef) -> None:
        self.parents = {id(child): node for node in ast.walk(func) for child in ast.iter_child_nodes(node)}

    def shows(self, node: ast.expr) -> bool:
        """Whether what is computed from ``node`` shows its memory order, not only stores or reduces its cells."""
        parent = self.parents[id(node)]
        if isinstance(parent, (ast.BinOp, ast.UnaryOp, ast.Compare)):
            return self.shows(parent)
        if isinstance(parent, ast.Assign):
            return not all(isinstance(target, ast.Subscript) for target in parent.targets)
        if isinstance(parent, ast.AugAssign):
            return not isinstance(parent.target, ast.Subscript)
        if isinstance(parent, (ast.If, ast.While, ast.Expr)) or (
            isinstance(parent, ast.Subscript) and node is parent.slice
        ):
            return False
        call = self.parents[id(parent)] if isinstance(parent, ast.Attribute) else parent
        if not isinstance(call, ast.Call) or keeps_memory_order(call):
            return True
        name, numpy = called(call)
        if name in ORDERLESS and len(call.args) == int(numpy) and not call.keywords:
            return False
        if name == "copy" and not numpy:
            return False
        return (
            name in VIEW_MAKERS | {"frombuffer"} or not (numpy or isinstance(parent, ast.Attribute)) or self.shows(call)
        )

    def use(self, start: ast.Name, rank: int | None) -> Use | None:
        """What the program does with the array ``start`` names, None when it reads an element or its metadata."""
        stmt: ast.AST = start
        while not isinstance(stmt, ast.stmt):
            stmt = self.parents[id(stmt)]
        out, node = Use(start, stmt, rank), start
        current: ast.expr = node
        while True:
            parent = self.parents[id(current)]
            if isinstance(parent, ast.Subscript) and current is parent.value:
                out.writes = isinstance(parent.ctx, ast.Store)
                if out.writes:
                    return out
                if current is start:
                    out.cells, out.rank = parent, kept_rank(parent, rank)
                    if out.rank == 0:
                        return None
                current = parent
            elif isinstance(parent, ast.Attribute):
                call = self.parents[id(parent)]
                if parent.attr in METADATA or parent.attr == "flat":
                    return None
                if parent.attr in MEMORY:
                    out.memory = parent
                    return out
                if isinstance(call, ast.Call) and call.func is parent:
                    if not self.enter(call, current, True, out):
                        return out
                    current = call
                else:
                    out.transposed ^= parent.attr == "T"
                    current = parent
            elif isinstance(parent, (ast.Call, ast.keyword)):
                call = parent if isinstance(parent, ast.Call) else self.parents[id(parent)]
                assert isinstance(call, ast.Call)
                if not self.enter(call, current, False, out):
                    return out
                current = call
            elif isinstance(parent, (ast.Tuple, ast.List, ast.Starred, ast.IfExp, ast.NamedExpr)):
                if isinstance(parent, ast.NamedExpr):
                    out.names |= names_in(parent.target)
                current = parent
            else:
                self.settle(parent, current, out)
                return out

    def settle(self, parent: ast.AST, node: ast.expr, out: Use) -> None:
        """The use of ``node`` by an operator or a statement."""
        if isinstance(parent, (ast.Assign, ast.AnnAssign)):
            targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
            out.names |= {n for t in targets if not isinstance(t, ast.Subscript) for n in names_in(t)}
        elif isinstance(parent, (ast.For, ast.comprehension)):
            if out.rank != 1:  # the rows; of one dimension the elements, which share no cells
                out.names |= names_in(parent.target)
            out.rank = None if out.rank is None else out.rank - 1
        elif isinstance(parent, ast.AugAssign) and parent.target is node:
            out.writes = True
        elif isinstance(parent, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.AugAssign, ast.Return)):
            out.visible = self.shows(node)

    def enter(self, call: ast.Call, arg: ast.expr, method: bool, out: Use) -> bool:
        """Note in ``out`` what ``call`` does with ``arg``, its operand or (``method``) the object it is called on;
        whether its result may share the cells."""
        name, numpy = called(call)
        keyword = next((k.arg for k in call.keywords if k.value is arg), None)
        slot = next((k for k, a in enumerate(call.args) if a is arg), None)
        if name in MPI_BUFFERS | dict.fromkeys(MPI_UNPACKED) and not method:
            sends, receives = MPI_BUFFERS.get(name, ((), range(len(call.args))))
            send, receive = (slot in sends, slot in receives) if keyword is None else (True, True)
            if name in MPI_BUFFERS and keyword is not None:
                send, receive = keyword_role(name, keyword)
            out.writes, out.buffer = receive, arg if send or receive else None
            return False
        first = method or (numpy and slot == 0)
        if first and name in FLATTENING:
            out.flat = call
            out.rank = 1 if name == "ravel" or [ast.unparse(a) for a in call.args[int(numpy) :]] == ["-1"] else None
            out.visible |= keeps_memory_order(call)
            return True
        if first and name in VIEW_MAKERS:
            whole = name == "transpose" and len(call.args) == int(numpy) and not call.keywords
            out.transposed ^= whole
            out.reordered |= not whole and name not in SAME_AXES
            return True
        if (first and name in WRITERS) or keyword == "out" or (slot == 0 and name == "at"):
            out.writes = True
        elif numpy or method:
            out.visible |= self.shows(arg)
        else:
            out.writes = name not in READERS
        return False


def kept_rank(node: ast.Subscript, rank: int | None) -> int | None:
    """The dimensions of a subscript of an array of ``rank`` dimensions, an index array counted as a scalar."""
    elements = None if rank is None else dimension_elements(node, rank)
    return None if elements is None else sum(isinstance(element, ast.Slice) for element in elements)


def dimension_elements(node: ast.Subscript, rank: int) -> list[ast.expr] | None:
    """The index of each of ``rank`` dimensions in a subscript, ``:`` where it names none, or None with a new axis."""
    elements = index_elements(node)
    dots = [k for k, element in enumerate(elements) if ast.unparse(element) == "..."]
    at = dots[0] if dots else len(elements)
    rest: list[ast.expr] = [ast.Slice() for _ in range(rank - len(elements) + len(dots))]
    elements[at : at + len(dots)] = rest
    return None if any(shifts_axes(element) for element in elements) else elements


def reorders(use: Use, order: Sequence[int]) -> bool:
    """Whether the cells of ``use``, of an array with dimension ``d`` on axis ``order[d]`` of its buffer, have their
    dimensions in another order than the buffer. One dimension has no order."""
    elements = dimension_elements(use.cells, len(order)) if isinstance(use.cells, ast.Subscript) else None
    axes = [a for d, a in enumerate(order) if elements is None or isinstance(elements[d], ast.Slice)]
    return axes != sorted(axes)


def replace_node(func: ast.FunctionDef, old: ast.expr, new: ast.expr) -> None:
    class Swap(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            return new if node is old else self.generic_visit(node)

    Swap().generic_visit(func)


def run_on_copy(func: ast.FunctionDef, stmt: ast.stmt, name: str) -> None:
    """``stmt`` run on a row-major copy of ``name``, stored back after it."""
    if not isinstance(stmt, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Expr)):
        raise LayoutError(
            f"{where(stmt)}: a call may write through a flattened {name!r}, which its layout keeps in pieces; make the "
            f"call in a statement of its own"
        )
    copied = fresh_name(names_in(func), f"relayout_flat_{name}_")
    for node in occurrences([stmt], name):
        node.id = copied
    body, at = locate(func, stmt)
    body.insert(at, statement(f"{copied} = np.ascontiguousarray({name})"))
    body.insert(at + 2, statement(f"{name}[...] = {copied}"))


def uses_of(func: ast.FunctionDef, name: str, rank: int | None) -> list[Use]:
    """The uses of ``name`` in program order, but the copies the passes made."""
    climb = Climb(func)
    found = [climb.use(node, rank) for node in occurrences(func.body, name)]
    return [use for use in found if use is not None and not any(n.startswith("relayout_") for n in use.names)]


def written_through(func: ast.FunctionDef, uses: Sequence[Use], seen: frozenset[str] = frozenset()) -> bool:
    """Whether the function may write an array with ``uses``, also through the names they bind to it."""
    return any(use.writes for use in uses) or any(
        written_through(func, uses_of(func, name, use.rank), seen | {name}) for use in uses for name in use.names - seen
    )


def unflatten_buffers(func: ast.FunctionDef, name: str, rank: int) -> None:
    """An mpi4py buffer ``name.reshape(...)`` or ``name.ravel()`` holds the cells ``name`` does, in logical order: the
    call takes the array, which :func:`~relayout.passes.py.pack_mpi_buffers.pack_mpi_buffers` packs so."""
    for use in uses_of(func, name, rank):
        if use.flat is not None and use.buffer is not None and not use.visible:
            first = use.buffer.elts[0] if isinstance(use.buffer, (ast.List, ast.Tuple)) else use.buffer
            operand = use.flat.func.value if isinstance(use.flat.func, ast.Attribute) else None
            if first is use.flat and use.cells in (operand, *use.flat.args):
                replace_node(func, use.flat, use.cells)


def keep_order(func: ast.FunctionDef, name: str, order: Sequence[int]) -> None:
    """Give every use of ``name`` in ``func`` what it saw in the program (see the module docstring). Dimension ``d``
    of the array is axis ``order[d]`` of its buffer, whose cells are no single run in logical order."""
    unflatten_buffers(func, name, len(order))
    for use in uses_of(func, name, len(order)):
        if use.memory is not None:
            raise LayoutError(
                f"{where(use.stmt)}: {ast.unparse(use.memory)} shows how the cells of {name!r} lie in memory, which its "
                f"layout changes; use a copy (np.array({name}))"
            )
        if use.flat is not None and use.buffer is not None:
            raise LayoutError(
                f"{where(use.stmt)}: an mpi4py call takes {ast.unparse(use.buffer)}, a part of a flattened {name!r}, "
                f"which its layout keeps in pieces; pass {name!r} or one subscript of it"
            )
    for stmt in {
        id(u.stmt): u.stmt for u in uses_of(func, name, len(order)) if u.flat is not None and u.writes
    }.values():
        run_on_copy(func, stmt, name)
    uses = uses_of(func, name, len(order))
    for k, use in enumerate(uses):
        if use.flat is not None and use.names:
            if any(later.writes for later in uses[k + 1 :]) or written_through(func, [use]):
                raise LayoutError(
                    f"{where(use.stmt)}: {sorted(use.names)} is a flattened {name!r}, which the layout of {name!r} makes "
                    f"a copy, and one of them is written later; index {name!r} itself, or flatten np.array({name})"
                )
    read_only = not written_through(func, uses)
    for use in uses:
        if not reorders(use, order):
            continue
        if use.visible or (use.names and read_only):
            row_major(func, use.cells)
        elif use.flat is None:
            for alias in sorted(use.names):
                follow_alias(func, name, alias, use, frozenset())


def row_major(func: ast.FunctionDef, cells: ast.expr, transposed: bool = False) -> None:
    placeholder = ast.Constant(None)
    replace_node(func, cells, placeholder)
    copied = parse("np.asfortranarray" if transposed else "np.ascontiguousarray")
    replace_node(func, placeholder, ast.Call(copied, [cells], []))


def follow_alias(func: ast.FunctionDef, name: str, alias: str, bound: Use, seen: frozenset[str]) -> None:
    """Keep the order of ``alias``, bound by ``bound`` to a view of the written array ``name``."""
    if alias in seen or bound.rank == 1:
        return
    for use in uses_of(func, alias, bound.rank):
        if use.rank == 1 and use.buffer is None:
            continue
        unknown = bound.reordered or use.rank is None
        if (
            use.buffer is not None
            or use.memory is not None
            or (unknown and use.visible)
            or (use.flat is not None and (use.writes or use.names))
        ):
            raise LayoutError(
                f"{where(use.stmt)}: {alias!r} is a view of {name!r}, whose layout reorders its cells; use {name!r} "
                f"itself here"
            )
        if use.visible:
            row_major(func, use.cells, bound.transposed)
        use.transposed ^= bound.transposed
        use.reordered |= bound.reordered
        for further in sorted(use.names):
            follow_alias(func, name, further, use, seen | {alias})
