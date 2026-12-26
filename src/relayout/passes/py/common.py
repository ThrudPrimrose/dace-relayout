# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What every Python layout pass shares: the refusal, the program's function and its arrays, where an array
is defined, read and written, and the statements a pass adds at the function's entry and exit.

A pass rewrites one function of a parsed module (:func:`kernel`) in place. As on an SDFG, an argument keeps
its contract with the caller: the function works on a local of its own, converted in at the entry and out at
the exit (:func:`add_exit` wraps the body so every return and raise passes the conversion out). A local array
is rewritten in place at its one definition (:func:`definition`).
"""

import ast
from collections.abc import Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from relayout.layout import substitute

__all__ = [
    "MPI_BLOCKING",
    "MPI_BUFFERS",
    "MPI_UNPACKED",
    "RECV_KEYWORDS",
    "SEND_KEYWORDS",
    "LAID",
    "Allocation",
    "Array",
    "LayoutError",
    "add_entry",
    "add_exit",
    "allocation",
    "arguments",
    "augment_in_place",
    "breaks",
    "buffer_role",
    "called",
    "definition",
    "keep_sizes",
    "OuterScope",
    "element_loops",
    "foreign",
    "fresh_name",
    "fully_written",
    "index_elements",
    "ensure_numpy",
    "is_read",
    "is_written",
    "kernel",
    "named_subscripts",
    "locate",
    "refuse_view",
    "replace_node",
    "run_on_copy",
    "scalar_indices",
    "shifts_axes",
    "laid_name",
    "names_in",
    "range_args",
    "parse",
    "statement",
    "statements",
    "tuple_text",
    "where",
]

#: mpi4py communicator method -> (positions of its send buffers, positions of its receive buffers),
#: the receive buffers also by keyword (``recvbuf``) and the send ones too (``sendbuf``, ``buf``).
MPI_BUFFERS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "Send": ((0,), ()),
    "Ssend": ((0,), ()),
    "Rsend": ((0,), ()),
    "Bsend": ((0,), ()),
    "Isend": ((0,), ()),
    "Recv": ((), (0,)),
    "Irecv": ((), (0,)),
    "Bcast": ((0,), (0,)),
    "Sendrecv": ((0,), (3,)),
    "Allreduce": ((0,), (1,)),
    "Reduce": ((0,), (1,)),
    "Alltoall": ((0,), (1,)),
    "Allgather": ((0,), (1,)),
    "Gather": ((0,), (1,)),
    "Scatter": ((0,), (1,)),
    "Scan": ((0,), (1,)),
    "Exscan": ((0,), (1,)),
}
#: The other mpi4py methods that take a buffer. A list, a counts argument or a request of theirs is not packed.
MPI_UNPACKED = frozenset(
    """
    Allgather_init Allgatherv Allgatherv_init Allreduce_init Alltoall_init Alltoallv Alltoallv_init Alltoallw
    Alltoallw_init Bcast_init Bsend_init Exscan_init Gather_init Gatherv Gatherv_init Iallgather Iallgatherv
    Iallreduce Ialltoall Ialltoallv Ialltoallw Ibcast Ibsend Iexscan Igather Igatherv Ireduce Ireduce_scatter
    Ireduce_scatter_block Irsend Iscan Iscatter Iscatterv Isendrecv Isendrecv_replace Issend Precv_init Psend_init
    Recv_init Reduce_init Reduce_local Reduce_scatter Reduce_scatter_block Reduce_scatter_block_init
    Reduce_scatter_init Rsend_init Scan_init Scatter_init Scatterv Scatterv_init Send_init Sendrecv_replace Ssend_init
    Neighbor_allgather Neighbor_allgather_init Neighbor_allgatherv Neighbor_allgatherv_init Neighbor_alltoall
    Neighbor_alltoall_init Neighbor_alltoallv Neighbor_alltoallv_init Neighbor_alltoallw Neighbor_alltoallw_init
    Ineighbor_allgather Ineighbor_allgatherv Ineighbor_alltoall Ineighbor_alltoallv Ineighbor_alltoallw
    Accumulate Attach Compare_and_swap Create Fetch_and_op Get Get_accumulate Put Raccumulate Rget Rget_accumulate Rput
    Pack Pack_external Unpack Unpack_external
    Iread Iread_all Iread_at Iread_at_all Iread_shared Read Read_all Read_all_begin Read_all_end Read_at Read_at_all
    Read_at_all_begin Read_at_all_end Read_ordered Read_ordered_begin Read_ordered_end Read_shared
    Iwrite Iwrite_all Iwrite_at Iwrite_at_all Iwrite_shared Write Write_all Write_all_begin Write_all_end Write_at
    Write_at_all Write_at_all_begin Write_at_all_end Write_ordered Write_ordered_begin Write_ordered_end Write_shared
    """.split()
)
#: The mpi4py methods that are done with their buffers when they return.
MPI_BLOCKING = frozenset(
    name
    for name in {*MPI_BUFFERS, *MPI_UNPACKED}
    if name[0] != "I" and not name.endswith(("_init", "_begin", "_end")) and "ccumulate" not in name
) - {"Attach", "Compare_and_swap", "Create", "Fetch_and_op", "Get", "Put", "Rget", "Rput"}
SEND_KEYWORDS, RECV_KEYWORDS = frozenset({"sendbuf", "buf"}), frozenset({"recvbuf"})


def called(call: ast.Call) -> tuple[str, bool]:
    """The name ``call`` calls, and whether numpy has it (``np.f``, ``np.linalg.f``)."""
    name = ast.unparse(call.func)
    return (name.rpartition(".")[2] if isinstance(call.func, ast.Attribute) else name), name.startswith(
        ("np.", "numpy.")
    )


def foreign(node: ast.AST) -> bool:
    """Whether ``node`` calls a function that is neither numpy's, an array method nor an mpi4py call."""
    calls = [called(n) for n in ast.walk(node) if isinstance(n, ast.Call)]
    known = np.ndarray.__dict__.keys() | MPI_BUFFERS.keys() | MPI_UNPACKED
    return any(not numpy and name not in known for name, numpy in calls)


def buffer_role(call: ast.Call, node: ast.expr) -> tuple[bool, bool]:
    """Whether the argument ``node`` of the mpi4py call ``call`` is a send buffer and whether a receive buffer (both
    for a method that is not packed). ``buf`` is the first argument by name, so it plays that argument's role."""
    assert isinstance(call.func, ast.Attribute)
    if call.func.attr not in MPI_BUFFERS:
        return True, True
    sends, receives = MPI_BUFFERS[call.func.attr]
    keyword = next((k.arg for k in call.keywords if k.value is node), "buf")
    slot = call.args.index(node) if node in call.args else 0
    if keyword == "buf":
        return slot in sends, slot in receives
    return keyword in SEND_KEYWORDS, keyword in RECV_KEYWORDS


#: The prefix of the local an argument is laid out into.
LAID = "laid_"


#: The prefix of a size's copy (:func:`keep_sizes`).
KEPT_SIZE = "relayout_size_"


class LayoutError(ValueError):
    """A use of an array the layout cannot be carried through."""


@dataclass(frozen=True, slots=True)
class Array:
    """A kernel array as the Python passes need it: its logical (row-major) ``shape``, one expression per
    dimension over names in scope in the function, and its element type's numpy name (None for a struct a
    ``zip`` made)."""

    shape: tuple[str, ...]
    element: str | None


def laid_name(name: str) -> str:
    return f"{LAID}{name}"


def parse(text: str) -> ast.expr:
    return ast.parse(text, mode="eval").body


def statement(text: str) -> ast.stmt:
    (out,) = ast.parse(text).body
    return out


def statements(text: str) -> list[ast.stmt]:
    return ast.parse(text).body


def where(node: ast.AST) -> str:
    return f"line {node.lineno}" if isinstance(node, (ast.expr, ast.stmt)) and "lineno" in vars(node) else "the program"


def range_args(node: ast.expr) -> list[ast.expr] | None:
    """The one to three arguments of a call of ``range``, else None."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range"):
        return None
    return list(node.args) if not node.keywords and 1 <= len(node.args) <= 3 else None


def names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def fresh_name(taken: set[str], base: str) -> str:
    """``base`` with a number that is not in ``taken``."""
    k = 0
    while f"{base}{k}" in taken:
        k += 1
    return f"{base}{k}"


def ensure_numpy(tree: ast.Module) -> None:
    """``import numpy as np`` at the top of ``tree`` unless it is there: the passes' statements call ``np``."""
    imported = any(
        isinstance(node, ast.Import) and any(alias.name == "numpy" and alias.asname == "np" for alias in node.names)
        for node in tree.body
    )
    if not imported:
        tree.body.insert(0, statement("import numpy as np"))


def tuple_text(values: Sequence[str]) -> str:
    """``values`` as the source of a tuple."""
    return f"({', '.join(values)}{',' if len(values) == 1 else ''})"


def kernel(tree: ast.Module, function: str | None = None) -> ast.FunctionDef:
    """The function a pass rewrites: the one named ``function``, or the module's only one."""
    found = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    if function is not None:
        found = [node for node in found if node.name == function]
    if len(found) != 1:
        named = "a function" if function is None else f"function {function!r}"
        raise LayoutError(f"the module defines {len(found)} matches for {named}; name the one to rewrite")
    return found[0]


def arguments(func: ast.FunctionDef) -> list[str]:
    args = func.args
    return [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]


def body_start(func: ast.FunctionDef) -> int:
    """The index of the first statement after the docstring and the kept sizes, which every entry statement reads."""
    first = func.body[0] if func.body else None
    docstring = (
        isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str)
    )
    start = 1 if docstring else 0
    while start < len(func.body):
        stmt = func.body[start]
        if not (isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]).startswith(KEPT_SIZE)):
            break
        start += 1
    return start


def add_entry(func: ast.FunctionDef, added: Sequence[ast.stmt], at: int | None = None) -> None:
    """``added`` run at the function's entry (:func:`body_start`), or before top-level statement ``at``."""
    index = body_start(func) if at is None else at
    func.body[index:index] = list(added)


def add_exit(func: ast.FunctionDef, added: Sequence[ast.stmt]) -> None:
    """``added`` run whenever the function leaves: its body in a ``try`` with ``added`` as the ``finally``."""
    if not added:
        return
    start = body_start(func)
    head, body = func.body[:start], func.body[start:] or [ast.Pass()]
    func.body = [*head, ast.Try(body=body, handlers=[], orelse=[], finalbody=list(added))]


def statement_lists(node: ast.AST) -> list[list[ast.stmt]]:
    """Every statement list in ``node``."""
    out = []
    for walked in ast.walk(node):
        for _, value in ast.iter_fields(walked):
            if isinstance(value, list) and value and all(isinstance(v, ast.stmt) for v in value):
                out.append(value)
    return out


def locate(func: ast.FunctionDef, stmt: ast.stmt) -> tuple[list[ast.stmt], int]:
    """The statement list holding ``stmt`` and its index there."""
    for body in statement_lists(func):
        for k, candidate in enumerate(body):
            if candidate is stmt:
                return body, k
    raise LayoutError(f"{where(stmt)}: the statement is no longer in the function")


def replace_node(func: ast.FunctionDef, old: ast.expr, new: ast.expr) -> None:
    class Swap(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            return new if node is old else self.generic_visit(node)

    Swap().generic_visit(func)


def augment_in_place(func: ast.FunctionDef, names: Collection[str]) -> None:
    """``A += x`` of an array of ``names`` as the store it is, ``A[...] += x``."""
    for node in ast.walk(func):
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id in names:
            node.target = ast.Subscript(ast.Name(node.target.id, ast.Load()), ast.Constant(...), ast.Store())


#: The expression a compound statement (or a return) evaluates once, before the rest of it.
HEADERS = {ast.If: "test", ast.For: "iter", ast.Return: "value"}


def run_on_copy(
    func: ast.FunctionDef,
    stmt: ast.stmt,
    nodes: Sequence[ast.Name],
    back: bool = True,
    unshared: bool = False,
    dtype: str = "",
) -> None:
    """``stmt`` run on a row-major copy (of type ``dtype``) of the array its ``nodes`` name, stored back after it.
    With ``unshared``, the function raises when anything still refers to the copy then: the program would share the
    array there."""
    name = nodes[0].id
    body, at = locate(func, stmt)
    if isinstance(stmt, ast.While) and not stmt.orelse:  # the test runs once a round, first in the body
        leave = ast.If(ast.UnaryOp(ast.Not(), stmt.test), [ast.Break()], [])
        stmt.test = ast.Constant(True)
        stmt.body.insert(0, leave)
        stmt, body, at = ast.copy_location(leave, stmt), stmt.body, 0
    header = HEADERS.get(type(stmt))
    delayed = [n for n in ast.walk(stmt) if isinstance(n, ast.Lambda) and any(node in ast.walk(n) for node in nodes)]
    if delayed or (header is None and "body" in stmt._fields):
        raise LayoutError(
            f"{where(stmt)}: a call here may write {name!r}, whose layout keeps its cells in another order; make the "
            f"call in a statement of its own"
        )
    taken = names_in(func)
    copied, value, ref = (fresh_name(taken, f"relayout_{kind}_{name}_") for kind in ("flat", "value", "ref"))
    for node in nodes:
        node.id = copied
    # np.ascontiguousarray returns a contiguous view itself, which the check for references would take for one kept
    make = f"np.array({name}, order='C'" if unshared else f"np.ascontiguousarray({name}"
    copy = statement(f"{copied} = {make}{dtype and f', dtype={dtype}'})")
    after = [statement(f"{name}[...] = {copied}")] if back else []
    if unshared:
        message = f"{where(stmt)}: the program keeps a reference to {name!r}, which its layout replaced by a copy here"
        after += statements(
            f"{ref} = __import__('weakref').ref({copied})\ndel {copied}\n"
            f"if {ref}() is not None:\n    raise ValueError({message!r})"
        )
    if header is not None:
        first = ast.copy_location(ast.Assign([ast.Name(value, ast.Store())], vars(stmt)[header]), stmt)
        vars(stmt)[header] = ast.Name(value, ast.Load())
        body[at:at] = [copy, first, *after]
    else:
        body[at : at + 1] = [copy, stmt, *after]


def leaks(func: ast.FunctionDef, loop: ast.For, names: set[str]) -> bool:
    """Whether ``func`` reads one of ``names`` outside ``loop`` where no other loop or comprehension binds it: a
    Python loop variable keeps its last value after the loop, which a tiled or merged loop changes."""
    inside = {id(n) for n in ast.walk(loop)}
    parents = {id(child): node for node in ast.walk(func) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(func):
        if not (isinstance(node, ast.Name) and node.id in names and isinstance(node.ctx, ast.Load)):
            continue
        if id(node) in inside:
            continue
        up: ast.AST | None = parents.get(id(node))
        bound = False
        while up is not None and not bound:
            if isinstance(up, ast.For):
                bound = node.id in names_in(up.target)
            elif isinstance(up, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                bound = any(node.id in names_in(g.target) for g in up.generators)
            up = parents.get(id(up))
        if not bound:
            return True
    return False


def breaks(body: Sequence[ast.stmt]) -> bool:
    """Whether ``body``, a loop's body, leaves its loop by a ``break`` (one not inside a loop nested in it): merged
    with an enclosing loop, it would leave that loop too."""
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Break):
            return True
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            stack.extend(node.orelse)  # a break in a loop's else leaves the enclosing loop
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def element_loops(shape: Sequence[str], params: Sequence[str], body: Sequence[ast.stmt]) -> list[ast.stmt]:
    """``body`` inside one loop per dimension of ``shape`` (``params[d]`` over ``range(shape[d])``)."""
    out: list[ast.stmt] = list(body)
    for param, extent in reversed(list(zip(params, shape, strict=True))):
        loop = statement(f"for {param} in range({extent}):\n    pass")
        assert isinstance(loop, ast.For)
        loop.body = out
        out = [loop]
    return out


@dataclass(frozen=True, slots=True)
class Allocation:
    """An array allocation ``np.<kind>(shape, ...)``: ``shape`` is the shape expression (positional or keyword),
    ``fill`` the value of a ``full`` (None otherwise) and ``dtype`` the element type expression (None = numpy's
    default)."""

    kind: str
    shape: ast.expr
    fill: ast.expr | None
    dtype: ast.expr | None


#: The numpy allocations whose cells a pass can allocate in a layout of its own.
ALLOCATIONS = ("zeros", "empty", "ones", "full")


def allocation(value: ast.expr) -> Allocation | None:
    """``value`` as a numpy allocation (``np.zeros(shape, dtype)``, ``np.full(shape, fill, dtype)``, ...), else
    None."""
    if not (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)):
        return None
    module = value.func.value
    if not (isinstance(module, ast.Name) and module.id in ("np", "numpy") and value.func.attr in ALLOCATIONS):
        return None
    kind = value.func.attr
    positional = list(value.args)
    keywords = {k.arg: k.value for k in value.keywords}
    if None in keywords or set(keywords) - {"shape", "fill_value", "dtype"}:
        return None
    fill = keywords.get("fill_value", positional[1] if kind == "full" and len(positional) > 1 else None)
    dtype_at = 2 if kind == "full" else 1
    dtype = keywords.get("dtype", positional[dtype_at] if len(positional) > dtype_at else None)
    shape = keywords.get("shape", positional[0] if positional else None)
    if shape is None or (kind == "full" and fill is None):
        return None
    return Allocation(kind, shape, fill, dtype)


def set_allocation_shape(call: ast.Call, shape: ast.expr) -> None:
    """Replace the shape of the allocation ``call`` (:func:`allocation`), where it stands: positional or keyword."""
    for keyword in call.keywords:
        if keyword.arg == "shape":
            keyword.value = shape
            return
    call.args[0] = shape


def named_subscripts(nodes: Iterable[ast.AST]) -> list[tuple[ast.Subscript, str]]:
    """Each subscript of a plain name among ``nodes``, with that name."""
    return [(n, n.value.id) for n in nodes if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)]


def index_elements(node: ast.Subscript) -> list[ast.expr]:
    return list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]


def shifts_axes(element: ast.expr) -> bool:
    """Whether an index is an ellipsis or a new axis: the ones after it index other dimensions than their position."""
    return ast.unparse(element) in ("...", "Ellipsis", "None", "newaxis", "np.newaxis", "numpy.newaxis")


def scalar_indices(node: ast.Subscript) -> list[ast.expr] | None:
    """The index expressions of an element access, or None when an index is a slice, an ellipsis or a new axis."""
    elements = index_elements(node)
    return None if any(isinstance(e, ast.Slice) or shifts_axes(e) for e in elements) else elements


def assignments_to(func: ast.FunctionDef, name: str) -> Iterator[ast.AST]:
    """Every node of ``func`` that binds ``name``."""
    for node in ast.walk(func):
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, (ast.Store, ast.Del)):
            yield node
        elif isinstance(node, ast.arg) and node.arg == name:
            yield node


def definition(func: ast.FunctionDef, name: str) -> tuple[list[ast.stmt], int]:
    """The statement list and index of ``name = <value>``, the only binding of local ``name``: a statement of the
    function's body, or of the body of a ``try`` there (the exit conversions of an argument wrap the body in one)."""
    bindings = list(assignments_to(func, name))
    body = func.body
    while True:
        for index, stmt in enumerate(body):
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
                and stmt.targets[0].id == name
            ):
                if len(bindings) != 1:
                    raise LayoutError(
                        f"{where(stmt)}: {name!r} is bound {len(bindings)} times; lay out an array bound once"
                    )
                return body, index
        tries = [stmt for stmt in body if isinstance(stmt, ast.Try) and not stmt.handlers]
        if len(tries) != 1:
            raise LayoutError(f"{name!r} is neither an argument of {func.name!r} nor defined once at its top level")
        body = tries[0].body


def keep_sizes(func: ast.FunctionDef, name: str, shape: Sequence[str]) -> tuple[str, ...]:
    """``shape`` of array ``name`` with each size the function assigns later replaced by a copy taken where the array
    starts (the function's entry for an argument, its definition for a local): the rewritten accesses and the
    conversion out read the sizes again."""
    if name in arguments(func):
        body, at = func.body, body_start(func)
    else:
        body, at = definition(func, name)
    kept: dict[str, str] = {}
    for size in sorted(set().union(*(names_in(parse(extent)) for extent in shape))):
        later = [n for stmt in body[at:] for n in ast.walk(stmt) if isinstance(n, ast.Name) and n.id == size]
        if any(isinstance(n.ctx, (ast.Store, ast.Del)) for n in later):
            kept[size] = fresh_name(names_in(func), f"{KEPT_SIZE}{size}_")
            body.insert(at, statement(f"{kept[size]} = {size}"))
            at += 1
    return tuple(substitute(extent, kept) for extent in shape) if kept else tuple(shape)


class OuterScope(ast.NodeTransformer):
    """A rewrite of the array ``name`` that leaves the body of a nested function with a parameter of that name."""

    name: str

    def visit_nested(self, node: ast.Lambda | ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        if not any(n.arg == self.name for n in ast.walk(node.args) if isinstance(n, ast.arg)):
            return self.generic_visit(node)
        node.args = self.visit(node.args)  # the defaults read the outer array
        return node

    visit_Lambda = visit_FunctionDef = visit_AsyncFunctionDef = visit_nested  # noqa: N815


#: The attributes of an array that read its metadata, not its cells.
METADATA = frozenset({"shape", "dtype", "size", "ndim", "nbytes", "itemsize"})


class Uses(ast.NodeVisitor):
    """Whether a function reads and whether it may write an array: a write is a store through a subscript,
    an augmented assignment, a method call on it, any call it is passed to (which may write through it) but
    an mpi4py call it is sent by, and any binding of a view of it to another name (``X = A``, ``row = A[i]``,
    ``for row in A``), which the function may write through. With ``rank``, an element access ``A[i, j]`` (one
    scalar index per dimension) is a value, no view."""

    def __init__(self, name: str, rank: int | None = None) -> None:
        self.name = name
        self.rank = rank
        self.read = False
        self.written = False
        self.store_targets: set[int] = set()

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self.mark_store(target)
        if any(not isinstance(target, ast.Subscript) for target in node.targets):
            self.mark_alias(node.value)  # a subscript target copies the value; any other binds it
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.mark_store(node.target)
        if node.value is not None and not isinstance(node.target, ast.Subscript):
            self.mark_alias(node.value)
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.mark_alias(node.value)
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self.mark_alias(node.iter)
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self.mark_alias(node.iter)
        self.generic_visit(node)

    def visit_withitem(self, node: ast.withitem) -> None:
        self.mark_alias(node.context_expr)
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return | ast.Yield) -> None:
        if node.value is not None:
            self.mark_alias(node.value)
        self.generic_visit(node)

    visit_Yield = visit_Return  # noqa: N815

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if self.root(node.target) == self.name:
            self.read = self.written = True
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        method = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if method in MPI_BUFFERS:  # an mpi4py call writes its receive buffers only
            operands = [a for a in (*node.args, *(k.value for k in node.keywords)) if buffer_role(node, a)[1]]
        else:
            operands = [*node.args, *(k.value for k in node.keywords)]
            if isinstance(node.func, ast.Attribute):
                operands.append(node.func.value)
        if any(self.root(operand) == self.name or self.aliases(operand) for operand in operands):
            self.written = True
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self.name and isinstance(node.ctx, ast.Load) and id(node) not in self.store_targets:
            self.read = True

    def mark_store(self, target: ast.expr) -> None:
        if isinstance(target, ast.Subscript) and self.root(target) == self.name:
            self.written = True
            self.store_targets.add(id(target.value))
        if isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self.mark_store(element)

    def mark_alias(self, value: ast.expr) -> None:
        if self.aliases(value):
            self.written = True

    def aliases(self, value: ast.expr) -> bool:
        """Whether ``value`` may be a view of the array (bound to a name, the function may write through it)."""
        if isinstance(value, ast.Name):
            return value.id == self.name
        if isinstance(value, ast.Subscript):
            if isinstance(value.value, ast.Name) and value.value.id == self.name and self.rank is not None:
                indices = scalar_indices(value)
                if indices is not None and len(indices) == self.rank:
                    return False
            return self.aliases(value.value)
        if isinstance(value, ast.Attribute):
            return value.attr not in METADATA and self.aliases(value.value)
        if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
            return any(self.aliases(element) for element in value.elts)
        if isinstance(value, ast.Starred):
            return self.aliases(value.value)
        if isinstance(value, ast.IfExp):
            return self.aliases(value.body) or self.aliases(value.orelse)
        if isinstance(value, ast.BoolOp):
            return any(self.aliases(v) for v in value.values)
        if isinstance(value, ast.NamedExpr):
            return self.aliases(value.value)
        if isinstance(value, ast.Dict):
            return any(self.aliases(v) for v in value.values)
        return False

    @staticmethod
    def root(node: ast.expr) -> str | None:
        """The array an element, a slice or an attribute of ``node`` belongs to."""
        while isinstance(node, (ast.Subscript, ast.Attribute)):
            node = node.value
        return node.id if isinstance(node, ast.Name) else None


def is_read(func: ast.FunctionDef, name: str, rank: int | None = None) -> bool:
    uses = Uses(name, rank)
    uses.visit(func)
    return uses.read


def is_written(func: ast.FunctionDef, name: str, rank: int | None = None) -> bool:
    """Whether ``func`` may write array ``name`` (of ``rank`` dimensions, if known), directly or through a view
    it binds (:class:`Uses`)."""
    uses = Uses(name, rank)
    uses.visit(func)
    return uses.written


#: numpy functions and array methods whose result may share the cells of their argument.
VIEW_MAKERS = frozenset(
    """
    array_split asanyarray asarray ascontiguousarray atleast_1d atleast_2d atleast_3d broadcast_arrays broadcast_to diag
    diagonal dsplit expand_dims flip fliplr flipud hsplit imag matrix_transpose moveaxis permute_dims ravel real require
    reshape rollaxis rot90 split squeeze swapaxes transpose unstack view vsplit
    """.split()
)


def refuse_view(stmt: ast.Assign, name: str) -> None:
    """Refuse to rewrite the local ``name`` when its definition ``stmt`` may share the cells of another array: the
    rewritten local has cells of its own, so a later write to one would miss the other."""
    value = stmt.value
    if isinstance(value, ast.Call):
        shares = isinstance(value.func, ast.Attribute) and value.func.attr in VIEW_MAKERS
    elif isinstance(value, ast.Attribute):
        shares = value.attr not in METADATA
    else:
        shares = isinstance(value, (ast.Name, ast.Subscript))
    if shares:
        raise LayoutError(
            f"{where(stmt)}: {name!r} is {ast.unparse(value)}, which may share its cells with another array; "
            f"give it cells of its own (np.array(...)) to change its storage"
        )


def top_level(func: ast.FunctionDef) -> list[list[ast.stmt]]:
    """The statement lists that run whenever the function runs to its end: its body, and the body of each ``try``
    without handlers there (the exit conversions of an argument wrap the body in one)."""
    out, body = [], func.body
    while True:
        out.append(body)
        tries = [stmt for stmt in body if isinstance(stmt, ast.Try) and not stmt.handlers]
        if len(tries) != 1:
            return out
        body = tries[0].body


def covering_store(nest: ast.For, name: str, shape: Sequence[str]) -> bool:
    """Whether ``nest`` (loops only, down to its statements) stores every element of ``name``: an assignment whose
    every index is a distinct variable of an enclosing loop over ``range(extent)`` of its dimension, and every other
    loop of the nest runs at least once. An empty index loop is over an empty array, which has nothing to store."""
    ranges: dict[str, str] = {}
    stored = [n.id for n in ast.walk(nest) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
    body: list[ast.stmt] = [nest]
    while body and isinstance(body[0], ast.For):
        loop = body[0]
        bounds = range_args(loop.iter)
        if not (
            bounds is not None
            and len(bounds) == 1
            and isinstance(loop.target, ast.Name)
            and stored.count(loop.target.id) == 1
            and not loop.orelse
        ) or any(isinstance(n, (ast.Break, ast.Continue, ast.Return, ast.Raise)) for n in ast.walk(loop)):
            return False
        ranges[loop.target.id] = ast.unparse(bounds[0])
        body = loop.body
    runs = {loop for loop, extent in ranges.items() if extent.isdigit() and int(extent) > 0}
    for stmt in body:
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
            continue
        target = stmt.targets[0]
        if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id == name):
            continue
        names = [e.id if isinstance(e, ast.Name) else None for e in index_elements(target)]
        if (
            len(names) == len(shape)
            and None not in names
            and len(set(names)) == len(names)
            and ranges.keys() <= {*names, *runs}
            and all(ranges.get(n) == extent for n, extent in zip(names, shape, strict=True))  # type: ignore[arg-type]
        ):
            return True
    return False


def fully_written(func: ast.FunctionDef, name: str, shape: Sequence[str]) -> bool:
    """Whether a run of ``func`` provably writes every element of ``name``: a loop nest that runs whenever the
    function does (no return before it) and stores every element (:func:`covering_store`). False whenever
    unprovable."""
    for body in top_level(func):
        for stmt in body:
            if isinstance(stmt, ast.For) and covering_store(stmt, name, shape):
                return True
            if any(isinstance(n, (ast.Return, ast.Raise)) for n in ast.walk(stmt)):
                return False
    return False
