# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every access to an array of a Python function moved to a target buffer through a
:class:`~relayout.passes.py.placement.Placement`, the counterpart of :mod:`relayout.passes.sdfg.rewrite_accesses`:

- an element access ``A[i, j]`` (one scalar index per dimension) reads and writes the target's cell
  (:meth:`~relayout.passes.py.placement.Placement.access`), for every placement; a negative index counts from
  the end, as in numpy: a negative constant is offset by the extent, and where the layout pads or cuts the
  dimension, a negative index of the ``range`` loops around it is taken modulo the extent, and an index the pass
  knows nothing of reads ``np.arange(extent)``, which turns a boolean mask into its positions too;
- any other use of ``A`` (a slice, a whole-array operation, a call) uses the logical view of the target
  (:meth:`~relayout.passes.py.placement.Placement.view`), which numpy reads and writes through; a layout that
  cuts or renumbers a dimension has no such view, and the use is refused by its line. Uses that see more than the
  cells are rewritten first (:mod:`relayout.passes.py.logical_order`);
- ``A.shape`` is the logical shape and ``A.dtype`` the element type;
- an mpi4py buffer of ``A`` is recorded for :func:`~relayout.passes.py.pack_mpi_buffers.pack_mpi_buffers`.

:func:`move_array` adds what an argument needs, as it keeps its array for the caller: the target converted in
at the entry (when the function reads the array, or writes it without provably writing every cell) and
out at the exit (when it may write it), by loops over the logical index space. A local's definition becomes
its conversion into the target. The symbols of the logical shape must be in scope in the function.
"""

import ast
from collections.abc import Callable, Sequence

from relayout.layout import IndexMap, is_int
from relayout.passes.py.common import (
    MPI_BUFFERS,
    MPI_UNPACKED,
    LayoutError,
    OuterScope,
    Uses,
    add_entry,
    add_exit,
    allocation,
    arguments,
    definition,
    element_loops,
    fresh_name,
    fully_written,
    index_elements,
    is_read,
    is_written,
    keyword_role,
    locate,
    named_subscripts,
    names_in,
    parse,
    range_args,
    refuse_view,
    scalar_indices,
    shifts_axes,
    statement,
    where,
)
from relayout.passes.py.logical_order import keep_order
from relayout.passes.py.pack_mpi_buffers import Box, MpiBuffer, pack_mpi_buffers
from relayout.passes.py.placement import Laid, Placement

__all__ = ["Rewriter", "conversion", "move_array", "rewrite_accesses", "transfer"]


class Rewriter(OuterScope):
    """The accesses of ``name`` moved to ``target`` through ``placement``, one statement at a time (an MPI
    buffer records the statement its call is in)."""

    def __init__(
        self,
        name: str,
        target: str,
        placement: Placement,
        shape: Sequence[str],
        buffers: list[MpiBuffer],
        positions: Sequence[str],
        element: str | None = None,
    ) -> None:
        self.name = name
        self.target = target
        self.placement = placement
        self.shape = tuple(shape)
        self.buffers = buffers
        self.current: ast.stmt | None = None
        self.positions = positions  # per dimension, the name its ``np.arange(extent)`` would have
        self.element = element  # the type its MPI buffers move in (None = the target's)
        self.used: set[int] = set()  # the dimensions whose name the rewritten accesses read
        self.lower: dict[str, int] = {}  # a lower bound of each enclosing range loop's variable

    def visit_For(self, node: ast.For) -> ast.AST:
        name = node.target.id if isinstance(node.target, ast.Name) else None
        bound = self.loop_lower(node) if name is not None else None
        stored = name is not None and any(
            isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
            for s in node.body
            for n in ast.walk(s)
        )
        if name is None or bound is None or stored:
            return self.shadowed(node, name)
        outer = self.lower.get(name)
        self.lower[name] = bound
        try:
            return self.generic_visit(node)
        finally:
            if outer is None:
                del self.lower[name]
            else:
                self.lower[name] = outer

    def shadowed(self, node: ast.For, name: str | None) -> ast.AST:
        """``node`` visited with its variable's bound unknown (it rebinds a name whose bound an outer loop gave)."""
        names = {name} if name is not None else {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
        saved = {n: self.lower.pop(n) for n in names if n in self.lower}
        try:
            return self.generic_visit(node)
        finally:
            self.lower.update(saved)

    def loop_lower(self, node: ast.For) -> int | None:
        """A lower bound of ``node``'s variable: the start of a ``range`` that counts up by a constant, one past the
        constant end of one that counts down."""
        bounds = range_args(node.iter)
        if bounds is None:
            return None
        if len(bounds) == 1:
            return 0
        step, stop = ("1" if len(bounds) == 2 else ast.unparse(bounds[2])), ast.unparse(bounds[1])
        if step.isdigit():
            return self.lower_bound(bounds[0])
        return int(stop) + 1 if is_int(step) and is_int(stop) else None

    def lower_bound(self, node: ast.expr) -> int | None:
        """A lower bound of integer expression ``node``, or None when the pass knows none."""
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name):
            return self.lower.get(node.id)
        if not isinstance(node, ast.BinOp):
            return None
        right: int | None = None
        if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
            right = None if isinstance(node.right.value, bool) else node.right.value
        positive = right is not None and right > 0
        if isinstance(node.op, ast.Mod) and positive:
            return 0
        left = self.lower_bound(node.left)
        if left is None:
            return None
        if isinstance(node.op, ast.FloorDiv) and right is not None and right > 0:
            return left // right
        if isinstance(node.op, ast.Sub) and right is not None:
            return left - right
        other = self.lower_bound(node.right)
        if other is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + other
        if isinstance(node.op, ast.Mult) and left >= 0 and other >= 0:
            return left * other
        return None

    def statements(self, body: list[ast.stmt]) -> list[ast.stmt]:
        outer = self.current
        out: list[ast.stmt] = []
        for stmt in body:
            self.current = stmt
            out.append(self.visit(stmt))
        self.current = outer
        return out

    def generic_visit(self, node: ast.AST) -> ast.AST:
        for field, value in ast.iter_fields(node):
            if isinstance(value, list) and value and all(isinstance(v, ast.stmt) for v in value):
                value[:] = self.statements(value)
            elif isinstance(value, list):
                value[:] = [self.visit(v) if isinstance(v, ast.AST) else v for v in value]
            elif isinstance(value, ast.AST):
                vars(node)[field] = self.visit(value)  # an AST field by name
        return node

    def logical_view(self, node: ast.AST) -> ast.expr:
        view = self.placement.view(self.target)
        if view is None:
            raise LayoutError(
                f"{where(node)}: {self.name!r} is laid out by cuts or a shuffle, which numpy cannot view as the "
                f"logical array; index it one element at a time ({self.name}[i, j, ...])"
            )
        return parse(view)

    def index_text(self, element: ast.expr, dim: int, wrap: bool = False) -> str:
        """An index into dimension ``dim`` as source; a negative constant counts from the end, as in numpy. With
        ``wrap`` (no bound of a slice), so does any index the layout of the dimension would misread negative and the
        pass cannot prove non-negative."""
        value = self.visit(element)
        if (
            isinstance(value, ast.UnaryOp)
            and isinstance(value.op, ast.USub)
            and isinstance(value.operand, ast.Constant)
        ):
            return f"({self.shape[dim]}) - {ast.unparse(value.operand)}"
        bound = self.lower_bound(value)
        if wrap and not self.placement.wraps(dim):
            if bound is None:
                self.used.add(dim)
                return f"{self.positions[dim]}[{ast.unparse(value)}]"
            if bound < 0:
                return f"({ast.unparse(value)}) % ({self.shape[dim]})"
        return ast.unparse(value)

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if isinstance(node.value, ast.Name) and node.value.id == self.name:
            indices = scalar_indices(node)
            if indices is not None and len(indices) == len(self.shape):
                index = [self.index_text(element, dim, wrap=True) for dim, element in enumerate(indices)]
                access = parse(self.placement.access(self.target, index))
                assert isinstance(access, ast.Subscript)
                access.ctx = node.ctx
                return access
        return self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        if isinstance(node.value, ast.Name) and node.value.id == self.name:
            if node.attr == "shape":
                return ast.Tuple([parse(extent) for extent in self.shape], ast.Load())
            if node.attr == "dtype":
                return parse(self.placement.dtype(self.target))
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id != self.name:
            return node
        if not isinstance(node.ctx, ast.Load):
            raise LayoutError(f"{where(node)}: {node.id!r} is laid out; the program may not rebind it")
        return self.logical_view(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        method = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if method in MPI_UNPACKED:
            node.func = self.visit(node.func)
            node.args = [self.unpacked(arg, method) for arg in node.args]
            for keyword in node.keywords:
                keyword.value = self.unpacked(keyword.value, method)
            return node
        if method not in MPI_BUFFERS:
            return self.generic_visit(node)
        sends, receives = MPI_BUFFERS[method]
        node.func = self.visit(node.func)
        for k, arg in enumerate(node.args):
            node.args[k] = self.buffer(node, k, arg, k in sends, k in receives, method)
        for keyword in node.keywords:
            send, receive = keyword_role(method, keyword.arg)
            assert keyword.arg is not None or not (send or receive)
            keyword.value = self.buffer(node, keyword.arg or "", keyword.value, send, receive, method)
        return node

    def buffer(
        self, call: ast.Call, slot: int | str, arg: ast.expr, send: bool, receive: bool, method: str
    ) -> ast.expr:
        """``arg`` of an mpi4py call: recorded when it is a buffer of ``name`` (the array, or a box of points and
        plain slices of it, bare or first in a ``[array, count, datatype]`` list), and left for
        :func:`pack_mpi_buffers`; else rewritten like any expression."""
        listed = arg if isinstance(arg, (ast.List, ast.Tuple)) and arg.elts else None
        array = arg if listed is None else listed.elts[0]
        if not (send or receive) or Uses.root(array) != self.name or isinstance(array, ast.Attribute):
            return self.unpacked(arg, method)
        assert self.current is not None
        request = None
        if method == "Irecv":
            stmt = self.current
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)):
                raise LayoutError(f"{where(arg)}: bind the request of an Irecv into {self.name!r} to one name")
            request = stmt.targets[0].id
        box = None if isinstance(array, ast.Name) else self.box(array)
        self.buffers.append(
            MpiBuffer(
                call,
                slot,
                self.current,
                self.target,
                self.placement,
                self.shape,
                box,
                send,
                receive,
                request,
                listed,
                self.element,
            )
        )
        if listed is not None:
            listed.elts = [ast.Constant(None), *(self.visit(element) for element in listed.elts[1:])]
            return listed
        return ast.Constant(None)  # the buffer pack_mpi_buffers puts in its place

    def unpacked(self, arg: ast.expr, method: str) -> ast.expr:
        """``arg`` of an mpi4py call that is not packed, rewritten like any expression. mpi4py takes a Fortran-ordered
        view and sends its cells as they lie, so a view the layout reorders would arrive transposed: it is refused."""
        layout = self.placement.layout()
        view = None if layout is None else layout.view()
        if view is not None and Uses(self.name, len(self.shape)).aliases(arg):
            subscripts = {id(n.value): index_elements(n) for n, _ in named_subscripts(ast.walk(arg))}
            for node in ast.walk(arg):
                if not (isinstance(node, ast.Name) and node.id == self.name):
                    continue
                elements = subscripts.get(id(node), [])
                if any(shifts_axes(element) for element in elements):
                    elements = []
                axes = [a for d, a in enumerate(view[1]) if d >= len(elements) or isinstance(elements[d], ast.Slice)]
                if axes != sorted(axes):
                    raise LayoutError(
                        f"{where(arg)}: {method} takes {ast.unparse(arg)}, and the layout reorders the cells of "
                        f"{self.name!r}; pass {self.name!r} or one subscript of it alone, to one of {sorted(MPI_BUFFERS)}"
                    )
        visited = self.visit(arg)
        assert isinstance(visited, ast.expr)
        return visited

    def box(self, arg: ast.expr) -> Box:
        """The logical box a subscript of the array names: per dimension a point, or ``(begin, end)``."""
        if not (isinstance(arg, ast.Subscript) and isinstance(arg.value, ast.Name)):
            raise LayoutError(f"{where(arg)}: an MPI buffer of {self.name!r} is the array or one subscript of it")
        elements = index_elements(arg)
        if len(elements) > len(self.shape):
            raise LayoutError(f"{where(arg)}: {len(elements)} indices into the rank-{len(self.shape)} {self.name!r}")
        out: list[str | tuple[str, str]] = []
        for dim, extent in enumerate(self.shape):
            element = elements[dim] if dim < len(elements) else ast.Slice()
            if isinstance(element, ast.Slice):
                if element.step is not None:
                    raise LayoutError(f"{where(arg)}: an MPI buffer of {self.name!r} through a step")
                begin = "0" if element.lower is None else self.index_text(element.lower, dim)
                end = extent if element.upper is None else self.index_text(element.upper, dim)
                out.append((begin, end))
            elif shifts_axes(element):
                raise LayoutError(f"{where(arg)}: an MPI buffer of {self.name!r} through an ellipsis or a new axis")
            else:
                out.append(self.index_text(element, dim, wrap=True))
        return tuple(out)


def rewrite_accesses(
    func: ast.FunctionDef,
    name: str,
    target: str,
    placement: Placement,
    shape: Sequence[str],
    pending: list[MpiBuffer] | None = None,
) -> list[ast.stmt]:
    """Every access to ``name`` in ``func`` moved to ``target`` through ``placement``. With ``pending``, an MPI
    buffer is recorded there for :func:`pack_mpi_buffers`; without it, it is packed at once. Returns the statements
    the accesses need run where the array starts."""
    view, layout = placement.view(target), placement.layout()
    axes = None if layout is None else layout.view()
    if view not in (None, target):  # a cut layout has no view: its whole-array uses are refused
        keep_order(func, name, range(len(shape)) if axes is None else axes[1])
    own: list[MpiBuffer] = []
    taken = names_in(func)
    positions = [fresh_name(taken, f"relayout_at_{target}_{dim}_") for dim in range(len(shape))]
    rewriter = Rewriter(name, target, placement, shape, own, positions)
    func.body = rewriter.statements(func.body)
    if pending is None:
        pack_mpi_buffers(func, own)
    else:
        pending.extend(own)
    return [statement(f"{positions[dim]} = np.arange({shape[dim]})") for dim in sorted(rewriter.used)]


def transfer(
    source: str, source_at: Placement, target: str, target_at: Placement, shape: Sequence[str]
) -> list[ast.stmt]:
    """Loops over the logical index space of ``shape`` copying every cell of ``source`` (placed by
    ``source_at``) to the same logical cell of ``target`` (placed by ``target_at``)."""
    params = [f"__r{d}" for d in range(len(shape))]
    body = statement(f"{target_at.access(target, params)} = {source_at.access(source, params)}")
    return element_loops(shape, params, [body])


def conversion(logical: str, laid: str, shape: Sequence[str], placement: Placement, inward: bool) -> list[ast.stmt]:
    """Loops moving ``logical`` (a row-major array of ``shape``) into ``laid`` (placed by ``placement``), or back."""
    logical_at = Laid(IndexMap.identity(shape))
    if inward:
        return transfer(logical, logical_at, laid, placement, shape)
    return transfer(laid, placement, logical, logical_at, shape)


#: The allocation of a local's target, given the expression of its element type.
Allocate = Callable[[str], Sequence[ast.stmt]]


def move_array(
    func: ast.FunctionDef,
    name: str,
    target: str,
    placement: Placement,
    shape: Sequence[str],
    allocate: Allocate | None = None,
    pending: list[MpiBuffer] | None = None,
) -> None:
    """Move ``name``'s accesses to ``target`` through ``placement``. An argument keeps its array for the caller:
    ``allocate`` (the target's allocation, if the target is new) and the conversion in run at the entry, the
    conversion out at the exit. A local's one definition becomes ``allocate`` and its conversion into the target;
    a ``np.zeros`` or ``np.empty`` definition needs no conversion (the target is allocated with zeros)."""
    if name in arguments(func):
        read, written = is_read(func, name), is_written(func, name, len(shape))
        keeps_cells = written and not fully_written(func, name, shape)
        entry = rewrite_accesses(func, name, target, placement, shape, pending)
        entry += allocate(f"{name}.dtype") if allocate is not None else []
        if read or keeps_cells:  # a write in part must not lose the cells the program leaves
            entry += conversion(name, target, shape, placement, inward=True)
        if written:  # the exit wraps the body only: the entry runs before it
            add_exit(func, conversion(name, target, shape, placement, inward=False))
        add_entry(func, entry)
        return
    body, index = definition(func, name)
    stmt = body[index]
    assert isinstance(stmt, ast.Assign)
    refuse_view(stmt, name)
    placeholder = ast.Pass()
    body[index] = placeholder  # the definition is rebuilt below; the rewrite must not see it
    positions = rewrite_accesses(func, name, target, placement, shape, pending)
    alloc = allocation(stmt.value)
    if alloc is not None and alloc.kind in ("zeros", "empty"):
        dtype = "np.float64" if alloc.dtype is None else ast.unparse(alloc.dtype)
        replacement = list(allocate(dtype)) if allocate is not None else []
    else:
        value = f"relayout_value_{name}"
        stmt.targets = [ast.Name(value, ast.Store())]
        made = list(allocate(f"{value}.dtype")) if allocate is not None else []
        replacement = [stmt, *made, *conversion(value, target, shape, placement, inward=True)]
    body, at = locate(func, placeholder)
    body[at : at + 1] = [*positions, *replacement]
