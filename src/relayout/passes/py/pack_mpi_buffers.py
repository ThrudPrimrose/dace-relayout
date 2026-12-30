# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pack the mpi4py buffers of laid-out arrays.

:func:`pack_mpi_buffers` sends each buffer through a contiguous array in logical order. It packs before the call. It
unpacks after a receive, or after the ``Wait`` of an ``Irecv``. So the wire order stays the logical one.

A receive buffer is packed too. ``MPI.IN_PLACE`` sends from it, and some ranks or short messages leave cells as they
were. Where numpy views the box, the view is packed with ``np.ascontiguousarray``. Otherwise loops move the cells.

Laid-out buffers go as they are in one case. One call both sends and receives. Every buffer of it is a whole array
of one layout, with whole logical rows outermost. Every rank runs the same program, so the layouts match end to end.
"""

import ast
from collections.abc import Sequence
from dataclasses import dataclass

from relayout.layout import rows_outermost
from relayout.passes.py.common import (
    MPI_BUFFERS,
    RECV_KEYWORDS,
    SEND_KEYWORDS,
    LayoutError,
    element_loops,
    fresh_name,
    locate,
    names_in,
    parse,
    statement,
    statements,
    where,
)
from relayout.passes.py.placement import Placement

__all__ = ["Box", "MpiBuffer", "pack_mpi_buffers"]

#: A logical box: per dimension a point (an index expression) or a range ``(begin, end)`` (end exclusive).
type Box = tuple[str | tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class MpiBuffer:
    """A buffer of an mpi4py call that waits for :func:`pack_mpi_buffers`.

    ``slot`` is the argument position or keyword. ``target`` holds the array through ``placement``, of logical
    ``shape``. ``box`` None means the whole array. ``element`` None means the element type of the target. It also
    records the direction, the ``Irecv`` request name and the ``[array, count, datatype]`` list.
    """

    call: ast.Call
    slot: int | str
    stmt: ast.stmt
    target: str
    placement: Placement
    shape: tuple[str, ...]
    box: Box | None
    send: bool
    receive: bool
    request: str | None
    listed: ast.List | ast.Tuple | None = None
    element: str | None = None

    def put(self, value: ast.expr) -> None:
        if self.listed is not None:
            self.listed.elts[0] = value
            return
        if isinstance(self.slot, int):
            self.call.args[self.slot] = value
            return
        keyword = next(k for k in self.call.keywords if k.arg == self.slot)
        keyword.value = value

    def whole(self) -> tuple[tuple[str, str], ...]:
        return tuple(("0", extent) for extent in self.shape)

    def ranges(self) -> Box:
        return self.whole() if self.box is None else self.box


def wait_index(body: list[ast.stmt], after: int, request: str) -> int:
    """The index of the statement after ``after`` that waits on ``request``."""
    for k in range(after + 1, len(body)):
        for node in ast.walk(body[k]):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            target = node.func.value
            if node.func.attr in ("Wait", "wait") and isinstance(target, ast.Name) and target.id == request:
                return k
            if node.func.attr in ("Waitall", "waitall") and any(request in names_in(a) for a in node.args):
                return k
    raise LayoutError(f"{where(body[after])}: no Wait for the request {request!r}; its unpack has no place")


def box_subscript(box: Box) -> str:
    return ", ".join(element if isinstance(element, str) else f"{element[0]}:{element[1]}" for element in box)


def packed_moves(buffer: MpiBuffer, packed: str) -> tuple[list[ast.stmt], list[ast.stmt], str]:
    """The statements filling ``packed`` before the call, emptying it after, and its allocation."""
    view = buffer.placement.view(buffer.target)
    if view is not None:
        cells = f"{view}[{box_subscript(buffer.ranges())}]"
        unpack = statements(f"{cells}[...] = {packed}") if buffer.receive else []
        wire = "" if buffer.element is None else f", dtype=np.{buffer.element}"
        return [], unpack, f"np.ascontiguousarray({cells}{wire})"
    ranges = buffer.ranges()
    spans = [element for element in ranges if not isinstance(element, str)]
    params = [f"__j{k}" for k in range(len(spans))]
    index, k = [], 0
    for element in ranges:
        if isinstance(element, str):
            index.append(element)
        else:
            index.append(f"{element[0]} + {params[k]}")
            k += 1
    sizes = [f"({end}) - ({begin})" for begin, end in spans]
    at = f"{packed}[{', '.join(params) if params else '()'}]"
    cell = buffer.placement.access(buffer.target, index)
    pack = element_loops(sizes, params, [statement(f"{at} = {cell}")])
    unpack = element_loops(sizes, params, [statement(f"{cell} = {at}")]) if buffer.receive else []
    shape = ", ".join(sizes) + ("," if len(sizes) == 1 else "")
    return pack, unpack, f"np.empty(({shape}), dtype={buffer.placement.dtype(buffer.target)})"


def packed_transfer(func: ast.FunctionDef, buffer: MpiBuffer) -> None:
    """``buffer`` moved through a contiguous array in logical order: packed before the call, unpacked after it
    (after the ``Wait`` of an ``Irecv``)."""
    body, k = locate(func, buffer.stmt)
    packed = fresh_name(names_in(func), "relayout_packed_")
    pack, unpack, allocate = packed_moves(buffer, packed)
    buffer.put(ast.Name(packed, ast.Load()))
    before = [statement(f"{packed} = {allocate}"), *pack]
    after_at = k if buffer.request is None else wait_index(body, k, buffer.request)
    body[after_at + 1 : after_at + 1] = unpack
    body[k:k] = before


def shared(group: Sequence[MpiBuffer]) -> bool:
    """Whether the buffers of a call go as they are.

    The call sends and receives. All its buffers are whole arrays in one layout with logical rows outermost. A
    padded buffer does not hold the counted cells in a row.
    """
    call = group[0].call
    method = call.func.attr if isinstance(call.func, ast.Attribute) else ""
    sends, receives = MPI_BUFFERS[method]
    slots: set[int | str] = {k for k in (*sends, *receives) if k < len(call.args)}
    slots |= {k.arg for k in call.keywords if k.arg in SEND_KEYWORDS | RECV_KEYWORDS}
    layouts = {b.placement.layout() for b in group}
    (layout,) = layouts if len(layouts) == 1 else (None,)
    return (
        any(b.send for b in group)
        and any(b.receive for b in group)
        and {b.slot for b in group} == slots
        and all(b.box is None and b.listed is None and b.element is None for b in group)
        and layout is not None
        and rows_outermost(layout)
    )


def pack_mpi_buffers(func: ast.FunctionDef, buffers: Sequence[MpiBuffer]) -> None:
    """Put every recorded buffer in its call: the laid-out buffers as they are where :func:`shared`, else through
    :func:`packed_transfer`."""
    by_call: dict[int, list[MpiBuffer]] = {}
    for buffer in buffers:
        by_call.setdefault(id(buffer.call), []).append(buffer)
    for group in by_call.values():
        if shared(group):
            for b in group:
                b.put(parse(b.target))
            continue
        for b in group:
            packed_transfer(func, b)
