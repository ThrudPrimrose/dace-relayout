# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""MPI buffers of laid-out arrays: :func:`pack_mpi_buffers` moves each buffer whose cells are no contiguous
run in logical order through a packed transient in logical order (pack before a send, unpack after a
receive), or keeps it in place where both ends provably share one layout.
"""

import copy
from collections.abc import Sequence
from dataclasses import dataclass

import dace
from dace import nodes, subsets, symbolic
from dace.libraries.comm.nodes import Bcast, Wait, Waitall
from dace.libraries.comm.nodes.node import CommNode
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState

from relayout.layout import IndexMap, rows_outermost
from relayout.passes.sdfg.common import LayoutError, as_expr, as_range, expr, overwrites, simplified
from relayout.passes.sdfg.placement import Laid, Placement, physical_subset, trailing_axes

__all__ = ["MpiBuffer", "mpi_buffer", "pack_mpi_buffers", "packed_transfer"]


def mpi_buffer(edge: MultiConnectorEdge[dace.Memlet]) -> bool:
    """Whether ``edge`` is an MPI library node's buffer (``_buffer``, ``_inbuffer``, ``_out_buffer``, ...)."""
    for node, connector in ((edge.dst, edge.dst_conn), (edge.src, edge.src_conn)):
        if isinstance(node, CommNode):
            return connector is not None and connector.endswith("buffer")
    return False


@dataclass(frozen=True, slots=True)
class MpiBuffer:
    """An MPI node's buffer edge on a laid-out array whose cells are no contiguous run in logical order,
    rewritten to the laid-out buffer and waiting for :func:`pack_mpi_buffers`: the logical box it moves."""

    sdfg: dace.SDFG
    state: SDFGState
    edge: MultiConnectorEdge[dace.Memlet]
    laid: str
    placement: Placement
    logical: subsets.Subset

    def node(self) -> nodes.LibraryNode:
        return self.edge.dst if isinstance(self.edge.dst, CommNode) else self.edge.src


def run_subset(logical: subsets.Subset, layout: IndexMap) -> subsets.Range:
    """The laid-out buffer's range holding the contiguous run of the logical box ``logical``
    (:func:`trailing_axes`): its fixed axes at their positions, the spanned ones whole with their dead cells."""
    spanned = set(trailing_axes(logical, layout) or ())
    fixed = physical_subset(logical, layout).ranges
    return subsets.Range(
        [(0, expr(extent) - 1, 1) if k in spanned else fixed[k] for k, extent in enumerate(layout.extents())]
    )


def pack_mpi_buffers(buffers: Sequence[MpiBuffer]) -> None:
    """Pack each recorded MPI buffer (:func:`packed_transfer`), except where the MPI node both sends and
    receives, every buffer of it is one array layout that keeps whole logical rows outermost
    (:func:`rows_outermost`), and each moves one contiguous run of its buffer (:func:`trailing_axes`): every
    rank runs the program, so the wire carries one layout's cells end to end, rank chunk by rank chunk. A
    send or a receive alone cannot see its partner's layout and is always packed."""
    by_node: dict[int, list[MpiBuffer]] = {}
    for buffer in buffers:
        by_node.setdefault(id(buffer.node()), []).append(buffer)
    for group in by_node.values():
        node, state = group[0].node(), group[0].state
        edges = [e for e in state.all_edges(node) if mpi_buffer(e)]
        layouts = {b.placement.layout if isinstance(b.placement, Laid) else None for b in group}
        both_ways = any(e.dst is node for e in edges) and any(e.src is node for e in edges)
        (layout,) = layouts if len(layouts) == 1 else (None,)
        shared = (
            both_ways
            and len(group) == len(edges)
            and layout is not None
            and rows_outermost(layout)
            and all(trailing_axes(b.logical, layout) is not None for b in group)
        )
        if shared and layout is not None:
            for b in group:  # the whole run of the buffer, dead cells included: both ends hold the same cells
                b.edge.data = dace.Memlet(data=b.laid, subset=run_subset(b.logical, layout))
            continue
        packed: str | None = None
        for b in group:
            packed = packed_transfer(b.sdfg, b.state, b.edge, b.laid, b.placement, b.logical, packed)


def completes(waited: subsets.Subset | None, request: subsets.Subset | None) -> bool | None:
    """Whether a wait on the requests ``waited`` includes ``request``, None when unprovable."""
    inside = True
    for wait, own in zip(as_range(waited).ranges, as_range(request).ranges, strict=True):
        (low, high), (first, last) = ([as_expr(bound) for bound in ends[:2]] for ends in (wait, own))
        if simplified(last - low).is_negative or simplified(high - first).is_negative:
            return False
        inside = inside and bool(simplified(first - low).is_nonnegative and simplified(high - last).is_nonnegative)
    return True if inside else None


def wait_state(sdfg: dace.SDFG, node: nodes.LibraryNode, request: dace.Memlet) -> SDFGState:
    """The state of the one ``Wait`` that completes ``node``, whose request is ``request``. A wait on another
    element of the request array completes another transfer, and two that may both be the one are refused."""
    waits = [
        (state, edge.data.subset, done)
        for state in sdfg.states()
        for wait in state.nodes()
        if isinstance(wait, (Wait, Waitall))
        for edge in state.in_edges(wait)
        if edge.dst_conn == "_request" and edge.data.data == request.data
        if (done := completes(edge.data.subset, request.subset)) is not False
    ]
    if len(waits) != 1 or not waits[0][2]:
        found = [f"{state.label}: {subset}" for state, subset, _ in waits]
        raise LayoutError(f"{node.label!r}: no single Wait completes {request} ({found}); its unpack has no place")
    return waits[0][0]


def packed_transfer(
    sdfg: dace.SDFG,
    state: SDFGState,
    edge: MultiConnectorEdge[dace.Memlet],
    laid: str,
    placement: Placement,
    logical: subsets.Subset,
    shared: str | None = None,
) -> str | None:
    """An MPI buffer of a laid-out array (the logical box ``logical``) moved through a contiguous transient in
    logical order: packed from the laid-out cells before a send, unpacked into them after a receive (after the
    wait of a nonblocking one). A receive that may leave cells (on the root alone, or from no one) is packed
    before it too, so the unpack writes back what they held. The wire order is the logical one, as the program had it before the layout. Where
    the box's cells are a strided box of the buffer in logical order (:func:`copyable`) a copy node moves
    them, else a map over the box. A ``Bcast`` works in place, so both its buffers are one transient: the returned
    name, which the call for its other buffer passes as ``shared``."""
    box = as_range(logical)
    sizes, first = box.size(), box.min_element()
    desc = sdfg.arrays[laid]
    if shared is None:
        packed, _ = sdfg.add_transient(
            f"packed_{laid}",
            sizes,
            desc.dtype,
            desc.storage,
            lifetime=dace.dtypes.AllocationLifetime.SDFG,
            find_new_name=True,
        )
    else:
        packed = shared
    sending = isinstance(edge.dst, nodes.LibraryNode)
    in_place = packed if isinstance(edge.dst if sending else edge.src, Bcast) else None
    params = [f"__j{k}" for k in range(len(sizes))]
    ranges = {p: f"0:{size}" for p, size in zip(params, sizes, strict=True)}
    position = placement.point(
        [f"{low} + {p} * ({step})" for low, p, (_, _, step) in zip(first, params, box.ranges, strict=True)]
    )
    by_copy = copyable(logical, placement)
    laid_memlet = dace.Memlet(data=laid, subset=placement.box(logical) if by_copy else ", ".join(position))
    packed_memlet = dace.Memlet(f"{packed}[{', '.join(params)}]")
    whole = dace.Memlet.from_array(packed, sdfg.arrays[packed])

    def move(
        target: SDFGState, label: str, inward: bool, laid_node: nodes.AccessNode, packed_node: nodes.AccessNode
    ) -> None:
        """The cells from the laid-out buffer into the packed one (``inward``), or back."""
        source, destination = (laid_node, packed_node) if inward else (packed_node, laid_node)
        if by_copy:
            node = CopyLibraryNode(label)
            source_memlet, destination_memlet = (laid_memlet, whole) if inward else (whole, laid_memlet)
            target.add_edge(source, None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, copy.deepcopy(source_memlet))
            target.add_edge(
                node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, destination, None, copy.deepcopy(destination_memlet)
            )
            return
        read, write = (laid_memlet, packed_memlet) if inward else (packed_memlet, laid_memlet)
        target.add_mapped_tasklet(
            label,
            ranges,
            {"__inp": copy.deepcopy(read)},
            "__out = __inp",
            {"__out": copy.deepcopy(write)},
            input_nodes={source.data: source},
            output_nodes={destination.data: destination},
            external_edges=True,
        )

    partial = not sending and not overwrites(state, edge)
    state.remove_edge(edge)
    if sending:
        source = edge.src
        if isinstance(source, nodes.AccessNode):
            source.data = laid
        packed_node = state.add_access(packed)
        move(state, f"pack_{packed}", True, source, packed_node)
        state.add_edge(packed_node, None, edge.dst, edge.dst_conn, whole)
        return in_place
    packed_node = state.add_access(packed)
    state.add_edge(edge.src, edge.src_conn, packed_node, None, whole)
    if partial:
        filled = state.add_access(packed)
        move(state, f"fill_{packed}", True, state.add_access(laid), filled)
        state.add_nedge(filled, edge.src, dace.Memlet())
    request = next((e.data for e in state.out_edges(edge.src) if e.src_conn == "_request"), None)
    if request is not None:
        if state.degree(edge.dst) == 0:
            state.remove_node(edge.dst)
        after = wait_state(sdfg, edge.src, request)
        target = after.parent_graph.add_state_after(after, f"unpack_{packed}")
        move(target, f"unpack_{packed}", False, target.add_access(laid), target.add_access(packed))
        return in_place
    destination = edge.dst
    if isinstance(destination, nodes.AccessNode):
        destination.data = laid
    move(state, f"unpack_{packed}", False, destination, packed_node)
    return in_place


def copyable(logical: subsets.Subset, placement: Placement) -> bool:
    """Whether the laid-out cells of the logical box ``logical`` are a strided box of the buffer in logical
    order (a permuted or padded layout whose varying axes keep their order), so a copy node packs them."""
    if not isinstance(placement, Laid) or placement.layout.view() is None:
        return False
    ranges = as_range(logical).ranges
    dims = [axis.dim for axis in placement.layout.axes if not symbolic.equal_valued(*ranges[axis.dim][:2])]
    return dims == sorted(dims)
