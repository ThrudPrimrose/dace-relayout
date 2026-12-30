# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Move every access to an array to a target buffer through a :class:`~relayout.passes.sdfg.placement.Placement`.

This covers memlets, interstate subscripts, views, copies, nested SDFGs and library nodes. :func:`move_array` adds
the conversion maps for arguments. A ``keep_layout`` node keeps the original layout. :func:`isolate` gives it a
transient and :func:`bridge` converts around it.
"""

import ast
import copy
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass
from typing import cast

import dace
import sympy
from dace import data, nodes, subsets, symbolic
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ControlFlowBlock, SDFGState
from dace.sdfg.utils import get_view_edge
from ordered_set import OrderedSet

from relayout.layout import IndexMap
from relayout.passes.sdfg.common import (
    CONVERSION,
    LayoutError,
    SymbolicLike,
    array_desc,
    as_expr,
    as_range,
    exit_states,
    fully_written,
    is_read,
    is_view,
    is_written,
    overwrites,
    rewrite_control_flow,
)
from relayout.passes.sdfg.library_rules import library_rule
from relayout.passes.sdfg.pack_mpi_buffers import MpiBuffer, mpi_buffer, pack_mpi_buffers
from relayout.passes.sdfg.placement import (
    Laid,
    Placement,
)

__all__ = [
    "Kept",
    "bridge",
    "conversion",
    "convert_beside",
    "expand_direct_copies",
    "is_view",
    "isolate",
    "kept_uses",
    "keeps_layout",
    "move_array",
    "nested_uses",
    "restride_view",
    "rewrite_accesses",
    "rewrite_subscripts",
    "transfer",
]


def rewrite_subscripts(text: str, name: str, new_name: str, indices: Callable[[list[str]], Sequence[str]]) -> str:
    """Rename every ``name[...]`` in ``text`` to ``new_name`` with rewritten ``indices``.

    It parses the structure, so a match cannot run past the closing bracket.
    """

    class Replace(ast.NodeTransformer):
        def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
            self.generic_visit(node)
            if not (isinstance(node.value, ast.Name) and node.value.id == name):
                return node
            elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            new = [ast.parse(e, mode="eval").body for e in indices([ast.unparse(e) for e in elements])]
            index = new[0] if len(new) == 1 else ast.Tuple(new, ast.Load())  # DaCe reads ``A[i,]`` as no index
            return ast.Subscript(ast.Name(new_name, ast.Load()), index, node.ctx)

    if name not in text:
        return text
    return ast.unparse(Replace().visit(ast.parse(text)))


def nested_uses(
    sdfg: dace.SDFG, name: str, states: Sequence[SDFGState] | None = None
) -> Iterator[tuple[dace.SDFG, str]]:
    """Each nested SDFG that ``name`` flows into, once, with its inner connector."""
    seen: set[tuple[int, str]] = set()
    for state in sdfg.states() if states is None else states:
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            edges = [(e, e.dst_conn) for e in state.in_edges(node)] + [(e, e.src_conn) for e in state.out_edges(node)]
            for edge, connector in edges:
                if edge.data.data == name and connector is not None and (id(node.sdfg), connector) not in seen:
                    seen.add((id(node.sdfg), connector))
                    yield node.sdfg, connector


def rewrite_accesses(
    sdfg: dace.SDFG,
    name: str,
    target: str,
    placement: Placement,
    states: Sequence[SDFGState] | None = None,
    pending: list[MpiBuffer] | None = None,
    rank: int | None = None,
    keep: Collection[str] = (),
) -> None:
    """Move every access to ``name`` to ``target`` through ``placement``.

    ``target`` must already exist in ``sdfg``. ``states`` limits the rewrite to those states. A nested SDFG that
    receives ``name`` receives the whole target and is rewritten too. ``rank`` is the logical rank of ``name``, by
    default that of its descriptor. ``pending`` records non-contiguous MPI buffers for :func:`pack_mpi_buffers`,
    else they are packed at once. ``keep`` nodes are not rewritten.
    """
    target_desc = array_desc(sdfg, target)
    rank = len(sdfg.arrays[name].shape) if rank is None else rank
    for inner_sdfg, inner in list(nested_uses(sdfg, name, states)):
        inner_desc = inner_sdfg.arrays[inner]
        if len(inner_desc.shape) != rank:
            raise LayoutError(
                f"nested SDFG {inner_sdfg.label!r} receives {name!r} as {inner!r} of rank {len(inner_desc.shape)}, "
                f"a slice of the rank-{rank} array; pass it whole (prepare widens nested inputs)"
            )
        inner_shape = [str(s) for s in inner_desc.shape]
        kept = isolate(inner_sdfg, inner, array_desc(inner_sdfg, inner), keep)
        for state in inner_sdfg.states():  # while the descriptor still has the logical shape
            expand_direct_copies(state, inner)
        inner_target = copy.deepcopy(target_desc)
        inner_target.transient = False
        inner_target.set_shape(
            inside(inner_sdfg, target_desc.shape),
            strides=inside(inner_sdfg, target_desc.strides),
            total_size=inside(inner_sdfg, [target_desc.total_size])[0],
        )
        inner_sdfg.arrays[inner] = inner_target
        nested_placement = placement.nested(inner_shape)
        rewrite_accesses(inner_sdfg, inner, inner, nested_placement, pending=pending, rank=rank, keep=keep)
        bridge(kept, inner, inner_shape, nested_placement)
    rewrite_accesses_in(sdfg, name, target, placement, states, pending)


def inside(inner_sdfg: dace.SDFG, values: Sequence[SymbolicLike]) -> list[sympy.Expr]:
    """``values`` of the SDFG around the nested ``inner_sdfg`` in the symbols of ``inner_sdfg``. A symbol its mapping
    does not pass yet is added to it."""
    node, outer = inner_sdfg.parent_nsdfg_node, inner_sdfg.parent_sdfg
    expressions = [as_expr(value) for value in values]
    names: dict[sympy.Basic, sympy.Basic] = {}
    for symbol in sorted(OrderedSet(s for value in expressions for s in value.free_symbols), key=str):
        name = str(symbol)
        passed = next((inner for inner, value in node.symbol_mapping.items() if str(value) == name), None)
        if passed is None:
            if name not in outer.symbols:
                raise LayoutError(
                    f"nested SDFG {inner_sdfg.label!r} cannot take {name!r}, no symbol of {outer.label!r}"
                )
            passed = inner_sdfg.find_new_symbol(name)
            inner_sdfg.add_symbol(passed, outer.symbols[name])
            node.symbol_mapping[passed] = symbol
        if passed != name:
            names[symbol] = symbolic.pystr_to_symbolic(passed)
    return [as_expr(value.xreplace(names)) for value in expressions]


def rewrite_accesses_in(
    sdfg: dace.SDFG,
    name: str,
    target: str,
    placement: Placement,
    states: Sequence[SDFGState] | None = None,
    pending: list[MpiBuffer] | None = None,
) -> None:
    """:func:`rewrite_accesses` within ``sdfg`` itself (its nested SDFGs done)."""
    target_desc = array_desc(sdfg, target)
    own: list[MpiBuffer] = [] if pending is None else pending
    for state in sdfg.states() if states is None else states:
        expand_direct_copies(state, name)
        for copy_node in [n for n in state.nodes() if isinstance(n, CopyLibraryNode)]:
            if any(e.data.data == name for e in state.all_edges(copy_node)):
                expand_copy(state, copy_node)
        renamed = [n for n in state.data_nodes() if n.data == name]
        for node in renamed:
            node.data = target
        for edge in state.edges():
            memlet = edge.data
            if memlet.is_empty():
                continue
            subset = memlet.subset
            assert subset is not None, "a non-empty memlet has a subset"
            packs = memlet.data == name and mpi_buffer(edge) and not placement.in_order(subset, target_desc)
            if memlet.data == name:
                if packs:
                    own.append(MpiBuffer(sdfg, state, edge, target, placement, copy.deepcopy(subset)))
                view = next((n for n in (edge.src, edge.dst) if is_view(sdfg, n)), None)
                if view is not None:
                    restride_view(sdfg, view.data, subset, placement, target_desc)
                old = None if name == target else array_desc(sdfg, name)
                check_tasklet_range(state, edge, old, target_desc, placement)
                memlet.data = target
                nested = any(isinstance(n, nodes.NestedSDFG) for n in (edge.src, edge.dst))
                memlet.subset = subsets.Range.from_array(target_desc) if nested else placement.box(memlet.subset)
                library_rule(state, edge, placement)
            elif edge.src in renamed or edge.dst in renamed:
                view = next((n for n in (edge.src, edge.dst) if is_view(sdfg, n)), None)
                if view is not None:
                    restride_view(sdfg, view.data, subset_of(memlet, name), placement, target_desc)
                if memlet.other_subset is not None:
                    memlet.other_subset = placement.box(memlet.other_subset)
    if pending is None:
        pack_mpi_buffers(own)
    if states is None:
        rewrite_control_flow(sdfg, lambda text: rewrite_subscripts(text, name, target, placement.point))


def check_tasklet_range(
    state: SDFGState,
    edge: MultiConnectorEdge[dace.Memlet],
    old: data.Array | None,
    target: data.Array,
    placement: Placement,
) -> None:
    """Refuse a tasklet whose range indices change meaning in ``target``.

    Python code indexes the spanned dimensions in order. C++ code applies strides itself, so they must match ``old``
    or be contiguous.
    """
    tasklet = next((n for n in (edge.src, edge.dst) if isinstance(n, nodes.Tasklet)), None)
    ranges = as_range(edge.data.subset).ranges
    varying = [d for d, (begin, end, _) in enumerate(ranges) if not symbolic.equal_valued(begin, end)]
    if tasklet is None or not varying:
        return
    point = placement.point([f"__d{d}" for d in range(len(ranges))])
    axes = [k for k, position in enumerate(point) if position in {f"__d{d}" for d in varying}]
    box = placement.box(edge.data.subset).ranges
    kept = [(point[k], box[k][0], box[k][2]) for k in axes] == [(f"__d{d}", *ranges[d][::2]) for d in varying]
    if tasklet.language is not dace.Language.Python:
        strides = old is not None and [target.strides[k] for k in axes] == [old.strides[d] for d in varying]
        trailing = varying == list(range(varying[0], len(ranges)))
        kept = kept and strides or trailing and placement.in_order(edge.data.subset, target)
    if not kept:
        raise LayoutError(
            f"{state.label}: tasklet {tasklet.label!r} indexes the range {edge.data} in its own code, in the order "
            "the array had; give it point accesses"
        )


def subset_of(memlet: dace.Memlet, name: str) -> subsets.Subset:
    """The box of ``name`` that the view-binding edge takes."""
    subset = memlet.subset if memlet.data == name else memlet.other_subset
    if subset is None:
        raise LayoutError(f"the view edge {memlet} names no subset of {name!r}")
    return subset


def restride_view(
    sdfg: dace.SDFG, view: str, subset: subsets.Subset | None, placement: Placement, target: data.Array
) -> None:
    """A view of the box ``subset`` reads the target with the target's strides: each view dimension is a
    varying dimension of the box, in order. A cut or a shuffle has no such strides."""
    ranges = as_range(subset).ranges
    varying = [d for d, (begin, end, _) in enumerate(ranges) if not symbolic.equal_valued(begin, end)]
    desc = sdfg.arrays[view]
    if not isinstance(desc, data.Array):
        raise LayoutError(f"{view!r} is a {type(desc).__name__}, which has no strides")
    if len(desc.shape) != len(varying):
        raise LayoutError(
            f"{view!r} reshapes its slice ({len(varying)} varying dimensions, view rank {len(desc.shape)})"
        )
    strides = placement.view_strides(varying, target)
    if strides is None:
        raise LayoutError(f"{view!r} views a slice of an array laid out by cuts or a shuffle; copy the slice instead")
    desc.strides = tuple(cast("sympy.Expr", stride) * ranges[d][2] for stride, d in zip(strides, varying, strict=True))
    restride_users(sdfg, view)


def restride_users(sdfg: dace.SDFG, view: str) -> None:
    """Restride what reads ``view`` through its strides: views of it and nested SDFG arrays."""
    for inner_sdfg, inner in nested_uses(sdfg, view):
        inner_desc, outer = inner_sdfg.arrays[inner], sdfg.arrays[view]
        if isinstance(inner_desc, data.Array) and isinstance(outer, data.Array):
            if len(inner_desc.shape) != len(outer.shape):
                raise LayoutError(
                    f"nested SDFG {inner_sdfg.label!r} receives view {view!r} as {inner!r} of another rank; pass it whole"
                )
            inner_desc.strides = tuple(inside(inner_sdfg, outer.strides))
            restride_users(inner_sdfg, inner)
    for state in sdfg.states():
        for node in [n for n in state.data_nodes() if is_view(sdfg, n)]:
            edge = get_view_edge(state, node)
            if edge is None or node.data == view:
                continue
            other = edge.src if edge.dst is node else edge.dst
            if access_name(other) == view:
                viewed = sdfg.arrays[view]
                assert isinstance(viewed, data.Array), "a restrided view is an array view"
                logical = IndexMap.identity([str(extent) for extent in viewed.shape])
                restride_view(sdfg, node.data, subset_of(edge.data, view), Laid(logical), viewed)


def access_name(node: nodes.Node) -> str | None:
    return node.data if isinstance(node, nodes.AccessNode) else None


def expand_direct_copies(state: SDFGState, name: str, other_ok: Callable[[str], bool] = bool) -> None:
    """Turn each direct copy between ``name`` and an ``other_ok`` container into a map of point copies.

    Such a memlet places the side without a subset by position, so it cannot follow a layout. View edges are no
    copies.
    """
    for edge in list(state.edges()):
        into_scope = isinstance(edge.src, nodes.EntryNode) and isinstance(edge.dst, nodes.AccessNode)
        from_access = isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode | nodes.ExitNode)
        if not (into_scope or from_access) or edge.data.is_empty():  # the innermost edge of a copy
            continue
        path = state.memlet_path(edge)
        source, target = path[0].src, path[-1].dst
        if not (isinstance(source, nodes.AccessNode) and isinstance(target, nodes.AccessNode)):
            continue
        if name not in (source.data, target.data) or not other_ok(target.data if source.data == name else source.data):
            continue
        views = [n for n in (source, target) if is_view(state.sdfg, n)]
        if any(get_view_edge(state, view) in path for view in views):
            continue
        memlet = edge.data
        boxes = [memlet.get_src_subset(edge, state), memlet.get_dst_subset(edge, state)]
        for k, end in enumerate((source, target)):
            if boxes[k] is None:  # as DaCe places it: the whole array unless the volumes differ, else the same indices
                other = as_range(boxes[1 - k])
                whole = subsets.Range.from_array(state.sdfg.arrays[end.data])
                differ = (
                    symbolic.equal(sympy.sympify(other.num_elements()), sympy.sympify(whole.num_elements())) is False
                )
                boxes[k] = other if differ else whole
        read = dace.Memlet(data=source.data, subset=copy.deepcopy(boxes[0]))
        write = dace.Memlet(data=target.data, subset=copy.deepcopy(boxes[1]), wcr=memlet.wcr)
        node = CopyLibraryNode(f"copy_{source.data}_{target.data}")
        state.add_node(node)
        into, out = CopyLibraryNode.INPUT_CONNECTOR_NAME, CopyLibraryNode.OUTPUT_CONNECTOR_NAME
        scopes = [e.dst for e in path[:-1]]
        # propagate=False: scopes are unknown while a path is half there. The passes propagate once at the end
        if scopes and isinstance(scopes[0], nodes.ExitNode):  # out of a scope: the copy sits inside it
            state.add_edge(source, None, node, into, read)
            state.add_memlet_path(node, *scopes, target, src_conn=out, memlet=write, propagate=False)
        else:
            state.add_memlet_path(source, *scopes, node, dst_conn=into, memlet=read, propagate=False)
            state.add_edge(node, out, target, None, write)
        state.remove_memlet_path(edge, remove_orphans=False)  # the new path is in place. A shared edge stays
        expand_copy(state, node)


def expand_copy(state: SDFGState, node: CopyLibraryNode) -> None:
    """Turn a copy into a map of point copies, so each side follows its own layout.

    The varying dimensions pair in order. A ``wcr`` on the target stays.
    """
    source = next(e for e in state.in_edges(node) if e.dst_conn == CopyLibraryNode.INPUT_CONNECTOR_NAME)
    target = next(e for e in state.out_edges(node) if e.src_conn == CopyLibraryNode.OUTPUT_CONNECTOR_NAME)
    boxes = [as_range(e.data.subset) for e in (source, target)]
    varying = [[d for d, (b, e, _) in enumerate(box.ranges) if not symbolic.equal_valued(b, e)] for box in boxes]
    sizes = [[box.size()[d] for d in dims] for box, dims in zip(boxes, varying, strict=True)]
    if len(sizes[0]) != len(sizes[1]) or not all(symbolic.equal_valued(a, b) for a, b in zip(*sizes, strict=True)):
        raise LayoutError(
            f"{state.label}: copy {node.label!r} reshapes {boxes[0]} into {boxes[1]}; lay out a plain copy"
        )
    params = [f"__c{k}" for k in range(len(sizes[0]))]

    def point(box: subsets.Range, dims: list[int]) -> str:
        index = [str(begin) for begin, _, _ in box.ranges]
        for param, dim in zip(params, dims, strict=True):
            index[dim] = f"{index[dim]} + {param} * ({box.ranges[dim][2]})"
        return ", ".join(index)

    src, dst = source.data.data, target.data.data
    if not (src and dst):
        raise LayoutError(f"{state.label}: copy {node.label!r} names no data on one side")
    inside = dace.Memlet(f"{src}[{point(boxes[0], varying[0])}]")
    outside = dace.Memlet(f"{dst}[{point(boxes[1], varying[1])}]", wcr=target.data.wcr)
    tasklet = state.add_tasklet(f"{node.label}_point", {"__inp"}, {"__out"}, "__out = __inp")
    if params:
        entry, exit_ = state.add_map(
            f"{node.label}_points", {p: f"0:{size}" for p, size in zip(params, sizes[0], strict=True)}
        )
        state.add_memlet_path(source.src, entry, tasklet, src_conn=source.src_conn, dst_conn="__inp", memlet=inside)
        state.add_memlet_path(tasklet, exit_, target.dst, src_conn="__out", dst_conn=target.dst_conn, memlet=outside)
    else:
        state.add_edge(source.src, source.src_conn, tasklet, "__inp", inside)
        state.add_edge(tasklet, "__out", target.dst, target.dst_conn, outside)
    state.remove_node(node)


def transfer(
    state: SDFGState,
    label: str,
    source: str,
    source_at: Placement,
    target: str,
    target_at: Placement,
    shape: Sequence[str],
) -> None:
    """A map that copies every logical cell of ``shape`` from ``source`` to ``target``."""
    params = [f"__r{d}" for d in range(len(shape))]
    ranges = {p: f"0:{extent}" for p, extent in zip(params, shape, strict=True)} or {"__r": "0:1"}

    def at(name: str, placement: Placement) -> dace.Memlet:
        return dace.Memlet(f"{name}[{', '.join(placement.point(params)) or '0'}]")  # DaCe stores 0-d data as [1]

    state.add_mapped_tasklet(
        label,
        ranges,
        {"__inp": at(source, source_at)},
        "__out = __inp",
        {"__out": at(target, target_at)},
        external_edges=True,
    )


def conversion(
    state: SDFGState, logical: str, laid: str, shape: Sequence[str], placement: Placement, inward: bool
) -> None:
    """A map that moves ``logical`` into ``laid``, or back."""
    logical_at = Laid(IndexMap.identity(shape))
    if inward:
        transfer(state, f"{CONVERSION}in_{logical}", logical, logical_at, laid, placement, shape)
    else:
        transfer(state, f"{CONVERSION}out_{logical}", laid, placement, logical, logical_at, shape)


def convert_beside(
    block: ControlFlowBlock,
    label: str,
    logical: str,
    laid: str,
    shape: Sequence[str],
    placement: Placement,
    inward: bool,
    before: bool,
) -> None:
    """A new state before or after ``block`` that runs :func:`conversion`."""
    region = block.parent_graph
    if before:
        state = region.add_state_before(block, label, block is region.start_block)
    else:
        state = region.add_state_after(block, label)
    conversion(state, logical, laid, shape, placement, inward)


def keeps_layout(node: nodes.Node, keep: Collection[str]) -> bool:
    """Whether ``node`` is a nested SDFG or library node named in ``keep``."""
    if isinstance(node, nodes.NestedSDFG):
        return node.sdfg.name in keep
    return isinstance(node, nodes.LibraryNode) and node.label in keep


@dataclass
class Kept:
    """One ``keep_layout`` node, its state and its transient in the original layout."""

    state: SDFGState
    node: nodes.Node
    transient: str
    reads: bool
    writes: bool


def kept_uses(sdfg: dace.SDFG, names: Collection[str], keep: Collection[str]) -> list[str]:
    """The ``keep`` nodes an array of ``names`` reaches, directly or through nested SDFGs."""
    found = OrderedSet[str]([])
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, (nodes.NestedSDFG, nodes.LibraryNode)):
                continue
            edges = [(e, e.dst_conn) for e in state.in_edges(node)] + [(e, e.src_conn) for e in state.out_edges(node)]
            inner = {conn for edge, conn in edges if edge.data.data in names and conn is not None}
            if not inner:
                continue
            if keeps_layout(node, keep):
                found.add(node.sdfg.name if isinstance(node, nodes.NestedSDFG) else node.label)
            elif isinstance(node, nodes.NestedSDFG):
                found.update(kept_uses(node.sdfg, inner, keep))
    return list(found)


def isolate(sdfg: dace.SDFG, name: str, original: data.Array, keep: Collection[str]) -> list[Kept]:
    """Give each ``keep`` node that touches ``name`` a transient of the ``original`` descriptor.

    The node must connect through an access node that nothing else in the state uses, because the conversions run in
    states around it.
    """
    out: list[Kept] = []
    whole = subsets.Range.from_array(original)
    for state in sdfg.states():
        for node in [n for n in state.nodes() if keeps_layout(n, keep)]:
            ins = [e for e in state.in_edges(node) if e.data.data == name]
            outs = [e for e in state.out_edges(node) if e.data.data == name]
            if not ins and not outs:
                continue
            where = f"{state.label}: {node.label!r} keeps its layout and touches {name!r}"
            if state.entry_node(node) is not None:
                raise LayoutError(f"{where} inside a map scope")
            for edge in ins:
                if not (isinstance(edge.src, nodes.AccessNode) and state.in_degree(edge.src) == 0):
                    raise LayoutError(f"{where} through an access node something else writes in the state")
            for edge in outs:
                if not (isinstance(edge.dst, nodes.AccessNode) and state.out_degree(edge.dst) == 0):
                    raise LayoutError(f"{where} through an access node something else reads in the state")
            # a partial write converts in first too, or the conversion back would clobber the cells it leaves
            partial = any(e.data.subset != whole or not overwrites(state, e) for e in outs)
            desc = copy.deepcopy(original)
            desc.transient = True
            kept = sdfg.add_datadesc(f"kept_{name}", desc, find_new_name=True)
            for edge in ins:
                memlet = copy.deepcopy(edge.data)
                memlet.data = kept
                state.remove_edge(edge)
                state.add_edge(state.add_access(kept), None, node, edge.dst_conn, memlet)
                if state.degree(edge.src) == 0:
                    state.remove_node(edge.src)
            for edge in outs:
                memlet = copy.deepcopy(edge.data)
                memlet.data = kept
                state.remove_edge(edge)
                state.add_edge(node, edge.src_conn, state.add_access(kept), None, memlet)
                if state.degree(edge.dst) == 0:
                    state.remove_node(edge.dst)
            out.append(Kept(state, node, kept, bool(ins) or partial, bool(outs)))
    return out


def bridge(kept: Sequence[Kept], target: str, shape: Sequence[str], placement: Placement) -> None:
    """Convert ``target`` into each kept transient before its state, and back after it on a write."""
    for item in kept:
        label = f"relayout_keep_{item.transient}"
        if item.reads:
            convert_beside(item.state, label, item.transient, target, shape, placement, inward=False, before=True)
        if item.writes:
            convert_beside(item.state, label, item.transient, target, shape, placement, inward=True, before=False)


def move_array(
    sdfg: dace.SDFG,
    name: str,
    target: str,
    placement: Placement,
    pending: list[MpiBuffer] | None = None,
    convert: bool = True,
    rank: int | None = None,
    keep: Collection[str] = (),
    original: data.Array | None = None,
) -> None:
    """Move the accesses of ``name`` to ``target`` through ``placement``.

    An argument converts in at the start when it is read or partly written, so untouched cells survive. It converts
    out at the end when written. A transient is removed. With ``convert`` False and ``target == name``, the caller
    passes it laid out. ``keep`` nodes keep the ``original`` descriptor, so pass it when ``name`` already holds the
    target. ``rank`` is as in :func:`rewrite_accesses`.
    """
    desc = sdfg.arrays[name]
    shape = [str(extent) for extent in desc.shape]
    read, written = is_read(sdfg, name), is_written(sdfg, name)
    keeps_cells = written and not fully_written(sdfg, name)
    source = desc if original is None else original
    if not isinstance(source, data.Array):
        raise LayoutError(f"{name!r} is no array")
    kept = isolate(sdfg, name, source, keep)
    rewrite_accesses(sdfg, name, target, placement, pending=pending, rank=rank, keep=keep)
    bridge(kept, target, [str(extent) for extent in source.shape], placement)
    if not convert:
        return
    if desc.transient:
        if name != target:
            sdfg.remove_data(name, validate=False)
        return
    if read or keeps_cells:
        convert_beside(sdfg.start_block, f"relayout_in_{name}", name, target, shape, placement, True, True)
    if written:
        for state in exit_states(sdfg, f"relayout_out_{name}"):
            conversion(state, name, target, shape, placement, inward=False)
