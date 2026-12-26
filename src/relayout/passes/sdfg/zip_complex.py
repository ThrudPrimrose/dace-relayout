# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``zip_complex``: a real and an imaginary part array stored as one complex array again, the inverse of
:func:`~relayout.passes.sdfg.split_complex.split_complex`.

In each state the access nodes of a pair become one complex access node, taken in topological order (the
``k``-th node of each part is one node). A memlet path of the real part and one of the imaginary part that
reach the same end through the same scopes with the same subset become one path: a tasklet reads the
complex value and takes its parts (``x__re = real(x)``), or builds it from the parts it computed
(``x = dace.complex128(x__re, x__im)``); a copy between two pairs copies the complex array once; the two
exchanges of an MPI node pair become one. The four real matrix products and the combining map of a split
complex product become one complex ``MatMul``. Each tasklet's real arithmetic is then recognized as
complex where it is the real form of a complex operation
(:func:`~relayout.passes.sdfg.complex_arithmetic.raise_complex`).
"""

import ast
import copy
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import dace
from dace import nodes
from dace.properties import CodeBlock
from dace.sdfg import propagation
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.sdfg.utils import dfs_topological_sort
from dace.transformation.dataflow.tasklet_fusion import TaskletFusion

from relayout.passes.sdfg.common import LayoutError, copy_through_tasklets, data_name, remove_path_edge
from relayout.passes.sdfg.complex_arithmetic import raise_complex
from relayout.passes.sdfg.complex_gemm import PRODUCT_NODES, merge_gemms, mergeable_products
from relayout.passes.sdfg.split_complex import moves_data

__all__ = ["zip_complex"]

#: The complex type of each real part type.
WHOLE = {dace.float64: dace.complex128, dace.float32: dace.complex64}

#: A path's end the zip joins on: a node and, for a tasklet, the connector's stem.
End = tuple[nodes.Node, str | None]


def zip_complex(sdfg: dace.SDFG, into: Mapping[str, Sequence[str]]) -> list[str]:
    """Store the real arrays ``into[name]`` (real part, imaginary part) as the complex array ``name`` (see the
    module). A ``name`` that exists already is the argument a split converted into the parts: its conversion
    states go and the program works on it again. Refused: parts of different element types or shapes, or of
    no complex type (fp16); an argument part; a part on an interstate edge or in a nested SDFG; a tasklet
    writing one part of an element without the other; a path of one part with no twin of the other."""
    pairs = {name: tuple(pair) for name, pair in into.items()}
    check(sdfg, pairs)
    for name, (re, _) in pairs.items():
        if name in sdfg.arrays:
            for state in [s for s in sdfg.states() if s.label in (f"split_in_{name}", f"split_out_{name}")]:
                remove_conversion(sdfg, state)
        else:
            whole = copy.deepcopy(sdfg.arrays[re])
            whole.dtype = WHOLE[whole.dtype]
            sdfg.add_datadesc(name, whole, find_new_name=False)
    by_part = {part: (name, k) for name, pair in pairs.items() for k, part in enumerate(pair)}
    for state in sdfg.states():
        merge_gemms(state, by_part)
        copies_as_tasklets(state, by_part)
        gather_part_writers(state, by_part)
        zip_state(state, by_part)
    for name, pair in pairs.items():
        for part in pair:
            sdfg.remove_data(part, validate=False)
    propagation.propagate_memlets_sdfg(sdfg)
    return list(pairs)


def check(sdfg: dace.SDFG, pairs: Mapping[str, tuple[str, ...]]) -> None:
    for name, pair in pairs.items():
        if len(pair) != 2 or any(p not in sdfg.arrays for p in pair):
            raise LayoutError(f"zip of {name!r}: name its existing real and imaginary part, not {list(pair)}")
        re, im = (sdfg.arrays[p] for p in pair)
        if re.dtype != im.dtype or re.dtype not in WHOLE:
            raise LayoutError(f"zip of {name!r}: its parts are {re.dtype} and {im.dtype}; both float64 or both float32")
        if [str(s) for s in re.shape] != [str(s) for s in im.shape]:
            raise LayoutError(f"zip of {name!r}: its parts have the shapes {re.shape} and {im.shape}")
        if not (re.transient and im.transient):
            raise LayoutError(f"zip of {name!r}: a part is an argument, whose interface a zip would change")
        if name in sdfg.arrays and sdfg.arrays[name].dtype != WHOLE[re.dtype]:
            raise LayoutError(f"zip of {name!r}: an array of that name is {sdfg.arrays[name].dtype}")
        conversions = (f"split_in_{name}", f"split_out_{name}")
        if any(n.data == name for state in sdfg.states() if state.label not in conversions for n in state.data_nodes()):
            raise LayoutError(f"zip of {name!r}: the program uses an array of that name beside the parts")
    named = {p for pair in pairs.values() for p in pair}
    for edge in sdfg.all_interstate_edges():
        read = sorted(named & {str(s) for s in edge.data.read_symbols()})
        if read:
            raise LayoutError(f"zip of {read}: an interstate edge reads them")
    by_part = {part: (name, k) for name, pair in pairs.items() for k, part in enumerate(pair)}
    for state in sdfg.states():
        merged = {node for group in mergeable_products(state, by_part) for node in group.products.values()}
        for node in state.nodes():
            if type(node).__name__ in PRODUCT_NODES and node not in merged:
                if {e.data.data for e in state.all_edges(node)} & named:
                    raise LayoutError(f"zip: {node.label!r} is a real product on a part, no part of a complex one")
            if isinstance(node, nodes.NestedSDFG) and {e.data.data for e in state.all_edges(node)} & named:
                raise LayoutError(f"zip: parts flow into nested SDFG {node.label!r}; inline it")


def remove_conversion(sdfg: dace.SDFG, state: SDFGState) -> None:
    """Drop a conversion state of a split argument, joining its neighbours."""
    region = state.parent_graph
    ins, outs = region.in_edges(state), region.out_edges(state)
    if len(ins) > 1 or len(outs) > 1 or any(e.data.assignments or not e.data.is_unconditional() for e in ins + outs):
        raise LayoutError(f"zip: conversion state {state.label!r} is no plain step of its region")
    if ins and outs:
        region.add_edge(ins[0].src, outs[0].dst, copy.deepcopy(outs[0].data))
    was_start = region.start_block is state
    region.remove_node(state)
    if was_start and outs:
        region.start_block = region.node_id(outs[0].dst)


def copies_as_tasklets(state: SDFGState, by_part: Mapping[str, tuple[str, int]]) -> None:
    """Each copy between a part and a container that is no part goes through a tasklet, which reads or
    writes the part of the complex value once the pair is joined."""
    for part in by_part:
        copy_through_tasklets(state, part, lambda memlet: True, lambda other: other not in by_part)


def gather_part_writers(state: SDFGState, by_part: Mapping[str, tuple[str, int]]) -> None:
    """The tasklets computing one element's parts gathered into one, so its complex value is built in one place:
    a tasklet feeding a part writer through a scalar fused into it (DaCe's ``TaskletFusion``), then the writers
    of the real and the imaginary part of one element in one scope merged."""
    sdfg = state.sdfg
    fused = True
    while fused:
        fused = False
        for writer in part_writers(state, by_part):
            for edge in state.in_edges(writer):
                source = edge.src
                feeders = state.in_edges(source) if isinstance(source, nodes.AccessNode) else []
                if len(feeders) != 1 or not isinstance(feeders[0].src, nodes.Tasklet):
                    continue
                if TaskletFusion.can_be_applied_to(sdfg, t1=feeders[0].src, data=source, t2=writer):
                    TaskletFusion.apply_to(sdfg, t1=feeders[0].src, data=source, t2=writer)
                    fused = True
                    break
            if fused:
                break
    groups: dict[tuple[object, ...], dict[int, nodes.Tasklet]] = {}
    for writer in part_writers(state, by_part):
        for edge in state.out_edges(writer):
            leaf = state.memlet_path(edge)[-1]
            if leaf.data.data in by_part:
                name, k = by_part[data_name(leaf.data)]
                key = (state.entry_node(writer), name, str(edge.data.subset))
                groups.setdefault(key, {})[k] = writer
    for found in groups.values():
        if len(found) == 2 and found[0] is not found[1]:
            merge_tasklets(state, found[0], found[1])


def part_writers(state: SDFGState, by_part: Mapping[str, tuple[str, int]]) -> list[nodes.Tasklet]:
    return [
        n
        for n in state.nodes()
        if isinstance(n, nodes.Tasklet)
        and n.language is dace.Language.Python
        and any(state.memlet_path(e)[-1].data.data in by_part for e in state.out_edges(n))
    ]


def merge_tasklets(state: SDFGState, keep: nodes.Tasklet, other: nodes.Tasklet) -> None:
    """``other`` (independent of ``keep``, in its scope) merged into ``keep``: its connectors renamed where they
    clash, its edges moved, its code appended."""
    if (
        state.entry_node(keep) is not state.entry_node(other)
        or keep in set(state.bfs_nodes(other))
        or other in set(state.bfs_nodes(keep))
    ):
        raise LayoutError(
            f"zip: tasklets {keep.label!r} and {other.label!r} write one element's parts but depend on each other"
        )
    taken = set(keep.in_connectors) | set(keep.out_connectors)
    renames: dict[str, str] = {}
    for conn in [*other.in_connectors, *other.out_connectors]:
        name = conn
        while name in taken:
            name = f"{name}_b"
        renames[conn] = name
        taken.add(name)

    class Rename(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            return ast.Name(renames.get(node.id, node.id), node.ctx)

    code = ast.unparse(Rename().visit(ast.parse(other.code.as_string)))
    for edge in list(state.in_edges(other)):
        keep.add_in_connector(renames[edge.dst_conn])
        state.add_edge(edge.src, edge.src_conn, keep, renames[edge.dst_conn], edge.data)
    for edge in list(state.out_edges(other)):
        keep.add_out_connector(renames[edge.src_conn])
        state.add_edge(keep, renames[edge.src_conn], edge.dst, edge.dst_conn, edge.data)
    state.remove_node(other)
    keep.code = CodeBlock(f"{keep.code.as_string}\n{code}")


def zip_state(state: SDFGState, by_part: Mapping[str, tuple[str, int]]) -> None:
    """The pairs' access nodes of ``state`` joined into complex ones and their paths into one (see the module)."""
    order = list(dfs_topological_sort(state))
    groups: dict[str, list[list[nodes.AccessNode]]] = {}
    for node in order:
        if isinstance(node, nodes.AccessNode) and node.data in by_part:
            name, k = by_part[node.data]
            groups.setdefault(name, [[], []])[k].append(node)
    if not groups:
        return
    joined: dict[nodes.Node, nodes.Node] = {}
    for name, (re_nodes, im_nodes) in groups.items():
        for k in range(max(len(re_nodes), len(im_nodes))):
            whole = state.add_access(name)
            for node in re_nodes[k : k + 1] + im_nodes[k : k + 1]:
                joined[node] = whole
    twins = twin_exchanges(state, by_part)
    joined.update(twins)
    leaves: OrderedDict[tuple[object, ...], dict[int, MultiConnectorEdge[dace.Memlet]]] = OrderedDict()
    old_edges = []
    for node in [n for n in joined if isinstance(n, nodes.AccessNode)]:
        for edge in list(state.out_edges(node)) + list(state.in_edges(node)):
            if edge.data.is_empty():
                ordering(state, edge, joined)
                continue
            tree = state.memlet_tree(edge)
            for leaf in tree.leaves():
                key, k = leaf_key(state, leaf, by_part, joined)
                found = leaves.setdefault(key, {})
                if k in found and found[k] is not leaf:
                    raise LayoutError(f"zip: {leaf.data} meets another path of the same part at one end")
                found[k] = leaf
            old_edges.extend(tree)
    for edge in [e for node in twins for e in state.all_edges(node)]:
        if edge.data.is_empty() and edge in state.edges():
            ordering(state, edge, joined)  # the exchanges keep their order, which every rank has to share
    reads: dict[nodes.Tasklet, dict[str, dict[int, str]]] = {}
    writes: dict[nodes.Tasklet, dict[str, dict[int, str]]] = {}
    for key, found in leaves.items():
        rebuild(state, found, by_part, joined, reads, writes)
    for edge in OrderedDict.fromkeys(old_edges):
        if edge in state.edges():
            remove_path_edge(state, edge)
    for node in OrderedDict.fromkeys(joined):
        if node not in joined.values() and node in state.nodes():
            controls = [e.src for e in state.in_edges(node)]  # the root or peer of a twin exchange
            state.remove_node(node)
            state.remove_nodes_from([n for n in OrderedDict.fromkeys(controls) if state.degree(n) == 0])
    for tasklet in OrderedDict.fromkeys([*reads, *writes]):
        zip_tasklet(state, tasklet, reads.get(tasklet, {}), writes.get(tasklet, {}))


def ordering(state: SDFGState, edge: MultiConnectorEdge[dace.Memlet], joined: Mapping[nodes.Node, nodes.Node]) -> None:
    """An empty memlet (an ordering edge) of a part access node kept on the node it joins into."""
    src, dst = joined.get(edge.src, edge.src), joined.get(edge.dst, edge.dst)
    if src is not dst and not any(e.data.is_empty() for e in state.edges_between(src, dst)):
        state.add_edge(
            src,
            edge.src_conn if src is edge.src else None,
            dst,
            edge.dst_conn if dst is edge.dst else None,
            dace.Memlet(),
        )
    state.remove_edge(edge)


def twin_exchanges(state: SDFGState, by_part: Mapping[str, tuple[str, int]]) -> dict[nodes.Node, nodes.Node]:
    """Each MPI node moving imaginary parts mapped to its twin moving the real parts (same type, label and
    connectors, the same arrays' other parts), so their paths join at the twin."""
    real: dict[tuple[object, ...], nodes.Node] = {}
    imaginary: dict[tuple[object, ...], nodes.Node] = {}
    for node in state.nodes():
        if not isinstance(node, nodes.LibraryNode) or not moves_data(node):
            continue
        ends = {
            (str(e.src_conn if e.src is node else e.dst_conn), e.data.data, str(e.data.subset))
            for e in state.all_edges(node)
            if e.data.data
        }
        moved = {(conn, array) for conn, array, _ in ends if conn.endswith("buffer")}
        if not moved or any(array not in by_part for _, array in moved):
            continue
        control = frozenset(end for end in ends if not end[0].endswith("buffer"))  # a root, a peer, a tag
        ks = {by_part[array][1] for _, array in moved}
        if len(ks) != 1:
            raise LayoutError(f"zip: MPI node {node.label!r} moves real and imaginary parts at once")
        key = (type(node).__name__, node.label, frozenset((conn, by_part[array][0]) for conn, array in moved), control)
        found = real if ks.pop() == 0 else imaginary
        if key in found:
            raise LayoutError(f"zip: {node.label!r} exchanges the same part twice in one state; its twin is ambiguous")
        found[key] = node
    if set(real) != set(imaginary):
        raise LayoutError("zip: an MPI exchange of one part has no twin exchanging the other")
    return {imaginary[key]: real[key] for key in real} | {real[key]: real[key] for key in real}


def end_of(node: nodes.Node, conn: str | None, joined: Mapping[nodes.Node, nodes.Node]) -> End:
    if node in joined:
        return joined[node], None
    if isinstance(node, nodes.Tasklet):
        return node, None  # the parts of one element meet at a tasklet through connectors of any names
    return node, conn


def leaf_key(
    state: SDFGState,
    leaf: MultiConnectorEdge[dace.Memlet],
    by_part: Mapping[str, tuple[str, int]],
    joined: Mapping[nodes.Node, nodes.Node],
) -> tuple[tuple[object, ...], int]:
    """What a leaf's path joins on (its ends, scopes and subsets with the parts named by their complex
    array) and which part it carries."""
    path = state.memlet_path(leaf)
    if leaf.data.data in by_part:
        name, k = by_part[data_name(leaf.data)]
    else:  # a merged complex product's memlet, at the real part's access node
        part = next(
            e.data for e in (path[0].src, path[-1].dst) if isinstance(e, nodes.AccessNode) and e.data in by_part
        )
        name, k = by_part[part]
    other = leaf.data.other_subset
    key = (
        end_of(path[0].src, path[0].src_conn, joined),
        tuple(e.dst for e in path[:-1]),
        end_of(path[-1].dst, path[-1].dst_conn, joined),
        by_part[data_name(leaf.data)][0] if leaf.data.data in by_part else leaf.data.data,
        str(leaf.data.subset),
        str(other) if other is not None else None,
        str(leaf.data.wcr),
    )
    return key, k


def rebuild(
    state: SDFGState,
    found: Mapping[int, MultiConnectorEdge[dace.Memlet]],
    by_part: Mapping[str, tuple[str, int]],
    joined: Mapping[nodes.Node, nodes.Node],
    reads: dict[nodes.Tasklet, dict[str, dict[int, str]]],
    writes: dict[nodes.Tasklet, dict[str, dict[int, str]]],
) -> None:
    """One path of the complex array in place of the part paths ``found`` (by part)."""
    leaf = next(iter(found.values()))
    path = state.memlet_path(leaf)
    src, dst = path[0].src, path[-1].dst
    for end in (src, dst):
        if isinstance(end, nodes.AccessNode) and end not in joined:
            raise LayoutError(f"zip: {leaf.data} copies a part to or from {end.data!r}, which is no part of a pair")
    if isinstance(src, nodes.Tasklet) and set(found) != {0, 1}:
        raise LayoutError(f"zip: tasklet {src.label!r} writes one part of {leaf.data}; it needs both")
    memlet = copy.deepcopy(leaf.data)
    if memlet.data in by_part:
        memlet.data = by_part[data_name(memlet)][0]
    src_conn, dst_conn = path[0].src_conn, path[-1].dst_conn
    if isinstance(src, nodes.Tasklet):
        part_conns = {k: state.memlet_path(e)[0].src_conn for k, e in found.items()}
        stem = complex_connector(src, part_conns)
        writes.setdefault(src, {})[stem] = part_conns
        src.add_out_connector(stem)
        src_conn = stem
    if isinstance(dst, nodes.Tasklet):
        part_conns = {k: state.memlet_path(e)[-1].dst_conn for k, e in found.items()}
        stem = complex_connector(dst, part_conns)
        reads.setdefault(dst, {})[stem] = part_conns
        dst.add_in_connector(stem)
        dst_conn = stem
    state.add_memlet_path(
        joined.get(src, src),
        *[e.dst for e in path[:-1]],
        joined.get(dst, dst),
        src_conn=src_conn,
        dst_conn=dst_conn,
        memlet=memlet,
        propagate=False,
    )


def complex_connector(tasklet: nodes.Tasklet, part_conns: Mapping[int, str]) -> str:
    """The connector of the complex value whose parts ``tasklet`` takes through ``part_conns``: their common
    stem (``x`` of ``x__re`` and ``x__im``), else a new name."""
    stems = {conn.removesuffix("__re").removesuffix("__im") for conn in part_conns.values()}
    stem = stems.pop() if len(stems) == 1 else ""
    name = stem or "_".join(part_conns[k] for k in sorted(part_conns))
    taken = set(tasklet.in_connectors) | set(tasklet.out_connectors)
    while name in taken or name in part_conns.values():
        name = f"{name}_z"
    return name


def zip_tasklet(
    state: SDFGState,
    tasklet: nodes.Tasklet,
    reads: Mapping[str, Mapping[int, str]],
    writes: Mapping[str, Mapping[int, str]],
) -> None:
    """The part connectors of ``tasklet`` replaced by complex ones (``reads`` and ``writes``: complex
    connector -> part -> part connector): the parts read from the complex value, the value built from the
    parts written, and the result recognized as complex arithmetic where it is."""
    if tasklet.language is not dace.Language.Python:
        raise LayoutError(f"zip: tasklet {tasklet.label!r} is not Python")
    built = []
    for conn, part_conns in writes.items():
        whole = connector_type(state, tasklet, conn, output=True)
        built.append(f"{conn} = dace.{whole}({part_conns[0]}, {part_conns[1]})")
        for part_conn in part_conns.values():
            tasklet.remove_out_connector(part_conn)
    taken = []
    for conn, part_conns in reads.items():
        for k, part_conn in part_conns.items():
            taken.append(f"{part_conn} = {('real', 'imag')[k]}({conn})")
            tasklet.remove_in_connector(part_conn)
    code = "\n".join([*taken, tasklet.code.as_string, *built])
    real_outputs = [c for c in tasklet.out_connectors if c not in writes]
    tasklet.code = CodeBlock(raise_complex(code, real_outputs))


def connector_type(state: SDFGState, tasklet: nodes.Tasklet, conn: str, output: bool) -> str:
    edges = state.out_edges_by_connector(tasklet, conn) if output else state.in_edges_by_connector(tasklet, conn)
    edge = next(iter(edges))
    return str(state.sdfg.arrays[data_name(edge.data)].dtype.to_string())
