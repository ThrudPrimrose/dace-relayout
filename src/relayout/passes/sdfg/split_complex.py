# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``unzip`` of complex arrays: each complex array stored as two real arrays, its real and its imaginary
part, so a later cast can store each part at any real precision (no complex type exists below complex64)
and BLAS and vector units work on real data.

The tasklets compute in one of two ways. ``ComplexCompute.REAL`` (the default) writes their complex arithmetic as
real arithmetic on the parts (:func:`~relayout.passes.sdfg.complex_arithmetic.lower_complex`), so a precision
pass types each real operation on its own. ``ComplexCompute.COMPLEX`` keeps the complex arithmetic: a read builds
the complex value of the array's type from its parts, a write stores its parts, so a cast of the parts
changes storage only. Every complex array a copy or an MPI exchange connects must be split in the same
call, as both ends of a copy change type together. A copy runs once per part, as does an MPI exchange, a
transpose, a sum reduction and a memory fill. A matrix, batched, matrix-vector or dot product becomes real
ones (:mod:`~relayout.passes.sdfg.complex_gemm`). A nested SDFG is split with the arrays flowing into it.
Every other library node on a split array refuses the split, before anything changes.
"""

import ast
import copy
from collections import OrderedDict
from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any

import dace
from dace import data, nodes
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.reduce import Reduce as SumReduce
from dace.properties import CodeBlock
from dace.sdfg import propagation
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState

from relayout.ops import ComplexCompute
from relayout.passes.sdfg.common import (
    LayoutError,
    as_range,
    control_flow_reads,
    data_name,
    exit_states,
    fully_written,
    is_read,
    is_written,
    remove_path_edge,
)
from relayout.passes.sdfg.complex_arithmetic import COMPLEX_CASTS, IMAGS, REALS, lower_complex, part_name
from relayout.passes.sdfg.complex_gemm import PRODUCT_NODES, product_of, split_gemm
from relayout.passes.sdfg.unzip_array import store_where_assigned

__all__ = ["complex_arrays", "split_complex", "with_copies"]

#: Each complex element type and the real type of its parts.
COMPONENT = {dace.complex128: dace.float64, dace.complex64: dace.float32}

#: MPI library nodes that move elements without reading them: one exchange per part carries the split array.
MOVING_NODES = frozenset(
    {"Alltoall", "Allgather", "Gather", "Scatter", "Bcast", "Send", "Recv", "Isend", "Irecv", "Reduce", "Allreduce"}
)

#: Library nodes that rearrange, fill or sum elements: one per part does it.
PART_WISE_NODES = frozenset({"Transpose", "TensorTranspose", "CopyLibraryNode", "MemsetLibraryNode"})

#: The MPI reductions that act on each part alone.
PART_WISE_REDUCTIONS = frozenset({"MPI_SUM"})


def complex_arrays(sdfg: dace.SDFG) -> list[str]:
    """Every complex container of ``sdfg`` that is no view, in name order."""
    return sorted(
        name for name, desc in sdfg.arrays.items() if desc.dtype in COMPONENT and not isinstance(desc, data.View)
    )


def connected(state: SDFGState, node: nodes.AccessNode, tasklets: bool) -> Iterator[nodes.AccessNode]:
    """The access nodes a copy, a library node or a nested SDFG connects to ``node``, through scopes or not, and with
    ``tasklets`` those a tasklet does."""
    for edge in state.all_edges(node):
        for leaf in state.memlet_tree(edge).leaves() if not edge.data.is_empty() else ():
            path = state.memlet_path(leaf)
            ends: list[nodes.Node] = [path[0].src, path[-1].dst]
            for code in [end for end in ends if isinstance(end, nodes.CodeNode)]:
                if tasklets or not isinstance(code, nodes.Tasklet):
                    ends += [state.memlet_path(e)[0].src for e in state.in_edges(code)]
                    ends += [state.memlet_path(e)[-1].dst for e in state.out_edges(code)]
            yield from (end for end in ends if isinstance(end, nodes.AccessNode))


def with_copies(
    sdfg: dace.SDFG, into: Mapping[str, Sequence[str]], compute: ComplexCompute = ComplexCompute.REAL
) -> dict[str, tuple[str, ...]]:
    """``into`` and every complex transient that has to split with its arrays, directly or through other such
    transients, each into ``<name>_re`` and ``<name>_im``: both ends of a copy, what a library node or a nested SDFG
    takes together, and in real arithmetic every value a tasklet computes on."""
    out = {name: tuple(pair) for name, pair in into.items()}
    queue = list(out)
    while queue:
        name = queue.pop()
        for state in sdfg.states():
            for node in [n for n in state.data_nodes() if n.data == name]:
                for end in connected(state, node, compute is ComplexCompute.REAL):
                    desc = sdfg.arrays[end.data]
                    if end.data in out or not desc.transient or desc.dtype not in COMPONENT:
                        continue
                    if not isinstance(desc, data.View):
                        out[end.data] = (f"{end.data}_re", f"{end.data}_im")
                        queue.append(end.data)
    return out


def split_complex(
    sdfg: dace.SDFG,
    into: Mapping[str, Sequence[str]],
    compute: ComplexCompute = ComplexCompute.REAL,
    passed: Collection[str] = (),
) -> dict[str, tuple[str, str]]:
    """Store each complex array ``name`` of ``into`` as the two real arrays ``into[name]`` (real part,
    imaginary part) of its shape and component precision, the tasklets computing as ``compute`` says
    (see the module). An argument keeps its descriptor and converts into the parts at the start and back
    at the end, unless it is in ``passed``: then the caller passes the two parts in its place. Refused: a
    split array on an interstate edge or in a condition, or copied to or from a complex array not split
    with it. A tasklet that is not Python, takes a range of it, computes on it and an unsplit complex
    value (``ComplexCompute.REAL``) or has arithmetic with no real form. A reduction other than a sum. A library node
    with no split form."""
    parts = {name: (pair[0], pair[-1]) for name, pair in into.items()}
    check(sdfg, into, compute)
    everything = set(complex_arrays(sdfg)) <= set(parts)
    rewrite(sdfg, parts, compute, everything)
    for name, (re, im) in parts.items():
        desc = sdfg.arrays[name]
        if desc.transient:
            sdfg.remove_data(name, validate=False)
        elif name in passed:
            for part in (re, im):
                sdfg.arrays[part].transient = False
            sdfg.arg_names = [a for n in sdfg.arg_names for a in ((re, im) if n == name else (n,))]
            sdfg.remove_data(name, validate=False)
        else:
            written = is_written(sdfg, re) or is_written(sdfg, im)
            # An argument written only in part keeps its other elements, so it is converted in too
            partly = written and not (fully_written(sdfg, re) and fully_written(sdfg, im))
            if partly or is_read(sdfg, re) or is_read(sdfg, im):
                start = sdfg.add_state_before(sdfg.start_block, f"split_in_{name}", is_start_block=True)
                convert(start, name, (re, im), desc, inward=False)
            if written:
                for end in exit_states(sdfg, f"split_out_{name}"):
                    convert(end, name, (re, im), desc, inward=True)
    propagation.propagate_memlets_sdfg(sdfg)
    return parts


def nested_parts(
    state: SDFGState,
    node: nodes.NestedSDFG,
    parts: Mapping[str, Sequence[str]],
    everything: bool,
    compute: ComplexCompute,
) -> dict[str, tuple[str, str]]:
    """The arrays of ``node``'s SDFG to split: those bound to a split array and the transients that split with them
    (:func:`with_copies`), or every complex transient when every array splits."""
    bound = {
        (e.dst_conn if e.dst is node else e.src_conn)
        for e in state.all_edges(node)
        if not e.data.is_empty() and e.data.data in parts
    }
    names = sorted(c for c in bound if c is not None)
    if everything:
        names += [n for n in complex_arrays(node.sdfg) if node.sdfg.arrays[n].transient]
    else:
        names = list(with_copies(node.sdfg, {name: () for name in names}, compute))
    return {name: (f"{name}_re", f"{name}_im") for name in names}


def check(sdfg: dace.SDFG, parts: Mapping[str, Sequence[str]], compute: ComplexCompute) -> None:
    """Refuse the split before anything changes (see :func:`split_complex`)."""
    for name, pair in parts.items():
        if name not in sdfg.arrays or sdfg.arrays[name].dtype not in COMPONENT:
            raise LayoutError(f"split of {name!r}: no complex array of {sdfg.name!r}")
        if len(pair) != 2:
            raise LayoutError(f"split of {name!r} into {list(pair)}: name the real and the imaginary part")
        taken = [p for p in pair if p in sdfg.arrays or p in sdfg.symbols]
        if taken:
            raise LayoutError(f"split of {name!r}: the parts {taken} are names the program has already")
    read = sorted(set(parts) & control_flow_reads(sdfg))
    if read:
        raise LayoutError(f"split of {read}: an interstate edge or a condition reads them")
    everything = set(complex_arrays(sdfg)) <= set(parts)
    for state in sdfg.states():
        for node in state.nodes():
            touched = {e.data.data for e in state.all_edges(node) if e.data.data is not None} & set(parts)
            if isinstance(node, nodes.NestedSDFG):
                inner = nested_parts(state, node, parts, everything, compute)
                if inner:
                    check_nested(state, node, parts, inner, compute)
            if not touched or isinstance(node, (nodes.AccessNode, nodes.EntryNode, nodes.ExitNode)):
                continue
            if isinstance(node, nodes.LibraryNode):
                check_library(state, node, parts)
            elif isinstance(node, nodes.Tasklet):
                check_tasklet(state, node, parts, compute)
        for edge in state.edges():
            if edge.data.is_empty():
                continue
            path = state.memlet_path(edge)
            ends = [e.data for e in (path[0].src, path[-1].dst) if isinstance(e, nodes.AccessNode)]
            split = next((name for name in [edge.data.data, *ends] if name in parts), None)
            if split is None:
                continue
            for end in ends:
                # A product reads a real operand beside a complex one. A copy changes both its ends together
                copies = len(ends) == 2
                if end not in parts and (copies or end == edge.data.data and sdfg.arrays[end].dtype in COMPONENT):
                    if sdfg.arrays[end].dtype in COMPONENT:
                        raise LayoutError(f"split of {split!r}: it is copied to or from complex {end!r}; split both")
                    raise LayoutError(f"split of {split!r}: {end!r} reinterprets it as real")
            if edge.data.wcr is not None and detect_reduction_type(edge.data.wcr) != dace.dtypes.ReductionType.Sum:
                raise LayoutError(f"split of {edge.data.data!r}: the reduction {edge.data.wcr} is no sum")


def check_nested(
    state: SDFGState,
    node: nodes.NestedSDFG,
    parts: Mapping[str, tuple[str, ...]] | Mapping[str, Sequence[str]],
    inner: Mapping[str, tuple[str, str]],
    compute: ComplexCompute,
) -> None:
    for edge in state.all_edges(node):
        conn = edge.dst_conn if edge.dst is node else edge.src_conn
        if conn in inner and not edge.data.is_empty() and edge.data.data not in parts:
            raise LayoutError(f"split: {conn!r} of nested SDFG {node.label!r} also takes {edge.data.data!r}")
    check(node.sdfg, inner, compute)


def check_tasklet(state: SDFGState, node: nodes.Tasklet, parts: Collection[str], compute: ComplexCompute) -> None:
    reads: list[str] = []
    writes: list[str] = []
    for edge in [*state.in_edges(node), *state.out_edges(node)]:
        conn, names = (edge.dst_conn, reads) if edge.dst is node else (edge.src_conn, writes)
        if edge.data.is_empty() or conn is None:
            continue
        name = data_name(edge.data)
        if name in parts:
            names.append(conn)
            if as_range(edge.data.subset).num_elements() != 1:
                raise LayoutError(
                    f"split of {name!r}: tasklet {node.label!r} takes the range {edge.data.subset} "
                    f"on {conn!r}; a part needs a point access"
                )
        elif compute is ComplexCompute.REAL and state.sdfg.arrays[name].dtype in COMPONENT and not only_moves(node):
            raise LayoutError(f"split: tasklet {node.label!r} also takes complex {name!r}; split it with the others")
    if node.language is not dace.Language.Python:
        raise LayoutError(f"split: tasklet {node.label!r} is not Python")
    if compute is ComplexCompute.REAL:
        lower_complex(node.code.as_string, reads, writes)


def only_moves(node: nodes.Tasklet) -> bool:
    """Whether ``node`` stores its inputs or their parts without computing on them, as a conversion does: there is no
    arithmetic to do on parts, so one end may stay complex."""
    if node.language is not dace.Language.Python:
        return False
    plain = (ast.Module, ast.Assign, ast.Name, ast.Attribute, ast.expr_context)
    return all(
        isinstance(n, plain) or isinstance(n, ast.Call) and ast.unparse(n.func) in REALS | IMAGS | COMPLEX_CASTS
        for n in ast.walk(ast.parse(node.code.as_string))
    )


def moves_data(node: nodes.Node) -> bool:
    """Whether ``node`` is an MPI exchange. DaCe's standard Reduce shares its name with the MPI node."""
    return type(node).__name__ in MOVING_NODES and not issubclass(type(node), SumReduce)


def check_library(state: SDFGState, node: Any, parts: Mapping[str, Sequence[str]]) -> None:
    """A library node is split when one node per part does its work, or when it is a product."""
    kind = type(node).__name__
    if kind in PRODUCT_NODES:
        product_of(state, node, {name: (pair[0], pair[-1]) for name, pair in parts.items()})
        return
    moves = moves_data(node)
    if not runs_per_part(node):
        raise LayoutError(
            f"split: library node {node.label!r} ({kind}) computes on complex values and has no split form"
        )
    if moves and any(e.src_conn == "_request" for e in state.out_edges(node)):
        raise LayoutError(
            f"split: MPI node {node.label!r} writes one request, which its two parts cannot share; "
            "use a blocking exchange"
        )
    data_edges = [
        e
        for e in state.all_edges(node)
        if not moves or str(e.dst_conn if e.dst is node else e.src_conn).endswith("buffer")
    ]  # an MPI node's root, peer and tag are not moved
    others = sorted({e.data.data for e in data_edges if e.data.data and e.data.data not in parts})
    if others:
        raise LayoutError(f"split: library node {node.label!r} also moves {others}; split them with it")
    check_part_wise(node, "split")


def runs_per_part(node: nodes.Node) -> bool:
    """Whether one node per part does the work of ``node`` on a complex array, up to :func:`check_part_wise`."""
    return moves_data(node) or type(node).__name__ in PART_WISE_NODES or issubclass(type(node), SumReduce)


def check_part_wise(node: Any, change: str) -> None:
    """Refuse a node of :func:`runs_per_part` whose properties mix the parts."""
    kind = type(node).__name__
    if moves_data(node) and kind in ("Allreduce", "Reduce") and node.op not in PART_WISE_REDUCTIONS:
        raise LayoutError(f"{change}: MPI node {node.label!r} reduces with {node.op}, which mixes the parts")
    if issubclass(type(node), SumReduce) and detect_reduction_type(node.wcr) != dace.dtypes.ReductionType.Sum:
        raise LayoutError(f"{change}: reduction {node.label!r} with {node.wcr} is no sum")
    properties = {p.attr_name: value for p, value in node.properties()}
    if kind == "TensorTranspose" and any(complex(properties[k]).imag != 0 for k in ("alpha", "beta")):
        raise LayoutError(f"{change}: transpose {node.label!r} has a complex alpha or beta")


def rewrite(sdfg: dace.SDFG, parts: Mapping[str, tuple[str, str]], compute: ComplexCompute, everything: bool) -> None:
    """Split the states of ``sdfg`` and of its nested SDFGs, the parts as transients."""
    for name, pair in parts.items():
        desc = sdfg.arrays[name]
        for part in pair:
            piece = copy.deepcopy(desc)
            piece.dtype = COMPONENT[desc.dtype]
            piece.transient = True
            sdfg.add_datadesc(part, piece, find_new_name=False)
    for state in sdfg.states():
        nested: dict[nodes.Node, dict[str, tuple[str, str]]] = {}
        for node in [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]:
            inner = nested_parts(state, node, parts, everything, compute)
            if not inner:
                continue
            bound = [n for n in inner if not node.sdfg.arrays[n].transient]
            rewrite(node.sdfg, inner, compute, everything)
            for name in inner:
                if name in bound:
                    for part in inner[name]:
                        node.sdfg.arrays[part].transient = False
                node.sdfg.remove_data(name, validate=False)
            nested[node] = {name: inner[name] for name in bound}
        split_state(state, parts, compute, nested)


def split_state(
    state: SDFGState,
    parts: Mapping[str, tuple[str, str]],
    compute: ComplexCompute,
    nested: Mapping[nodes.Node, Mapping[str, tuple[str, str]]],
) -> None:
    """Every access node of a split array of ``state`` replaced by one per part, every memlet path through
    it rebuilt once per part, and the tasklets, library nodes and nested SDFG connectors at its ends
    rewritten."""
    old = [n for n in state.data_nodes() if n.data in parts]
    if not old:
        return
    twins: dict[nodes.Node, tuple[nodes.Node, nodes.Node]] = {
        node: (state.add_access(parts[node.data][0]), state.add_access(parts[node.data][1])) for node in old
    }
    libraries = [
        n
        for n in state.nodes()
        if isinstance(n, nodes.LibraryNode) and any(e.data.data in parts for e in state.all_edges(n))
    ]
    replaced = {*old, *libraries}
    ordering = [(e.src, e.dst) for e in state.edges() if e.data.is_empty() and {e.src, e.dst} & replaced]
    entering: dict[nodes.Node, list[nodes.Node]] = {node: list(pair) for node, pair in twins.items()}
    leaving = dict(entering)
    for node in libraries:
        if type(node).__name__ not in PRODUCT_NODES:
            continue
        entering[node], leaving[node] = split_gemm(state, product_of(state, node, parts), parts, twins)
    for node in libraries:
        if type(node).__name__ in PRODUCT_NODES:
            continue
        twins[node] = (node, copy.deepcopy(node))
        state.add_node(twins[node][1])
        for edge in state.in_edges(node):
            if edge.data.data is not None and edge.data.data not in parts:  # an MPI root, peer or tag
                state.add_edge(edge.src, edge.src_conn, twins[node][1], edge.dst_conn, copy.deepcopy(edge.data))
        for k, twin in enumerate(twins[node]):
            part_properties(twin, k)
        entering[node] = leaving[node] = list(twins[node])
    reads: dict[nodes.Tasklet, dict[str, str]] = {}
    writes: dict[nodes.Tasklet, dict[str, str]] = {}
    done: set[MultiConnectorEdge[dace.Memlet]] = set()
    for node in old:
        for edge in list(state.out_edges(node)) + list(state.in_edges(node)):
            if edge in done or edge not in state.edges() or edge.data.is_empty():
                continue
            tree = state.memlet_tree(edge)
            for leaf in list(tree.leaves()):
                rebuild(state, leaf, parts, twins, nested, reads, writes)
            for old_edge in list(tree):
                done.add(old_edge)
                remove_path_edge(state, old_edge)
    for node, connectors in nested.items():
        for conn in connectors:
            node.remove_in_connector(conn)
            node.remove_out_connector(conn)
    for source, target in ordering:
        for before in leaving.get(source, [source]):
            for after in entering.get(target, [target]):
                if before is not after:
                    state.add_nedge(before, after, dace.Memlet())
    if len({n.data for n in old}) < len(old):  # an array is written again after a read of its old values
        for node in old:
            wait_for_both(state, twins[node])
    for tasklet in OrderedDict.fromkeys([*reads, *writes]):
        whole = any(state.sdfg.arrays[e.data.data].dtype in COMPONENT for e in state.all_edges(tasklet) if e.data.data)
        how = ComplexCompute.COMPLEX if whole else compute  # one end stays complex
        split_tasklet(tasklet, reads.get(tasklet, {}), writes.get(tasklet, {}), how)
    for node, pair in twins.items():
        if isinstance(node, nodes.LibraryNode):
            for edge in [e for e in state.all_edges(node) if e.data.is_empty()]:
                if edge in state.edges() and (edge.src in pair and edge.dst in pair):
                    state.remove_edge(edge)
            if moves_data(node):  # every rank posts the parts' messages in one order
                state.add_nedge(pair[0], pair[1], dace.Memlet())
    for node in old:
        state.remove_node(node)
    for node in [
        n for n in state.data_nodes() if state.degree(n) == 0 and n.data in {p for v in parts.values() for p in v}
    ]:
        state.remove_node(node)


def wait_for_both(state: SDFGState, pair: tuple[nodes.Node, nodes.Node]) -> None:
    """Run what reads one part of a value after both parts are written, as it ran after the whole value, where it
    overwrites an array that the other part is still computed from."""
    if not all(state.in_degree(part) for part in pair):
        return
    for part, other in (pair, pair[::-1]):
        before = {e.src.data for e in state.edge_bfs(other, reverse=True) if isinstance(e.src, nodes.AccessNode)}
        for reader in OrderedDict.fromkeys(state.successors(part)):
            after = {e.dst.data for e in state.edge_bfs(reader) if isinstance(e.dst, nodes.AccessNode)}
            if reader is not other and before & after and reader not in {e.dst for e in state.edge_bfs(other)}:
                # an edge into the part orders every reader, and spcl's library nodes take no ordering edge themselves
                follows = other in {e.dst for e in state.edge_bfs(part)}
                state.add_nedge(other, reader if follows else part, dace.Memlet())


def part_properties(node: Any, k: int) -> None:
    """The properties of a library node that hold complex values, for its twin of part ``k``."""
    if type(node).__name__ == "Transpose" and node.dtype in COMPONENT:
        node.dtype = COMPONENT[node.dtype]
    if isinstance(node, SumReduce) and node.identity is not None:  # a real identity starts the imaginary part at 0
        node.identity = node.identity.imag if k else node.identity.real


def rebuild(
    state: SDFGState,
    leaf: MultiConnectorEdge[dace.Memlet],
    parts: Mapping[str, tuple[str, ...]],
    twins: Mapping[nodes.Node, tuple[nodes.Node, nodes.Node]],
    nested: Mapping[nodes.Node, Mapping[str, tuple[str, str]]],
    reads: dict[nodes.Tasklet, dict[str, str]],
    writes: dict[nodes.Tasklet, dict[str, str]],
) -> None:
    """The memlet path of ``leaf`` once per part: split arrays named by their part, access and library
    ends by their twin of that part, a nested SDFG end by the connector of that part, a tasklet end too
    (recorded in ``reads`` or ``writes`` with its complex type)."""
    path = state.memlet_path(leaf)
    whole = state.sdfg.arrays[data_name(leaf.data)].dtype.to_string()
    src, dst = path[0].src, path[-1].dst
    scopes = [e.dst for e in path[:-1]]
    for k in range(2):
        memlet = copy.deepcopy(leaf.data)
        memlet.data = parts[data_name(memlet)][k]
        src_conn, dst_conn = path[0].src_conn, path[-1].dst_conn
        if src in nested and src_conn in nested[src]:
            src_conn = nested[src][src_conn][k]
            src.add_out_connector(src_conn, force=True)  # an array read and written is both connectors
        if dst in nested and dst_conn in nested[dst]:
            dst_conn = nested[dst][dst_conn][k]
            dst.add_in_connector(dst_conn, force=True)
        if isinstance(src, nodes.Tasklet):
            writes.setdefault(src, {})[src_conn] = whole
            src_conn = part_name(src_conn, k)
            src.add_out_connector(src_conn)
        if isinstance(dst, nodes.Tasklet):
            reads.setdefault(dst, {})[dst_conn] = whole
            dst_conn = part_name(dst_conn, k)
            dst.add_in_connector(dst_conn)
        state.add_memlet_path(
            twins[src][k] if src in twins else src,
            *scopes,
            twins[dst][k] if dst in twins else dst,
            src_conn=src_conn,
            dst_conn=dst_conn,
            memlet=memlet,
            propagate=False,  # the state is half rebuilt. `split_complex` propagates once at the end
        )


def split_tasklet(
    tasklet: nodes.Tasklet, reads: Mapping[str, str], writes: Mapping[str, str], compute: ComplexCompute
) -> None:
    """The complex connectors of ``tasklet`` (``reads`` and ``writes``, each with its complex type) replaced
    by one per part, the code computing as ``compute`` says (see the module)."""
    for conn in reads:  # the part connectors were added with their memlets
        tasklet.remove_in_connector(conn)
    for conn in writes:
        tasklet.remove_out_connector(conn)
    code = tasklet.code.as_string
    if compute is ComplexCompute.REAL:
        tasklet.code = CodeBlock(lower_complex(code, list(reads), list(writes)))
        return
    built = [f"{conn} = dace.{whole}({part_name(conn, 0)}, {part_name(conn, 1)})" for conn, whole in reads.items()]
    for conn in writes:
        stores = f"{part_name(conn, 0)} = real({conn})\n{part_name(conn, 1)} = imag({conn})"
        code = store_where_assigned(code, conn, stores)
    tasklet.code = CodeBlock("\n".join([*built, code]))


def convert(state: SDFGState, name: str, pair: tuple[str, ...], desc: data.Data, inward: bool) -> None:
    """A map over ``name``'s shape moving its parts into it (``inward``) or it into its parts."""
    index = [f"__s{k}" for k in range(len(desc.shape))]
    ranges = {i: f"0:{extent}" for i, extent in zip(index, desc.shape, strict=True)}
    point = ", ".join(index)
    # connectors no array may be named after
    whole = {"__v": dace.Memlet(f"{name}[{point}]")}
    split = {"__re": dace.Memlet(f"{pair[0]}[{point}]"), "__im": dace.Memlet(f"{pair[1]}[{point}]")}
    if inward:
        build = f"__v = dace.{desc.dtype.to_string()}(__re, __im)"
        state.add_mapped_tasklet(f"split_out_{name}", ranges, split, build, whole, external_edges=True)
    else:
        state.add_mapped_tasklet(
            f"split_in_{name}", ranges, whole, "__re = real(__v)\n__im = imag(__v)", split, external_edges=True
        )
