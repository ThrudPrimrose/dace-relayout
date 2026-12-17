# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``unzip`` of complex arrays: each complex array stored as two real arrays, its real and its imaginary
part, so a later cast can store each part at any real precision (no complex type exists below complex64).

The tasklets compute in one of two ways. ``compute="real"`` (the default) writes their complex arithmetic as
real arithmetic on the parts (:func:`~relayout.passes.sdfg.complex_arithmetic.lower_complex`), so a precision
pass types each real operation on its own. ``compute="complex"`` keeps the complex arithmetic: a read builds
the complex value of the array's type from its parts, a write stores its parts, so a cast of the parts
changes storage only. Every complex array a copy or an MPI exchange connects must be split in the same
call, as both ends of a copy change type together; a copy runs once per part, an MPI exchange once per part, and
a complex matrix product becomes four real ones (:mod:`~relayout.passes.sdfg.complex_gemm`).
"""

import copy
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import dace
from dace import data, nodes
from dace.frontend.operations import detect_reduction_type
from dace.libraries.comm.nodes.allreduce import Allreduce
from dace.libraries.comm.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg import propagation
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState

from relayout.passes.sdfg.common import LayoutError, data_name, is_read, is_written, remove_path_edge
from relayout.passes.sdfg.complex_arithmetic import lower_complex, part_name
from relayout.passes.sdfg.complex_gemm import is_complex_gemm, split_gemm

__all__ = ["complex_arrays", "split_complex", "with_copies"]

#: How split tasklets compute: real arithmetic on the parts, or complex arithmetic on values built from them.
COMPUTE = ("real", "complex")

#: Each complex element type and the real type of its parts.
COMPONENT = {dace.complex128: dace.float64, dace.complex64: dace.float32}

#: MPI library nodes that move elements without reading them: one exchange per part carries the split array.
MOVING_NODES = frozenset(
    {"Alltoall", "Allgather", "Gather", "Scatter", "Bcast", "Send", "Recv", "Isend", "Irecv", "Reduce", "Allreduce"}
)

#: The MPI reductions that act on each part alone.
PART_WISE_REDUCTIONS = frozenset({"MPI_SUM"})


def complex_arrays(sdfg: dace.SDFG) -> list[str]:
    """Every complex container of ``sdfg`` that is no view, in name order."""
    return sorted(
        name for name, desc in sdfg.arrays.items() if desc.dtype in COMPONENT and not isinstance(desc, data.View)
    )


def with_copies(sdfg: dace.SDFG, into: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """``into`` and every complex transient a copy connects to its arrays (directly or through other such
    transients), each into ``<name>_re`` and ``<name>_im``: both ends of a copy split together."""
    out = {name: tuple(pair) for name, pair in into.items()}
    queue = list(out)
    while queue:
        name = queue.pop()
        for state in sdfg.states():
            for node in [n for n in state.data_nodes() if n.data == name]:
                for edge in state.all_edges(node):
                    for end in (edge.src, edge.dst):
                        if not isinstance(end, nodes.AccessNode) or end.data in out:
                            continue
                        desc = sdfg.arrays[end.data]
                        if desc.transient and desc.dtype in COMPONENT and not isinstance(desc, data.View):
                            out[end.data] = (f"{end.data}_re", f"{end.data}_im")
                            queue.append(end.data)
    return out


def split_complex(
    sdfg: dace.SDFG, into: Mapping[str, Sequence[str]], compute: str = "real"
) -> dict[str, tuple[str, str]]:
    """Store each complex array ``name`` of ``into`` as the two real arrays ``into[name]`` (real part,
    imaginary part) of its shape and component precision, the tasklets computing as ``compute`` says
    (see the module). An argument keeps its descriptor and converts
    into the parts at the start and back at the end. Refused: a split array in a nested SDFG, on an
    interstate edge, or copied to or from a complex array not split with it; a tasklet that is not Python or
    takes a range of it; a reduction other than a sum; a library node other than an MPI exchange or a
    matrix product."""
    if compute not in COMPUTE:
        raise LayoutError(f"split computes {compute!r}; choose one of {list(COMPUTE)}")
    parts = {name: tuple(pair) for name, pair in into.items()}
    check(sdfg, parts)
    for name, (re, im) in parts.items():
        desc = sdfg.arrays[name]
        for part in (re, im):
            piece = copy.deepcopy(desc)
            piece.dtype = COMPONENT[desc.dtype]
            piece.transient = True
            sdfg.add_datadesc(part, piece, find_new_name=False)
    for state in sdfg.states():
        split_state(state, parts, compute)
    for name, (re, im) in parts.items():
        desc = sdfg.arrays[name]
        if desc.transient:
            sdfg.remove_data(name, validate=False)
            continue
        if is_read(sdfg, re) or is_read(sdfg, im):
            start = sdfg.add_state_before(sdfg.start_block, f"split_in_{name}")
            convert(start, name, (re, im), desc, inward=False)
        if is_written(sdfg, re) or is_written(sdfg, im):
            sinks = [b for b in sdfg.nodes() if sdfg.out_degree(b) == 0]
            end = sdfg.add_state_after(sinks[0], f"split_out_{name}")
            convert(end, name, (re, im), desc, inward=True)
    propagation.propagate_memlets_sdfg(sdfg)
    return {name: (re, im) for name, (re, im) in parts.items()}


def check(sdfg: dace.SDFG, parts: Mapping[str, tuple[str, ...]]) -> None:
    """Refuse the split before anything changes (see :func:`split_complex`)."""
    for name, pair in parts.items():
        if name not in sdfg.arrays or sdfg.arrays[name].dtype not in COMPONENT:
            raise LayoutError(f"split of {name!r}: no complex array of {sdfg.name!r}")
        if len(pair) != 2:
            raise LayoutError(f"split of {name!r} into {list(pair)}: name the real and the imaginary part")
        taken = [p for p in pair if p in sdfg.arrays]
        if taken:
            raise LayoutError(f"split of {name!r}: {taken} name existing arrays")
    for edge in sdfg.all_interstate_edges():
        read = sorted(set(parts) & {str(s) for s in edge.data.read_symbols()})
        if read:
            raise LayoutError(f"split of {read}: an interstate edge reads them")
    for state in sdfg.states():
        for node in state.nodes():
            touched = {e.data.data for e in state.all_edges(node) if e.data.data is not None} & set(parts)
            if not touched or isinstance(node, (nodes.AccessNode, nodes.EntryNode, nodes.ExitNode)):
                continue
            if isinstance(node, nodes.NestedSDFG):
                raise LayoutError(f"split of {sorted(touched)}: they flow into nested SDFG {node.label!r}; inline it")
            if isinstance(node, nodes.LibraryNode):
                check_library(state, node, parts)
            elif isinstance(node, nodes.Tasklet) and node.language is not dace.Language.Python:
                raise LayoutError(f"split of {sorted(touched)}: tasklet {node.label!r} is not Python")
        for edge in state.edges():
            ends = [e.data for e in (edge.src, edge.dst) if isinstance(e, nodes.AccessNode)]
            split = next((name for name in [edge.data.data, *ends] if name in parts), None)
            if split is None:
                continue
            for end in ends:
                if end not in parts:
                    if sdfg.arrays[end].dtype in COMPONENT:
                        raise LayoutError(f"split of {split!r}: it is copied to or from complex {end!r}; split both")
                    raise LayoutError(f"split of {split!r}: {end!r} reinterprets it as real")
            if edge.data.wcr is not None and detect_reduction_type(edge.data.wcr) != dace.dtypes.ReductionType.Sum:
                raise LayoutError(f"split of {edge.data.data!r}: the reduction {edge.data.wcr} is no sum")
            for end, conn in ((edge.src, edge.src_conn), (edge.dst, edge.dst_conn)):
                if isinstance(end, nodes.Tasklet) and edge.data.volume != 1:
                    raise LayoutError(
                        f"split of {edge.data.data!r}: tasklet {end.label!r} takes the range {edge.data.subset} "
                        f"on {conn!r}; a part needs a point access"
                    )


def check_library(state: SDFGState, node: nodes.LibraryNode, parts: Mapping[str, tuple[str, ...]]) -> None:
    """A library node is split when it is an MPI exchange whose every data edge is a split array."""
    kind = type(node).__name__
    if is_complex_gemm(node):
        others = sorted({data_name(e.data) for e in state.all_edges(node) if not e.data.is_empty()} - set(parts))
        if others:
            raise LayoutError(f"split: matrix product {node.label!r} also reads or writes {others}; split them with it")
        return
    if kind not in MOVING_NODES:
        raise LayoutError(f"split: library node {node.label!r} ({kind}) computes on complex values; expand it first")
    others = sorted({e.data.data for e in state.all_edges(node) if e.data.data and e.data.data not in parts})
    if others:
        raise LayoutError(f"split: MPI node {node.label!r} also moves {others}; split them with it")
    if isinstance(node, (Allreduce, Reduce)) and node.op not in PART_WISE_REDUCTIONS:
        raise LayoutError(f"split: MPI node {node.label!r} reduces with {node.op}, which mixes the parts")


def split_state(state: SDFGState, parts: Mapping[str, tuple[str, ...]], compute: str) -> None:
    """Every access node of a split array of ``state`` replaced by one per part, every memlet path through
    it rebuilt once per part, and the tasklets and MPI nodes at its ends rewritten (:func:`split_tasklet`)."""
    old = [n for n in state.data_nodes() if n.data in parts]
    if not old:
        return
    twins: dict[nodes.Node, tuple[nodes.Node, nodes.Node]] = {
        node: (state.add_access(parts[node.data][0]), state.add_access(parts[node.data][1])) for node in old
    }
    for node in [n for n in state.nodes() if is_complex_gemm(n)]:
        if any(e.data.data in parts for e in state.all_edges(node)):
            split_gemm(state, node, parts, twins)
    for node in [n for n in state.nodes() if isinstance(n, nodes.LibraryNode)]:
        if any(e.data.data in parts for e in state.all_edges(node)):
            twins[node] = (node, copy.deepcopy(node))
            state.add_node(twins[node][1])
    reads: dict[nodes.Tasklet, dict[str, str]] = {}
    writes: dict[nodes.Tasklet, dict[str, str]] = {}
    done: set[MultiConnectorEdge[dace.Memlet]] = set()
    for node in old:
        for edge in list(state.out_edges(node)) + list(state.in_edges(node)):
            if edge in done or edge not in state.edges():
                continue
            tree = state.memlet_tree(edge)
            for leaf in list(tree.leaves()):
                rebuild(state, leaf, parts, twins, reads, writes)
            for old_edge in list(tree):
                done.add(old_edge)
                remove_path_edge(state, old_edge)
    for library, (_, twin) in twins.items():
        if isinstance(library, nodes.LibraryNode):
            for edge in [e for e in state.all_edges(library) if e.data.is_empty()]:
                rewire_twin(state, edge, library, twin)
    for tasklet in OrderedDict.fromkeys([*reads, *writes]):
        split_tasklet(tasklet, reads.get(tasklet, {}), writes.get(tasklet, {}), compute)
    for node in old:
        state.remove_node(node)


def rebuild(
    state: SDFGState,
    leaf: MultiConnectorEdge[dace.Memlet],
    parts: Mapping[str, tuple[str, ...]],
    twins: Mapping[nodes.Node, tuple[nodes.Node, nodes.Node]],
    reads: dict[nodes.Tasklet, dict[str, str]],
    writes: dict[nodes.Tasklet, dict[str, str]],
) -> None:
    """The memlet path of ``leaf`` once per part: split arrays named by their part, access and library
    ends by their twin of that part, a tasklet end by the connector of that part (recorded in ``reads``
    or ``writes`` with its complex type)."""
    path = state.memlet_path(leaf)
    whole = state.sdfg.arrays[leaf.data.data].dtype.to_string()
    src, dst = path[0].src, path[-1].dst
    scopes = [e.dst for e in path[:-1]]
    for k in range(2):
        memlet = copy.deepcopy(leaf.data)
        memlet.data = parts[data_name(memlet)][k]
        src_conn, dst_conn = path[0].src_conn, path[-1].dst_conn
        if isinstance(src, nodes.Tasklet):
            writes.setdefault(src, {})[src_conn] = whole
            src_conn = part_connector(src_conn, k)
            src.add_out_connector(src_conn)
        if isinstance(dst, nodes.Tasklet):
            reads.setdefault(dst, {})[dst_conn] = whole
            dst_conn = part_connector(dst_conn, k)
            dst.add_in_connector(dst_conn)
        state.add_memlet_path(
            twins[src][k] if src in twins else src,
            *scopes,
            twins[dst][k] if dst in twins else dst,
            src_conn=src_conn,
            dst_conn=dst_conn,
            memlet=memlet,
            propagate=False,  # the state is half rebuilt; split_complex propagates once at the end
        )


def rewire_twin(state: SDFGState, edge: MultiConnectorEdge[dace.Memlet], library: nodes.Node, twin: nodes.Node) -> None:
    """An edge of an MPI node that carries no split array (an empty ordering edge) given to its twin too."""
    if edge.src is library:
        state.add_edge(twin, edge.src_conn, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
    else:
        state.add_edge(edge.src, edge.src_conn, twin, edge.dst_conn, copy.deepcopy(edge.data))


def part_connector(conn: str, k: int) -> str:
    return part_name(conn, k)


def split_tasklet(tasklet: nodes.Tasklet, reads: Mapping[str, str], writes: Mapping[str, str], compute: str) -> None:
    """The complex connectors of ``tasklet`` (``reads`` and ``writes``, each with its complex type) replaced
    by one per part, the code computing as ``compute`` says (see the module)."""
    for conn in reads:  # the part connectors were added with their memlets
        tasklet.remove_in_connector(conn)
    for conn in writes:
        tasklet.remove_out_connector(conn)
    code = tasklet.code.as_string
    if compute == "real":
        tasklet.code = CodeBlock(lower_complex(code, list(reads), list(writes)))
        return
    built = [
        f"{conn} = dace.{whole}({part_connector(conn, 0)}, {part_connector(conn, 1)})" for conn, whole in reads.items()
    ]
    stored = [f"{part_connector(conn, 0)} = real({conn})\n{part_connector(conn, 1)} = imag({conn})" for conn in writes]
    tasklet.code = CodeBlock("\n".join([*built, code, *stored]))


def convert(state: SDFGState, name: str, pair: tuple[str, ...], desc: data.Data, inward: bool) -> None:
    """A map over ``name``'s shape moving its parts into it (``inward``) or it into its parts."""
    index = [f"__s{k}" for k in range(len(desc.shape))]
    ranges = {i: f"0:{extent}" for i, extent in zip(index, desc.shape, strict=True)}
    point = ", ".join(index)
    whole = {"v": dace.Memlet(f"{name}[{point}]")}
    split = {"r": dace.Memlet(f"{pair[0]}[{point}]"), "i": dace.Memlet(f"{pair[1]}[{point}]")}
    if inward:
        build = f"v = dace.{desc.dtype.to_string()}(r, i)"
        state.add_mapped_tasklet(f"split_out_{name}", ranges, split, build, whole, external_edges=True)
    else:
        state.add_mapped_tasklet(
            f"split_in_{name}", ranges, whole, "r = real(v)\ni = imag(v)", split, external_edges=True
        )
