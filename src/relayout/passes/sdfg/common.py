# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What every SDFG layout pass shares: the refusal, the names of laid-out arrays and conversion maps, packed
descriptors, whether a program reads or (fully) writes an array, and memlet-path surgery around tasklets.
"""

import copy
from collections.abc import Callable, Collection, Sequence

import dace
import sympy
from dace import data, nodes, subsets, symbolic
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.comm.nodes import Allgather, Allreduce, Alltoall, Bcast, Scatter
from dace.libraries.linalg import TensorDot, TensorTranspose, Transpose
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, LoopRegion, ReturnBlock, SDFGState
from dace.sdfg.utils import get_view_edge

from relayout.layout import IndexMap
from relayout.passes.py.common import LAID, LayoutError, laid_name

__all__ = [
    "CONVERSION",
    "LAID",
    "LayoutError",
    "Symbolic",
    "SymbolicLike",
    "always_runs",
    "array_desc",
    "as_basic",
    "as_expr",
    "as_range",
    "constant",
    "control_flow_reads",
    "copy_through_tasklets",
    "covers",
    "exit_states",
    "expr",
    "fully_written",
    "is_read",
    "is_view",
    "is_written",
    "keeps_prior_operand",
    "laid_name",
    "laid_out_descriptor",
    "overwrites",
    "packed_strides",
    "product",
    "remove_path_edge",
    "rewrite_control_flow",
    "simplified",
]


#: The label prefix of every map converting between layouts (an argument into its layout and back, or one
#: layout into another), which no program's own map has (dace labels those after the program's module).
CONVERSION = "relayout_conversion_"


#: A dace symbolic value: a sympy expression or a plain int.
type Symbolic = sympy.Expr | int


#: Anything a subset bound, loop bound or parsed expression can be (``sympy.Basic`` also covers sympy's own stubs,
#: which declare ``Basic`` where an ``Expr`` is returned).
type SymbolicLike = sympy.Basic | symbolic.SymExpr | int | float | str


def as_basic(value: SymbolicLike) -> sympy.Basic:
    """``value`` as a sympy ``Basic`` (relationals and booleans stay); a ``SymExpr`` contributes its main expression."""
    inner = value.expr if isinstance(value, symbolic.SymExpr) else value
    if isinstance(inner, (int, float, str)):
        inner = symbolic.pystr_to_symbolic(inner)
    if not isinstance(inner, sympy.Basic):
        raise TypeError(f"{inner!r} is not a sympy object")
    return inner


def as_expr(value: SymbolicLike) -> sympy.Expr:
    """``value`` as a sympy ``Expr``; a relational or boolean is refused."""
    inner = as_basic(value)
    if not isinstance(inner, sympy.Expr):
        raise TypeError(f"{inner!r} is not a sympy expression")
    return inner


def simplified(value: SymbolicLike) -> sympy.Expr:
    """``symbolic.simplify`` of ``value``, narrowed to ``sympy.Expr``."""
    return as_expr(symbolic.simplify(as_expr(value)))


def expr(text: str) -> sympy.Expr:
    value = symbolic.pystr_to_symbolic(text)
    if not isinstance(value, sympy.Expr):
        raise LayoutError(f"{text!r} is not an arithmetic expression")
    return value


def as_range(subset: subsets.Subset | None) -> subsets.Range:
    if not isinstance(subset, subsets.Range):
        raise LayoutError(f"{subset} is not a range; only ranges are laid out")
    return subset


def laid_out_descriptor(desc: data.Array, layout: IndexMap, transient: bool) -> data.Array:
    """``desc`` as the packed row-major buffer of ``layout``."""
    shape = [expr(extent) for extent in layout.extents()]
    out = copy.deepcopy(desc)
    out.transient = transient
    out.set_shape(shape, strides=packed_strides(shape), total_size=product(shape))
    return out


def packed_strides(shape: Sequence[Symbolic]) -> list[Symbolic]:
    strides: list[Symbolic] = [sympy.Integer(1)] * len(shape)
    for k in range(len(shape) - 2, -1, -1):
        strides[k] = sympy.Integer(1) * strides[k + 1] * shape[k + 1]
    return strides


def product(values: Sequence[Symbolic]) -> Symbolic:
    out: Symbolic = sympy.Integer(1)
    for value in values:
        out = out * value
    return out


def is_read(sdfg: dace.SDFG, name: str) -> bool:
    """Whether ``sdfg`` reads ``name``: an access node it leaves, or a reduction (``wcr``) into it, which
    reads what it accumulates onto (the reduction's memlet sits on the edge inside the scope)."""
    for state in sdfg.states():
        if any(n.data == name and state.out_degree(n) > 0 for n in state.data_nodes()):
            return True
        if any(e.data.data == name and e.data.wcr is not None for e in state.edges()):
            return True
    return name in control_flow_reads(sdfg)


def is_view(sdfg: dace.SDFG, node: nodes.Node) -> bool:
    return isinstance(node, nodes.AccessNode) and isinstance(sdfg.arrays[node.data], data.View)


def view_source(state: SDFGState, node: nodes.AccessNode) -> nodes.AccessNode | None:
    """The access node a view's incoming edge binds it to, else None."""
    edge = get_view_edge(state, node) if is_view(state.sdfg, node) else None
    if edge is None or edge.dst is not node:
        return None
    source = state.memlet_path(edge)[0].src
    assert isinstance(source, nodes.AccessNode), "a view's edge leads to an access node"
    return source


def written_data(state: SDFGState, node: nodes.AccessNode) -> str | None:
    """The array a write into ``node`` changes (the viewed one behind a view), or None when nothing writes it."""
    source = view_source(state, node)
    if state.in_degree(node) == (0 if source is None else 1):
        return None
    while source is not None:
        node, source = source, view_source(state, source)
    return str(node.data)


def is_written(sdfg: dace.SDFG, name: str) -> bool:
    return any(written_data(state, node) == name for state in sdfg.states() for node in state.data_nodes())


def covers_dimension(begin: object, end: object, step: object, extent: object) -> bool:
    return bool(
        symbolic.equal_valued(begin, 0)
        and symbolic.equal_valued(step, 1)
        and symbolic.equal_valued(expr(str(end)), expr(str(extent)) - 1)
    )


#: Library nodes that write their whole output on every rank. Any other node is taken to leave cells: ``Gather`` and
#: ``Reduce`` write on the root alone, a ``Recv`` from ``MPI_PROC_NULL`` writes nothing, ``Potrf`` one triangle.
FULL_WRITERS = (Allgather, Allreduce, Alltoall, Bcast, CopyLibraryNode, FillLibraryNode, Scatter, TensorDot, Transpose)


def overwrites(state: SDFGState, edge: MultiConnectorEdge[dace.Memlet]) -> bool:
    """Whether what ``edge`` leaves provably writes every element of its memlet, keeping no old value."""
    if edge.data.wcr is not None or edge.data.dynamic:
        return False
    first = state.memlet_path(edge)[0]
    node, conn = first.src, first.src_conn
    if isinstance(node, nodes.NestedSDFG):
        assert conn is not None, "a nested SDFG's output edge names its connector"
        return not isinstance(node.sdfg.arrays[conn], data.View) and fully_written(node.sdfg, conn)
    if isinstance(node, nodes.AccessNode):
        return isinstance(state.sdfg.arrays[node.data], data.Array | data.Scalar) and not is_view(state.sdfg, node)
    if isinstance(node, nodes.Tasklet):  # over a range it may write a part
        return bool(symbolic.equal_valued(1, as_range(edge.data.subset).num_elements()))
    if isinstance(node, Reduce):
        return node.identity is not None
    if isinstance(node, Gemm | MatMul | Einsum | TensorTranspose):
        return bool(symbolic.equal_valued(0, node.beta))
    return isinstance(node, FULL_WRITERS)


def covers(state: SDFGState, name: str) -> bool:
    """Whether ``state`` provably writes every element of ``name``: through one unconditional point write
    whose every dimension is whole or a distinct parameter of a surrounding map that runs over the whole
    dimension, or through one whole-array memlet of a node that :func:`overwrites` it. Every other surrounding
    parameter must run at least once. False whenever unprovable."""
    desc = state.sdfg.arrays[name]
    extents = desc.shape if isinstance(desc, data.Scalar) else array_desc(state.sdfg, name).shape
    for sink in [n for n in state.data_nodes() if n.data == name and state.in_degree(n) > 0]:
        for edge in state.in_edges(sink):
            for leaf in state.memlet_tree(edge).leaves():
                memlet = leaf.data
                if memlet.data != name or not overwrites(state, leaf):
                    continue
                ranges = as_range(memlet.subset).ranges
                if len(ranges) != len(extents):
                    continue
                params: dict[str, tuple[SymbolicLike, SymbolicLike, SymbolicLike]] = {}
                sources = [e.src for e in state.memlet_path(leaf)]
                if any(isinstance(scope, nodes.ConsumeExit) for scope in sources):  # it may run zero times
                    continue
                for scope in [source for source in sources if isinstance(source, nodes.MapExit)]:
                    params.update(zip(scope.map.params, scope.map.range.ranges, strict=True))
                used: set[str] = set()
                for (begin, end, step), extent in zip(ranges, extents, strict=True):
                    whole = covers_dimension(begin, end, step, extent)
                    param = str(begin)
                    if not whole and (
                        not symbolic.equal_valued(begin, end)
                        or param not in params
                        or param in used
                        or not covers_dimension(*params[param], extent)
                    ):
                        break
                    if not whole:
                        used.add(param)
                else:
                    if all(runs_once(begin, end) for param, (begin, end, _) in params.items() if param not in used):
                        return True
    return False


def runs_once(begin: SymbolicLike, end: SymbolicLike) -> bool:
    """Whether a map range provably holds an iteration."""
    return bool(simplified(as_expr(end) - as_expr(begin)).is_nonnegative)


def always_runs(sdfg: dace.SDFG, state: SDFGState) -> bool:
    """Whether every run of ``sdfg`` passes through ``state``: a top-level state of an unconditional line, in a
    program without ``return``."""
    return (
        state.parent_graph is sdfg
        and not any(isinstance(block, ReturnBlock) for block in sdfg.all_control_flow_blocks())
        and all(
            sdfg.out_degree(block) <= 1 and all(e.data.is_unconditional() for e in sdfg.out_edges(block))
            for block in sdfg.nodes()
        )
    )


def fully_written(sdfg: dace.SDFG, name: str) -> bool:
    """Whether a run of ``sdfg`` provably writes every element of ``name`` (:func:`covers`)."""
    return any(always_runs(sdfg, state) and covers(state, name) for state in sdfg.states())


def array_desc(sdfg: dace.SDFG, name: str) -> data.Array:
    desc = sdfg.arrays[name]
    if not isinstance(desc, data.Array) or isinstance(desc, data.View):
        raise LayoutError(f"{name!r} is a {type(desc).__name__}; only arrays are laid out")
    return desc


def constant(value: object) -> int | None:
    """``value`` as an int when it is a constant, else None."""
    try:
        return int(str(value))
    except ValueError:
        return None


def copy_through_tasklets(state: SDFGState, name: str, needs: Callable[[dace.Memlet], bool]) -> None:
    """Each copy between ``name`` and another container (its memlet named after either end) whose memlet
    ``needs`` it goes through a tasklet ``__out = __inp``, which a rewrite of tasklet accesses
    (:func:`select_part`, :func:`member_access`) can then rewrite."""
    for edge in list(state.edges()):
        if edge not in state.edges() or edge.data.is_empty():
            continue
        if not isinstance(edge.src, nodes.AccessNode | nodes.EntryNode):
            continue
        if not isinstance(edge.dst, nodes.AccessNode | nodes.ExitNode):
            continue
        path = state.memlet_path(edge)
        source, target = path[0].src, path[-1].dst
        if not isinstance(source, nodes.AccessNode) or not isinstance(target, nodes.AccessNode):
            continue
        if name not in (source.data, target.data) or source.data == target.data:
            continue
        reads = source.data == name
        other = target if reads else source
        memlet = edge.data
        own_subset, other_subset = (
            (memlet.subset, memlet.other_subset) if memlet.data == name else (memlet.other_subset, memlet.subset)
        )
        own_subset = own_subset or subsets.Range.from_array(state.sdfg.arrays[name])
        other_subset = other_subset or subsets.Range.from_array(state.sdfg.arrays[other.data])
        own = dace.Memlet(data=name, subset=copy.deepcopy(own_subset))
        if not needs(own):
            continue
        theirs = dace.Memlet(data=other.data, subset=copy.deepcopy(other_subset))
        tasklet = state.add_tasklet(f"copy_{name}", {"__inp"}, {"__out"}, "__out = __inp")
        state.remove_edge(edge)
        inner, outer = (own, theirs) if reads else (theirs, own)
        outer.wcr = memlet.wcr
        state.add_edge(edge.src, edge.src_conn, tasklet, "__inp", inner)
        state.add_edge(tasklet, "__out", edge.dst, edge.dst_conn, outer)


def data_name(memlet: dace.Memlet) -> str:
    """The container ``memlet`` names; an empty memlet (an ordering edge) names none and is refused."""
    if memlet.data is None:
        raise LayoutError(f"{memlet} names no container")
    return str(memlet.data)


def keeps_prior_operand(state: SDFGState, node: nodes.LibraryNode, connectors: Collection[str]) -> None:
    """Refuse a layout of the result of ``node``, or of the prior value it adds to (an input in ``connectors``), unless
    both are one array: they take one flag together, and each is rewritten on its own."""
    results = {state.memlet_path(e)[-1].dst for e in state.out_edges(node) if not e.data.is_empty()}
    priors = {state.memlet_path(e)[0].src for e in state.in_edges(node) if e.dst_conn in connectors}
    names = sorted({end.data for end in results | priors if isinstance(end, nodes.AccessNode)})
    if priors and len(names) != 1:
        raise LayoutError(
            f"{state.label}: {node.label!r} adds to one array and writes another ({names}); lay out neither"
        )


def remove_path_edge(state: SDFGState, edge: MultiConnectorEdge[dace.Memlet]) -> None:
    """Remove ``edge`` of a replaced memlet path, and the scope connectors it leaves unused; a code node's
    connector stays, for the new path that now uses it."""
    state.remove_edge(edge)
    if isinstance(edge.src, nodes.EntryNode | nodes.ExitNode) and edge.src_conn is not None:
        if not any(e.src_conn == edge.src_conn for e in state.out_edges(edge.src)):
            edge.src.remove_out_connector(edge.src_conn)
    if isinstance(edge.dst, nodes.EntryNode | nodes.ExitNode) and edge.dst_conn is not None:
        if not any(e.dst_conn == edge.dst_conn for e in state.in_edges(edge.dst)):
            edge.dst.remove_in_connector(edge.dst_conn)


def control_flow_reads(sdfg: dace.SDFG) -> set[str]:
    """The names ``sdfg`` reads outside its states: on interstate edges, in conditions, in loop
    statements and in the symbol mappings of its nested SDFGs."""
    read = {str(s) for edge in sdfg.all_interstate_edges() for s in edge.data.read_symbols()}
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, AbstractControlFlowRegion):  # states, break, continue and return hold no expression
            read.update(str(s) for code in block.get_meta_codeblocks() for s in code.get_free_symbols())
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                read.update(
                    str(s) for value in node.symbol_mapping.values() for s in symbolic.free_symbols_and_functions(value)
                )
    return read


def rewrite_control_flow(sdfg: dace.SDFG, rewrite: Callable[[str], str]) -> None:
    """``rewrite`` applied to every Python expression or statement of ``sdfg`` outside its states
    (:func:`control_flow_reads`), symbol mappings of its nested SDFGs included."""

    def code(block: CodeBlock) -> CodeBlock:
        text = block.as_string
        new = rewrite(text)
        return block if new == text else CodeBlock(new, block.language)

    for edge in sdfg.all_interstate_edges():
        edge.data.assignments = {k: rewrite(v) for k, v in edge.data.assignments.items()}
        edge.data.condition = code(edge.data.condition)
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, ConditionalBlock):
            block.branches[:] = [(None if c is None else code(c), region) for c, region in block.branches]
        elif isinstance(block, LoopRegion):
            block.loop_condition = code(block.loop_condition)
            if block.init_statement is not None:
                block.init_statement = code(block.init_statement)
            if block.update_statement is not None:
                block.update_statement = code(block.update_statement)
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                for symbol, value in list(node.symbol_mapping.items()):
                    new = rewrite(str(value))
                    if new != str(value):
                        node.symbol_mapping[symbol] = symbolic.pystr_to_symbolic(new)


def exit_states(sdfg: dace.SDFG, label: str) -> list[SDFGState]:
    """New empty states, one on every way out of ``sdfg``: before each ``return``, and one that joins the ends of
    the program."""
    returns = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ReturnBlock)]
    out = [r.parent_graph.add_state_before(r, label, r is r.parent_graph.start_block) for r in returns]
    sinks = [b for b in sdfg.nodes() if sdfg.out_degree(b) == 0 and not isinstance(b, ReturnBlock)]
    if sinks:
        end = sdfg.add_state(label)
        for sink in sinks:
            sdfg.add_edge(sink, end, dace.InterstateEdge())
        out.append(end)
    return out
