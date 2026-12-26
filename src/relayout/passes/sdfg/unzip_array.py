# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``unzip``: an array split along a dimension of constant extent into one array per index; the maps and
loops over that dimension are unrolled, and a data-dependent index selects its part in a tasklet.
"""

import ast
import copy
import re
from collections.abc import Iterable, Sequence

import dace
from dace import data, nodes, subsets, symbolic
from dace.properties import CodeBlock
from dace.sdfg import propagation
from dace.sdfg.graph import Edge, MultiConnectorEdge
from dace.sdfg.state import AbstractControlFlowRegion, BreakBlock, ContinueBlock, LoopRegion, SDFGState
from dace.sdfg.utils import get_view_edge
from dace.transformation.dataflow.map_unroll import MapUnroll
from dace.transformation.interstate.loop_unroll import LoopUnroll
from dace.transformation.passes.analysis import loop_analysis

from relayout.expr import node_names
from relayout.layout import IndexMap
from relayout.passes.sdfg.common import (
    LayoutError,
    array_desc,
    as_expr,
    as_range,
    constant,
    control_flow_reads,
    copy_through_tasklets,
    exit_states,
    expr,
    fully_written,
    is_read,
    is_written,
    packed_strides,
    product,
    remove_path_edge,
    rewrite_control_flow,
)
from relayout.passes.sdfg.placement import (
    Field,
    Laid,
)
from relayout.passes.sdfg.rewrite_accesses import (
    conversion,
    expand_direct_copies,
    is_view,
    nested_uses,
    restride_view,
    rewrite_subscripts,
)

__all__ = ["unzip_array"]


def split_indices(sdfg: dace.SDFG, name: str, dim: int) -> list[tuple[object, object]]:
    """The ranges point accesses of ``name`` (a memlet inside every scope; the scopes' propagated ranges
    follow from them) take on dimension ``dim``: a range spans several parts, which no access can."""
    found: list[tuple[object, object]] = []
    for state in sdfg.states():
        for edge in state.edges():
            leaf = not isinstance(edge.dst, nodes.EntryNode) and not isinstance(edge.src, nodes.ExitNode)
            if edge.data.data == name and not edge.data.is_empty() and leaf:
                begin, end, _ = as_range(edge.data.subset).ranges[dim]
                if not symbolic.equal_valued(begin, end):
                    found.append((begin, end))
    return found


def trip_count(loop: LoopRegion) -> int | None:
    """A loop's constant number of iterations, else None."""
    start, end, step = (
        loop_analysis.get_init_assignment(loop),
        loop_analysis.get_loop_end(loop),
        loop_analysis.get_loop_stride(loop),
    )
    if start is None or end is None or step is None:
        return None
    return constant(symbolic.int_floor(as_expr(end) - as_expr(start), step) + 1)


def index_names(name: str, dim: int, edges: Iterable[Edge[dace.Memlet]], texts: Iterable[str] = ()) -> set[str]:
    """The names that index dimension ``dim`` of ``name`` in the memlets of ``edges`` and the expressions ``texts``."""
    found: set[str] = set()
    for edge in edges:
        ends = [n.data for n in (edge.src, edge.dst) if isinstance(n, nodes.AccessNode)]
        subset = edge.data.subset if edge.data.data == name else edge.data.other_subset if name in ends else None
        if subset is not None:
            found |= {str(s) for bound in as_range(subset).ranges[dim] for s in as_expr(bound).free_symbols}

    def collect(indices: list[str]) -> list[str]:
        found.update(node_names(ast.parse(indices[dim], mode="eval")))
        return indices

    for text in texts:
        rewrite_subscripts(text, name, name, collect)
    return found


def loop_texts(loop: LoopRegion) -> list[str]:
    """The expressions and statements of ``loop`` outside its states."""
    texts = [text for e in loop.all_interstate_edges() for text in (*e.data.assignments.values(), e.data.condition)]
    for block in [loop, *loop.all_control_flow_blocks()]:
        if isinstance(block, AbstractControlFlowRegion):
            texts += block.get_meta_codeblocks()
    return [text.as_string if isinstance(text, CodeBlock) else str(text) for text in texts]


def unroll_over(sdfg: dace.SDFG, name: str, dim: int, extent: int) -> None:
    """Unroll every map and loop of exactly ``extent`` iterations that indexes dimension ``dim`` of ``name``, one at a
    time: an unroll replaces the nodes the search walked. One that cannot unroll (a loop with a ``break``) stays, and
    its index is data-dependent."""

    def unroll(node: object, state: object) -> bool:
        if isinstance(node, nodes.MapEntry) and all(constant(r) == extent for r in node.map.range.size()):
            assert isinstance(state, SDFGState)
            indexed = index_names(name, dim, state.scope_subgraph(node).edges()) & set(node.map.params)
            if indexed and MapUnroll.can_be_applied_to(sdfg, map_entry=node):
                MapUnroll().apply_to(sdfg=sdfg, options={}, map_entry=node)
                return True
        if isinstance(node, LoopRegion) and trip_count(node) == extent:
            edges = [edge for state in node.states() for edge in state.edges()]
            indexed = index_names(name, dim, edges, loop_texts(node)) & {node.loop_variable}
            jumps = any(isinstance(b, BreakBlock | ContinueBlock) for b in node.all_control_flow_blocks())
            if indexed and not jumps and LoopUnroll.can_be_applied_to(sdfg, loop=node):
                LoopUnroll().apply_to(sdfg=sdfg, options={"inline_iterations": True}, loop=node)
                return True
        return False

    unrolled = True
    while unrolled:  # ``name`` flows into no nested SDFG, so only the scopes of ``sdfg`` itself can index it
        scopes: list[tuple[object, object]] = [(node, state) for state in sdfg.states() for node in state.nodes()]
        scopes += [(region, None) for region in sdfg.all_control_flow_regions()]
        unrolled = any(unroll(node, state) for node, state in scopes)


def unzip_array(sdfg: dace.SDFG, name: str, into: Sequence[str], dim: int | None = None) -> list[str]:
    """Split ``sdfg``'s array ``name`` along dimension ``dim`` (constant extent ``len(into)``) into one array
    per index, ``into[c]`` holding ``name[..., c, ...]``: the maps and loops that index the dimension are
    unrolled so every index on it is a constant, and a Python tasklet indexing it by a data-dependent value
    selects among the parts (:func:`select_part`). An argument keeps its descriptor, converted into the
    parts and back. A range along the dimension (or a nested SDFG receiving the array) is refused.
    A block record (:func:`~relayout.passes.sdfg.zip_arrays.zip_arrays`'s ``outer_rank``) splits into one array per
    member instead (:func:`unzip_record`), whatever ``dim`` says."""
    desc = array_desc(sdfg, name)
    if isinstance(desc, data.ContainerArray):
        return unzip_record(sdfg, name, desc, into)
    if dim is None:  # only the record path splits without naming a dimension
        raise LayoutError(f"unzip of {name!r} into {list(into)} names no dimension; an ordinary split needs one")
    if isinstance(desc.dtype, dace.struct):
        raise LayoutError(f"unzip of the struct array {name!r} into its members is not rewritten on an SDFG yet")
    if constant(desc.shape[dim]) != len(into):
        raise LayoutError(
            f"{name!r} has extent {desc.shape[dim]} on dimension {dim}; name one array per index ({len(into)} given)"
        )
    if any(True for _ in nested_uses(sdfg, name)):
        raise LayoutError(f"{name!r} flows into a nested SDFG; inline it before splitting the array")
    for state in sdfg.states():
        expand_direct_copies(state, name)
    unroll_over(sdfg, name, dim, len(into))
    ranged = split_indices(sdfg, name, dim)
    if ranged:
        raise LayoutError(f"{name!r} is indexed on dimension {dim} by the range {ranged[0]}; split a point access")
    rest = [extent for k, extent in enumerate(desc.shape) if k != dim] or [1]
    for part in into:
        piece = copy.deepcopy(desc)
        piece.transient = True
        piece.set_shape(rest, strides=packed_strides(rest), total_size=product(rest))
        sdfg.add_datadesc(part, piece, find_new_name=False)

    for state in sdfg.states():
        copy_through_tasklets(state, name, lambda memlet: constant(as_range(memlet.subset).ranges[dim][0]) is None)
        for node in [n for n in state.data_nodes() if n.data == name]:
            split_access(state, node, into, dim)
    rewrite_control_flow(sdfg, lambda text: split_subscripts(text, name, into, dim))
    if not desc.transient:
        shape = [str(extent) for k, extent in enumerate(desc.shape) if k != dim]
        written = any(is_written(sdfg, part) for part in into)
        if any(is_read(sdfg, part) for part in into) or (
            written and not all(fully_written(sdfg, part) for part in into)
        ):
            start = sdfg.add_state_before(sdfg.start_block, f"unzip_in_{name}")
            for c, part in enumerate(into):
                conversion(start, part, name, shape, Field(c, dim), inward=False)
        if written:
            for end in exit_states(sdfg, f"unzip_out_{name}"):
                for c, part in enumerate(into):
                    conversion(end, part, name, shape, Field(c, dim), inward=True)
    else:
        sdfg.remove_data(name, validate=False)
    propagation.propagate_memlets_sdfg(sdfg)
    return list(into)


def reroute(
    state: SDFGState,
    leaf: MultiConnectorEdge[dace.Memlet],
    old: nodes.AccessNode,
    new: nodes.AccessNode,
    memlet: dace.Memlet,
    conn: str | None = None,
) -> None:
    """A path carrying ``memlet`` between ``new`` and the code node of ``leaf``, through the scopes of ``leaf``'s
    path from (or to) ``old``, at connector ``conn`` (None: the one ``leaf`` has)."""
    path = state.memlet_path(leaf)
    if path[0].src is old:
        scopes = [e.dst for e in path[:-1]]
        state.add_memlet_path(new, *scopes, leaf.dst, dst_conn=conn or leaf.dst_conn, memlet=memlet)
    else:
        scopes = [e.src for e in path[1:]]
        state.add_memlet_path(leaf.src, *scopes, new, src_conn=conn or leaf.src_conn, memlet=memlet)


def remove_replaced(state: SDFGState, node: nodes.AccessNode) -> None:
    """Remove ``node`` and every memlet path through it, each one :func:`reroute`d."""
    for edge in state.all_edges(node):
        for old in list(state.memlet_tree(edge)):
            remove_path_edge(state, old)
    state.remove_node(node)


def store_where_assigned(code: str, name: str, store: str) -> str:
    """Python ``code`` with the statements ``store`` in each block that assigns ``name``: a name assigned in a
    branch is a C++ local of that branch, and a conditional write has to stay conditional."""

    def assigns(statement: ast.stmt) -> bool:
        return any(
            isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store) for n in ast.walk(statement)
        )

    def place(block: list[ast.stmt]) -> None:
        found = [statement for statement in block if assigns(statement)]
        if not all(isinstance(statement, ast.If) for statement in found):
            if not any(isinstance(statement, ast.Assign | ast.AugAssign | ast.AnnAssign) for statement in found):
                raise LayoutError(f"{name!r} is assigned in a loop only in {code!r}, which leaves no place to store it")
            block.extend(ast.parse(store).body)
            return
        for statement in found:
            assert isinstance(statement, ast.If)
            place(statement.body)
            place(statement.orelse)

    tree = ast.parse(code)
    if not any(assigns(statement) for statement in tree.body):
        raise LayoutError(f"{name!r} is no name the code {code!r} assigns")
    place(tree.body)
    return ast.unparse(tree)


def split_access(state: SDFGState, node: nodes.AccessNode, into: Sequence[str], dim: int) -> None:
    """``node`` replaced by one access node per part its leaves (the point accesses inside the scopes) name on
    ``dim``; a leaf whose index there is data-dependent goes to every part (:func:`select_part`), as does an ordering edge."""
    accesses: dict[str, nodes.AccessNode] = {}
    ordering = [edge for edge in state.all_edges(node) if edge.data.is_empty()]
    for edge in [edge for edge in state.all_edges(node) if not edge.data.is_empty()]:
        for leaf in list(state.memlet_tree(edge).leaves()):
            named = leaf.data.data == node.data
            ranges = list(as_range(leaf.data.subset if named else leaf.data.other_subset).ranges)
            index = ranges.pop(dim)[0]
            rest = subsets.Range(ranges or [(0, 0, 1)])
            position = constant(index)
            chosen = into if position is None else [into[position]]
            for part in chosen:
                if part not in accesses:
                    accesses[part] = state.add_access(part)
            if position is None:
                select_part(state, leaf, node, [accesses[part] for part in into], rest, index)
                continue
            check_pointer_strides(state, leaf, node.data, into[position], dim)
            view = leaf.dst if state.memlet_path(leaf)[0].src is node else leaf.src
            if is_view(state.sdfg, view) and get_view_edge(state, view) is leaf:
                desc = array_desc(state.sdfg, into[position])
                logical = Laid(IndexMap.identity([str(extent) for extent in desc.shape]))
                restride_view(state.sdfg, view.data, rest, logical, desc)
            if named:
                memlet = dace.Memlet(data=into[position], subset=rest, wcr=leaf.data.wcr, dynamic=leaf.data.dynamic)
            else:
                leaf.data.other_subset = rest
                memlet = leaf.data
            reroute(state, leaf, node, accesses[into[position]], memlet)
    for edge in ordering:
        for access in accesses.values():
            source, target = (access, edge.dst) if edge.src is node else (edge.src, access)
            state.add_edge(source, None, target, None, dace.Memlet())
    remove_replaced(state, node)


def check_pointer_strides(
    state: SDFGState, leaf: MultiConnectorEdge[dace.Memlet], name: str, part: str, dim: int
) -> None:
    """Refuse a C++ tasklet that takes a range of ``name`` which has other strides in ``part``: its code applies them."""
    tasklet = next((n for n in (leaf.src, leaf.dst) if isinstance(n, nodes.Tasklet)), None)
    if tasklet is None or tasklet.language is dace.Language.Python:
        return
    old = list(array_desc(state.sdfg, name).strides)
    del old[dim]
    ranges = list(as_range(leaf.data.subset).ranges)
    del ranges[dim]
    new = array_desc(state.sdfg, part).strides
    if any(old[d] != new[d] for d, (begin, end, _) in enumerate(ranges) if not symbolic.equal_valued(begin, end)):
        raise LayoutError(f"C++ tasklet {tasklet.label!r} strides over the range {leaf.data}; give it point accesses")


def select_part(
    state: SDFGState,
    leaf: MultiConnectorEdge[dace.Memlet],
    node: nodes.AccessNode,
    accesses: Sequence[nodes.AccessNode],
    rest: subsets.Range,
    index: object,
) -> None:
    """A point access of a Python tasklet through the data-dependent ``index``: a read takes every part on a
    connector of its own and picks the one ``index`` names, a write stores into that one through dynamic
    memlets to every part."""
    reads = isinstance(leaf.dst, nodes.Tasklet)
    tasklet = leaf.dst if reads else leaf.src
    conn = leaf.dst_conn if reads else leaf.src_conn
    if not isinstance(tasklet, nodes.Tasklet) or tasklet.language is not dace.Language.Python or conn is None:
        raise LayoutError(f"{leaf.data} is indexed by {index}, not a constant, outside a Python tasklet")
    if rest.num_elements() != 1:
        raise LayoutError(f"{leaf.data} is a range indexed by {index}, not a constant; give {tasklet.label!r} points")
    which = symbolic.symstr(index)
    parts = [f"{conn}__{k}" for k in range(len(accesses))]
    code = tasklet.code.as_string
    if reads:
        tasklet.remove_in_connector(conn)
        choice = " else ".join(f"{p} if ({which}) == {k}" for k, p in enumerate(parts[:-1])) + f" else {parts[-1]}"
        tasklet.code = CodeBlock(f"{conn} = {choice}\n{code}")
    else:
        tasklet.remove_out_connector(conn)
        stores = "\n".join(
            f"{'if' if k == 0 else 'elif'} ({which}) == {k}:\n    {p} = {conn}" for k, p in enumerate(parts)
        )
        tasklet.code = CodeBlock(store_where_assigned(code, conn, stores))
    for part_conn, access in zip(parts, accesses, strict=True):
        if reads:
            tasklet.add_in_connector(part_conn)
        else:
            tasklet.add_out_connector(part_conn)
        memlet = dace.Memlet(
            data=access.data, subset=copy.deepcopy(rest), wcr=leaf.data.wcr, dynamic=not reads or leaf.data.dynamic
        )
        reroute(state, leaf, node, access, memlet, part_conn)


def split_subscripts(text: str, name: str, into: Sequence[str], dim: int) -> str:
    """``text`` with every ``name[..., c, ...]`` subscript (a constant ``c`` on ``dim``) as ``into[c][...]``."""

    class Replace(ast.NodeTransformer):
        def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
            self.generic_visit(node)
            if not (isinstance(node.value, ast.Name) and node.value.id == name):
                return node
            elements = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            index = elements.pop(dim)
            if not (isinstance(index, ast.Constant) and isinstance(index.value, int)):
                raise LayoutError(f"{name!r} is indexed by {ast.unparse(index)} in {text!r}; a split needs a constant")
            rest = elements or [ast.Constant(0)]
            return ast.Subscript(ast.Name(into[index.value], ast.Load()), ast.Tuple(rest, ast.Load()), node.ctx)

    if name not in text:
        return text
    return ast.unparse(Replace().visit(ast.parse(text)))


def unzip_record(sdfg: dace.SDFG, name: str, desc: data.ContainerArray, into: Sequence[str]) -> list[str]:
    """Split the record ``name`` into one array per member, in the order the structure declares them: the outer
    shape followed by the member's own. Refused: a record argument (its conversion belongs to the array form) and an
    access of a whole element."""
    if not desc.transient:
        raise LayoutError(f"unzip of non-transient record {name!r} would lose its native interface")
    structure = desc.stype
    if not isinstance(structure, data.Structure):
        raise LayoutError(f"unzip of {name!r}: a container of {type(structure).__name__} has no members to split")
    members = list(structure.members)
    if len(into) != len(members):
        raise LayoutError(f"unzip of {name!r}: name one array per member ({len(members)} members, {len(into)} given)")
    if len(set(into)) != len(into):
        raise LayoutError(f"unzip of {name!r}: the names {list(into)} name one member twice")
    for part in into:
        if part == name:
            raise LayoutError(f"unzip of {name!r}: {part!r} is the record's own name; name a new array")
        if part in sdfg.arrays:
            raise LayoutError(f"unzip of {name!r}: {part!r} names an existing array")
    outputs = dict(zip(members, into, strict=True))
    check_record_split(sdfg, name, structure)
    for member, part in outputs.items():
        own = structure.members[member]
        if isinstance(own, data.Array):
            sdfg.add_array(
                part,
                [*desc.shape, *own.shape],
                own.dtype,
                transient=desc.transient,
                storage=desc.storage,
                lifetime=desc.lifetime,
            )
        else:
            sdfg.add_array(
                part, desc.shape, own.dtype, transient=desc.transient, storage=desc.storage, lifetime=desc.lifetime
            )
    for state in sdfg.states():
        for node in [n for n in state.data_nodes() if n.data == name]:
            split_record_access(state, node, structure, outputs)
    sdfg.remove_data(name, validate=False)
    propagation.propagate_memlets_sdfg(sdfg)
    return list(into)


def check_record_split(sdfg: dace.SDFG, name: str, structure: data.Structure) -> None:
    """Refuse every access of the record that is no exact point access of one member by a tasklet."""
    if name in control_flow_reads(sdfg):
        raise LayoutError(
            f"unzip of {name!r}: an interstate edge or a condition reads it; it would read a record member"
        )
    if any(True for _ in nested_uses(sdfg, name)):
        raise LayoutError(f"{name!r} flows into a nested SDFG; inline it before splitting the record")
    for state in sdfg.states():
        access_nodes = [n for n in state.data_nodes() if n.data == name]
        for edge in state.edges():
            if edge.data.data != name:
                continue
            path = state.memlet_path(edge)
            if not any(path[0].src is node or path[-1].dst is node for node in access_nodes):
                raise LayoutError(
                    f"{state.label}: {edge.data} of {name!r} flows outside an access node of it; a view or a "
                    "nested use is no record member access"
                )
        for node in access_nodes:
            for edge in state.all_edges(node):
                for leaf in state.memlet_tree(edge).leaves():
                    if leaf.data.is_empty():
                        raise LayoutError(
                            f"{state.label}: an ordering edge of {name!r} (an empty memlet) is no member access; "
                            "it orders scopes and carries no data"
                        )
                    reads = state.memlet_path(leaf)[0].src is node
                    tasklet = leaf.dst if reads else leaf.src
                    conn = leaf.dst_conn if reads else leaf.src_conn
                    if not isinstance(tasklet, nodes.Tasklet) or conn is None:
                        raise LayoutError(f"{state.label}: {leaf.data} reaches a record member outside a tasklet")
                    if leaf.data.other_subset is not None:
                        raise LayoutError(
                            f"{state.label}: {leaf.data} carries another subset; a view of a record is no member access"
                        )
                    for begin, end, _ in as_range(leaf.data.subset).ranges:
                        if str(begin) != str(end):
                            raise LayoutError(
                                f"{state.label}: {leaf.data} spans a range of the record; split it into point "
                                "accesses before splitting the record"
                            )
                    member, inner, _ = record_member(tasklet, conn, structure)
                    record_inner(structure, member, inner)


def split_points(text: str) -> list[str]:
    """``text`` split on its top-level commas: an index may be a call (``CMod(i, 4)``) with commas of its own."""
    parts: list[str] = []
    depth = 0
    start = 0
    for at, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:at])
            start = at + 1
    parts.append(text[start:])
    return [part.strip() for part in parts]


def bracket_points(code: str, open_at: int) -> tuple[str, int]:
    """The subscript that opens at ``open_at``, with any bracket nested in it, and the offset past its close."""
    depth = 0
    for at in range(open_at, len(code)):
        if code[at] == "[":
            depth += 1
        elif code[at] == "]":
            depth -= 1
            if depth == 0:
                return code[open_at + 1 : at], at + 1
    raise LayoutError(f"the subscript opening at character {open_at} of the tasklet's code never closes")


def record_member(
    tasklet: nodes.Tasklet, conn: str, structure: data.Structure
) -> tuple[str, list[str], tuple[int, int]]:
    """The one member the code of ``tasklet`` accesses through the record connector ``conn``: its name, its index
    expressions and the span of the whole access in the code."""
    code = tasklet.code.as_string
    pattern = re.compile(rf"(?<![\w]){re.escape(conn)}\.(\w+)")
    matches = list(pattern.finditer(code))
    if len(matches) != 1:
        raise LayoutError(f"{tasklet.label}: the record connector {conn!r} must name exactly one member exactly once")
    member = matches[0].group(1)
    if member not in structure.members:
        raise LayoutError(f"{tasklet.label}: {conn!r} names the member {member!r}, which the record does not have")
    end = matches[0].end()
    inner: list[str] = []
    if end < len(code) and code[end] == "[":
        subscript, end = bracket_points(code, end)
        inner = split_points(subscript)
    return member, inner, (matches[0].start(), end)


def record_inner(structure: data.Structure, member: str, inner: Sequence[str]) -> list[object]:
    """``inner`` as the point index of ``member``, one expression per dimension."""
    own = structure.members[member]
    rank = len(own.shape) if isinstance(own, data.Array) else 0
    if len(inner) != rank:
        raise LayoutError(f"the member {member!r} has rank {rank}; {len(inner)} indices are given")
    indices = []
    for text in inner:
        if ":" in text or "..." in text:
            raise LayoutError(f"{text!r} spans a range; split it into point accesses before splitting a record")
        try:
            indices.append(expr(text))
        except Exception as error:  # a nested bracket (values[B[i]]) spells no symbolic expression
            raise LayoutError(f"{text!r} spells no index of the member {member!r}") from error
    return indices


def split_record_access(
    state: SDFGState, node: nodes.AccessNode, structure: data.Structure, outputs: dict[str, str]
) -> None:
    """``node`` replaced by one access node per member its tasklets name, each member's index folded from the code
    into the memlet."""
    accesses: dict[str, nodes.AccessNode] = {}
    for edge in state.all_edges(node):
        for leaf in list(state.memlet_tree(edge).leaves()):
            reads = state.memlet_path(leaf)[0].src is node
            tasklet = leaf.dst if reads else leaf.src
            conn = leaf.dst_conn if reads else leaf.src_conn
            assert isinstance(tasklet, nodes.Tasklet) and conn is not None, "check_record_split lets only these through"
            member, inner, (begin, end) = record_member(tasklet, conn, structure)
            indices = record_inner(structure, member, inner)
            part = outputs[member]
            outer = copy.deepcopy(list(as_range(leaf.data.subset).ranges))
            memlet = dace.Memlet(
                data=part,
                subset=subsets.Range([*outer, *[(index, index, 1) for index in indices]]),
                wcr=leaf.data.wcr,
                dynamic=leaf.data.dynamic,
            )
            code = tasklet.code.as_string
            tasklet.code = CodeBlock(f"{code[:begin]}{conn}{code[end:]}", tasklet.language)
            if part not in accesses:
                accesses[part] = state.add_access(part)
            reroute(state, leaf, node, accesses[part], memlet)
    remove_replaced(state, node)
