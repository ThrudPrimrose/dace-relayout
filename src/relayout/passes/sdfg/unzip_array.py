# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``unzip``: an array split along a dimension of constant extent into one array per index; the maps and
loops over that dimension are unrolled, and a data-dependent index selects its part in a tasklet.
"""

import ast
import copy
import re
from collections.abc import Callable, Sequence

import dace
from dace import data, nodes, subsets, symbolic
from dace.properties import CodeBlock
from dace.sdfg import propagation
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import LoopRegion, SDFGState
from dace.sdfg.utils import get_view_edge
from dace.transformation.dataflow.map_unroll import MapUnroll
from dace.transformation.interstate.loop_unroll import LoopUnroll
from dace.transformation.passes.analysis import loop_analysis

from relayout.layout import IndexMap
from relayout.passes.sdfg.common import (
    LayoutError,
    array_desc,
    as_expr,
    as_range,
    constant,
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
    return constant(symbolic.int_floor(as_expr(end) + 1 - as_expr(start), step))


def unroll_over(sdfg: dace.SDFG, extent: int) -> None:
    """Unroll every map and loop of exactly ``extent`` iterations (the dimension an unzip splits), one at
    a time: an unroll replaces the nodes the search walked."""
    while True:
        for node, graph in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry) and all(constant(r) == extent for r in node.map.range.size()):
                assert isinstance(graph, SDFGState)
                MapUnroll().apply_to(sdfg=graph.sdfg, options={}, map_entry=node)
                break
            if isinstance(node, LoopRegion) and trip_count(node) == extent:
                LoopUnroll().apply_to(sdfg=node.sdfg, options={"inline_iterations": True}, loop=node)
                break
        else:
            return


def unzip_array(sdfg: dace.SDFG, name: str, into: Sequence[str], dim: int | None = None) -> list[str]:
    """Split ``sdfg``'s array ``name`` along dimension ``dim`` (constant extent ``len(into)``) into one array
    per index, ``into[c]`` holding ``name[..., c, ...]``: the maps and loops over the dimension are
    unrolled so every index on it is a constant, and a Python tasklet indexing it by a data-dependent value
    selects among the parts (:func:`select_part`). An argument keeps its descriptor, converted into the
    parts and back. A range along the dimension (or a nested SDFG receiving the array) is refused.
    A structure container instead (the block record :func:`~relayout.passes.sdfg.zip_arrays.zip_arrays`'s
    ``outer_rank`` path) splits into one independent ordinary array per member, ``into[k]`` the member the
    structure declares at ``k``, its shape the common outer shape followed by the member's own (the common
    outer shape alone for a scalar member); ``dim`` names no member and is ignored."""
    desc = array_desc(sdfg, name)
    if isinstance(desc, data.ContainerArray):
        return unzip_record(sdfg, name, desc, into, dim)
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
    unroll_over(sdfg, len(into))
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
        if is_read_in_parts(sdfg, into) or (written and not all(fully_written(sdfg, part) for part in into)):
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


def split_access(state: SDFGState, node: nodes.AccessNode, into: Sequence[str], dim: int) -> None:
    """Each memlet path through access node ``node`` rebuilt from a new access node of the part its leaf
    (the point access inside the scopes) names on ``dim``, through the same scopes; a leaf whose index there
    is data-dependent goes to every part (:func:`select_part`). ``node`` is then removed."""
    accesses: dict[str, nodes.AccessNode] = {}

    def rebuild(leaf: MultiConnectorEdge[dace.Memlet], part: str, memlet: dace.Memlet, conn: str | None) -> None:
        """The path of ``leaf`` from (or to) a new access node of ``part`` carrying ``memlet``, at connector
        ``conn`` of its code node (None: the connector it had)."""
        path = state.memlet_path(leaf)
        access = accesses.setdefault(part, state.add_access(part))
        if path[0].src is node:
            scopes = [e.dst for e in path[:-1]]
            state.add_memlet_path(access, *scopes, leaf.dst, dst_conn=conn or leaf.dst_conn, memlet=memlet)
        else:
            scopes = [e.src for e in path[1:]]
            state.add_memlet_path(leaf.src, *scopes, access, src_conn=conn or leaf.src_conn, memlet=memlet)

    for edge in list(state.out_edges(node)) + list(state.in_edges(node)):
        if edge not in state.edges():
            continue
        tree = state.memlet_tree(edge)
        for leaf in list(tree.leaves()):
            named = leaf.data.data == node.data
            ranges = list(as_range(leaf.data.subset if named else leaf.data.other_subset).ranges)
            index = ranges.pop(dim)[0]
            rest = subsets.Range(ranges or [(0, 0, 1)])
            position = constant(index)
            if position is None:
                select_part(leaf, into, rest, index, rebuild)
                continue
            view = leaf.dst if state.memlet_path(leaf)[0].src is node else leaf.src
            if is_view(state.sdfg, view) and get_view_edge(state, view) is leaf:
                part = array_desc(state.sdfg, into[position])
                logical = Laid(IndexMap.identity([str(extent) for extent in part.shape]))
                restride_view(state.sdfg, view.data, rest, logical, part)
            if named:
                memlet = dace.Memlet(data=into[position], subset=rest, wcr=leaf.data.wcr, dynamic=leaf.data.dynamic)
            else:
                leaf.data.other_subset = rest
                memlet = leaf.data
            rebuild(leaf, into[position], memlet, None)
        for old in list(tree):
            remove_path_edge(state, old)
    state.remove_node(node)


def select_part(
    leaf: MultiConnectorEdge[dace.Memlet],
    into: Sequence[str],
    rest: subsets.Range,
    index: object,
    rebuild: Callable[[MultiConnectorEdge[dace.Memlet], str, dace.Memlet, str | None], None],
) -> None:
    """A point access of a Python tasklet through the data-dependent ``index``: a read takes every part on a
    connector of its own and picks the one ``index`` names, a write stores into that one through dynamic
    memlets to every part."""
    reads = isinstance(leaf.dst, nodes.Tasklet)
    tasklet = leaf.dst if reads else leaf.src
    conn = leaf.dst_conn if reads else leaf.src_conn
    if not isinstance(tasklet, nodes.Tasklet) or tasklet.language is not dace.Language.Python or conn is None:
        raise LayoutError(f"{leaf.data} is indexed by {index}, not a constant, outside a Python tasklet")
    which = symbolic.symstr(index)
    parts = [f"{conn}__{k}" for k in range(len(into))]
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
        tasklet.code = CodeBlock(f"{code}\n{stores}")
    for k, part in enumerate(into):
        if reads:
            tasklet.add_in_connector(parts[k])
        else:
            tasklet.add_out_connector(parts[k])
        memlet = dace.Memlet(
            data=part, subset=copy.deepcopy(rest), wcr=leaf.data.wcr, dynamic=not reads or leaf.data.dynamic
        )
        rebuild(leaf, part, memlet, parts[k])


def is_read_in_parts(sdfg: dace.SDFG, parts: Sequence[str]) -> bool:
    return any(is_read(sdfg, part) for part in parts)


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


def unzip_record(
    sdfg: dace.SDFG, name: str, desc: data.ContainerArray, into: Sequence[str], dim: int | None
) -> list[str]:
    """Split the record ``name`` (a :class:`~dace.data.ContainerArray` of :class:`~dace.data.Structure`)
    into one independent ordinary array per member, ``into[k]`` the member the structure declares at
    ``k``: the common outer shape followed by the member's own for an array member, the common outer
    shape alone for a scalar one. A member access of one record element becomes an access of that
    member's array at the outer and inner indices concatenated; a whole record access names no member
    and is refused. The record, its access nodes and its descriptor are removed; nothing generated
    needs its C++ type. The record must be transient; interface conversion belongs to the ordinary-array path.
    ``dim`` names no member and is ignored."""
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
    """Every access of the record ``name`` fit for the split: a tasklet at its leaf, the record
    element's outer subset an exact scalar one, and the member its tasklet names one of the structure,
    indexed by as many points as the member has dimensions; anything else is refused before the record
    is split."""
    for edge in sdfg.all_interstate_edges():
        named = sorted({name} & {str(s) for s in edge.data.read_symbols()})
        if named:
            raise LayoutError(f"unzip of {name!r}: an interstate edge reads {named}; it would read a record member")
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
            for edge in list(state.out_edges(node)) + list(state.in_edges(node)):
                if edge not in state.edges():
                    continue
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
    """The comma-separated expressions of a member's subscript ``text``, split on the commas it holds
    at no nesting depth of a call, a bracket or a brace: an index spelled as a call (``CMod(i, 4)``,
    ``__int_floor(i, 4)``) keeps the comma of its arguments, so the subscript splits into one
    expression per index of the member."""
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
    """The subscript text between the brackets opening at ``open_at`` and their matching close, and
    the offset just past that close: a subscript holding an inner bracket (``values[B[i]]``) keeps it,
    and an unterminated one is refused."""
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
    """The member (and its raw index expressions, and the exact span of the access) the record
    connector ``conn`` of ``tasklet``'s code accesses: the one member per connector the zip record
    path writes. A member the structure does not have, or two members through one connector, is
    refused. The subscript splits on the commas it holds at no nesting depth, so a lane spelled as a
    call (``CMod(i, 4)``, ``__int_floor(i, 4)``) keeps the comma of its arguments; the span covers
    the connector, the member and the whole subscript, so the access leaves the code as one exact
    splice."""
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
    """The member's index expressions as one point index each: a member of that rank, indexed by a
    point; a range or a wrong rank is refused."""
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
    """Each memlet path through access node ``node`` of the record rebuilt from a new access node of
    the member its tasklet names, the record element's outer indices and the member's inner ones
    concatenated addressing that member's array; the member access the tasklet's code names is folded
    into the memlet. ``node`` is then removed."""
    accesses: dict[str, nodes.AccessNode] = {}

    def rebuild(leaf: MultiConnectorEdge[dace.Memlet], part: str, memlet: dace.Memlet, conn: str | None) -> None:
        """The path of ``leaf`` from (or to) a new access node of ``part`` carrying ``memlet``, at
        connector ``conn`` of its code node (None: the connector it had)."""
        path = state.memlet_path(leaf)
        access = accesses.setdefault(part, state.add_access(part))
        if path[0].src is node:
            scopes = [e.dst for e in path[:-1]]
            state.add_memlet_path(access, *scopes, leaf.dst, dst_conn=conn or leaf.dst_conn, memlet=memlet)
        else:
            scopes = [e.src for e in path[1:]]
            state.add_memlet_path(leaf.src, *scopes, access, src_conn=conn or leaf.src_conn, memlet=memlet)

    for edge in list(state.out_edges(node)) + list(state.in_edges(node)):
        if edge not in state.edges():
            continue
        tree = state.memlet_tree(edge)
        for leaf in list(tree.leaves()):
            reads = state.memlet_path(leaf)[0].src is node
            tasklet = leaf.dst if reads else leaf.src
            conn = leaf.dst_conn if reads else leaf.src_conn
            if not isinstance(tasklet, nodes.Tasklet) or conn is None:
                raise LayoutError(f"{state.label}: {leaf.data} reaches a record member outside a tasklet")
            member, inner, span = record_member(tasklet, conn, structure)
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
            begin, finish = span
            tasklet.code = CodeBlock(f"{code[:begin]}{conn}{code[finish:]}", tasklet.language)
            rebuild(leaf, part, memlet, None)
        for old in list(tree):
            remove_path_edge(state, old)
    state.remove_node(node)
