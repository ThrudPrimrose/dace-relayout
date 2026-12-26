# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``zip``: arrays of one shape fused into one new transient, stacked along a new dimension (one element
type) or as an array of structs with one member per array (different element types); with an outer rank,
a block record: sources of one common outer shape fused into one :class:`~dace.data.ContainerArray` of
:class:`~dace.data.Structure`, an array member per source with a nonempty shape suffix beyond the common
outer rank and a scalar member per source without one.
"""

import copy
from collections.abc import Collection, Sequence

import dace
from dace import data, nodes, subsets
from dace.properties import CodeBlock
from dace.sdfg import propagation
from dace.sdfg.state import SDFGState

from relayout.passes.sdfg.common import (
    CONVERSION,
    LayoutError,
    array_desc,
    as_range,
    control_flow_reads,
    copy_through_tasklets,
    exit_states,
    fully_written,
    is_read,
    is_written,
    packed_strides,
    product,
    remove_path_edge,
)
from relayout.passes.sdfg.placement import Field
from relayout.passes.sdfg.rewrite_accesses import (
    expand_direct_copies,
    kept_uses,
    move_array,
    nested_uses,
)

__all__ = ["zip_arrays", "zip_struct"]


def zip_arrays(
    sdfg: dace.SDFG,
    fields: Sequence[str],
    into: str,
    dim: int | None = None,
    *,
    outer_rank: int | None = None,
    keep: Collection[str] = (),
) -> str:
    """Fuse ``sdfg``'s arrays ``fields`` (one shape, one element type) into the new transient ``into``,
    stacked along a new dimension at ``dim`` (None: last; ``into[..., k]`` is ``fields[k]``), the inverse of
    :func:`unzip_array`. Arguments keep their descriptors and are converted in and out (:func:`move_array`).
    With ``outer_rank``, the arrays instead become the members of one block record: a common outer shape
    of that rank, an array member per source with a nonempty shape suffix beyond it and a scalar member
    per source without one, :func:`zip_struct`'s record path. The nested SDFGs and library nodes in ``keep``
    keep the field's own array (:func:`~relayout.passes.sdfg.rewrite_accesses.bridge`); a struct or record zip
    has no such boundary and refuses them."""
    named = kept_uses(sdfg, fields, keep)
    if named and (outer_rank is not None or len({sdfg.arrays[field].dtype for field in fields}) != 1):
        raise LayoutError(
            f"zip of {list(fields)} into a struct: keep_layout {named} touch a field; zip arrays of one type"
        )
    if outer_rank is not None:
        return zip_struct(sdfg, fields, into, outer_rank=outer_rank)
    descs = [array_desc(sdfg, field) for field in fields]
    shapes = {tuple(str(extent) for extent in desc.shape) for desc in descs}
    if len(shapes) != 1:
        raise LayoutError(f"zip of {list(fields)}: the arrays must share one shape")
    if len({desc.dtype for desc in descs}) != 1:
        if dim is not None:
            raise LayoutError(
                f"zip of {list(fields)}: arrays of different element types make a struct, which has no dim"
            )
        return zip_struct(sdfg, fields, into)
    shape = list(descs[0].shape)
    shape.insert(len(shape) if dim is None else dim, len(fields))
    zipped = copy.deepcopy(descs[0])
    zipped.transient = True
    zipped.set_shape(shape, strides=packed_strides(shape), total_size=product(shape))
    sdfg.add_datadesc(into, zipped, find_new_name=False)
    for k, field in enumerate(fields):
        move_array(sdfg, field, into, Field(k, dim), keep=keep)
    propagation.propagate_memlets_sdfg(sdfg)
    return into


def zip_struct(sdfg: dace.SDFG, fields: Sequence[str], into: str, *, outer_rank: int | None = None) -> str:
    """Fuse ``sdfg``'s arrays ``fields`` (one shape, different element types) into the new transient
    ``into``, an array of the struct ``relayout_zip_<into>`` with one member per field, named after it: a
    tasklet reads its member of the element, and writes it by reading the element and writing it back (so
    two members written in one state, which would race on the element, are refused, as is a reduction into
    one). Arguments keep their descriptors and are converted in and out member by member, one state each.
    With ``outer_rank``, the block record instead: every source of one common outer shape of that rank,
    an array member per source with a nonempty shape suffix beyond it and a scalar member per source
    without one, fused into one :class:`~dace.data.ContainerArray` of :class:`~dace.data.Structure` (the
    record :func:`~relayout.passes.sdfg.unzip_array.unzip_array`'s structure path splits into
    independent arrays); a tasklet reads and writes one member of one record element, no whole record is
    ever read or written, and unsupported forms are refused before anything changes."""
    if outer_rank is None:
        return zip_scalar_struct(sdfg, fields, into)
    return zip_record(sdfg, fields, into, outer_rank)


def zip_scalar_struct(sdfg: dace.SDFG, fields: Sequence[str], into: str) -> str:
    """Fuse ``sdfg``'s arrays ``fields`` (one shape, different element types) into the new transient
    ``into``, an array of the struct ``relayout_zip_<into>`` with one member per field, named after it: a
    tasklet reads its member of the element, and writes it by reading the element and writing it back (so
    two members written in one state, which would race on the element, are refused, as is a reduction into
    one). Arguments keep their descriptors and are converted in and out member by member, one state
    each."""
    descs = {field: array_desc(sdfg, field) for field in fields}
    struct = dace.struct(f"relayout_zip_{into}", **{field: desc.dtype for field, desc in descs.items()})
    zipped = copy.deepcopy(descs[fields[0]])
    zipped.dtype, zipped.transient = struct, True
    shape = list(zipped.shape)
    zipped.set_shape(shape, strides=packed_strides(shape), total_size=product(shape))
    named = sorted(set(fields) & control_flow_reads(sdfg))
    if named:
        raise LayoutError(
            f"zip of {list(fields)}: an interstate edge or a condition reads {named}; it would read a struct member"
        )
    for state in sdfg.states():
        written = sorted({n.data for n in state.data_nodes() if n.data in descs and state.in_degree(n) > 0})
        if len(written) > 1:
            raise LayoutError(f"{state.label}: writes {written}, members of one struct element, in one state")
    sdfg.add_datadesc(into, zipped, find_new_name=False)
    io = {field: (is_read(sdfg, field), is_written(sdfg, field), fully_written(sdfg, field)) for field in fields}
    for state in sdfg.states():
        for field in fields:
            expand_direct_copies(state, field)
            copy_through_tasklets(state, field, lambda memlet: True)
            for node in [n for n in state.data_nodes() if n.data == field]:
                member_access(state, node, into, field)
    shape_text = [str(extent) for extent in shape]
    arguments = [field for field in fields if not descs[field].transient]
    for field in fields:
        if descs[field].transient:
            sdfg.remove_data(field, validate=False)
    inward = [field for field in arguments if io[field][0] or (io[field][1] and not io[field][2])]
    if inward:
        zip_in(sdfg.add_state_before(sdfg.start_block, f"zip_in_{into}"), inward, into, shape_text)
    for field in arguments:
        if io[field][1]:
            for end in exit_states(sdfg, f"zip_out_{field}"):
                zip_out(end, field, into, shape_text)
    propagation.propagate_memlets_sdfg(sdfg)
    return into


def member_access(state: SDFGState, node: nodes.AccessNode, into: str, member: str) -> None:
    """Every point access of a tasklet (Python or C++) through ``node`` moved to member ``member`` of the
    struct array ``into``: a read takes the element and picks the member, a write reads the element, sets the
    member and writes it back."""
    for edge in list(state.out_edges(node)) + list(state.in_edges(node)):
        if edge not in state.edges():
            continue
        tree = state.memlet_tree(edge)
        for leaf in list(tree.leaves()):
            reads = state.memlet_path(leaf)[0].src is node
            tasklet = leaf.dst if reads else leaf.src
            conn = leaf.dst_conn if reads else leaf.src_conn
            if not isinstance(tasklet, nodes.Tasklet) or conn is None:
                raise LayoutError(f"{state.label}: {leaf.data} reaches a struct member outside a tasklet")
            if leaf.data.wcr is not None:
                raise LayoutError(f"{state.label}: a reduction into {node.data!r} would race on its struct element")
            path = state.memlet_path(leaf)
            element = dace.Memlet(data=into, subset=copy.deepcopy(leaf.data.subset), dynamic=leaf.data.dynamic)
            code = tasklet.code.as_string
            cpp = tasklet.language is dace.Language.CPP
            struct = state.sdfg.arrays[into].dtype
            assert isinstance(struct, dace.dtypes.struct), "a zipped array holds structs"
            ctype = struct.fields[member].ctype
            if reads:
                tasklet.remove_in_connector(conn)
                tasklet.add_in_connector(f"{conn}__z")
                state.add_memlet_path(
                    state.add_read(into), *[e.dst for e in path[:-1]], tasklet, dst_conn=f"{conn}__z", memlet=element
                )
                prefix = f"const {ctype} {conn} = {conn}__z.{member};" if cpp else f"{conn} = {conn}__z.{member}"
                tasklet.code = CodeBlock(f"{prefix}\n{code}", tasklet.language)
            else:
                exits = [e.src for e in path[1:]]
                tasklet.remove_out_connector(conn)
                tasklet.add_out_connector(f"{conn}__z")
                tasklet.add_in_connector(f"{conn}__zin")
                state.add_memlet_path(tasklet, *exits, state.add_write(into), src_conn=f"{conn}__z", memlet=element)
                entries = [state.entry_node(exit_) for exit_ in reversed(exits)]
                state.add_memlet_path(
                    state.add_read(into), *entries, tasklet, dst_conn=f"{conn}__zin", memlet=copy.deepcopy(element)
                )
                if cpp:
                    store = f"{conn}__z = {conn}__zin;\n{conn}__z.{member} = {conn};"
                    tasklet.code = CodeBlock(f"{ctype} {conn};\n{code}\n{store}", tasklet.language)
                else:
                    store = f"{conn}__z = {conn}__zin\n{conn}__z.{member} = {conn}"
                    tasklet.code = CodeBlock(f"{code}\n{store}", tasklet.language)
        for old in list(tree):
            remove_path_edge(state, old)
    state.remove_node(node)


def zip_in(state: SDFGState, fields: Sequence[str], into: str, shape: Sequence[str]) -> None:
    """A map over ``shape`` copying the arguments ``fields`` into their members of ``into``: one tasklet
    writes each whole struct element, so no element of the fresh ``into`` is read before it is written."""
    params = [f"__r{d}" for d in range(len(shape))]
    at = ", ".join(params)
    state.add_mapped_tasklet(
        f"{CONVERSION}zip_in_{into}",
        {p: f"0:{extent}" for p, extent in zip(params, shape, strict=True)},
        {f"__in_{field}": dace.Memlet(f"{field}[{at}]") for field in fields},
        "\n".join(f"__z.{field} = __in_{field}" for field in fields),
        {"__z": dace.Memlet(f"{into}[{at}]")},
        external_edges=True,
    )


def zip_out(state: SDFGState, field: str, into: str, shape: Sequence[str]) -> None:
    """A map over ``shape`` copying member ``field`` of ``into`` back to argument ``field``."""
    params = [f"__r{d}" for d in range(len(shape))]
    at = ", ".join(params)
    state.add_mapped_tasklet(
        f"{CONVERSION}zip_out_{field}",
        {p: f"0:{extent}" for p, extent in zip(params, shape, strict=True)},
        {"__z": dace.Memlet(f"{into}[{at}]")},
        f"__out = __z.{field}",
        {"__out": dace.Memlet(f"{field}[{at}]")},
        external_edges=True,
    )


def zip_record(sdfg: dace.SDFG, fields: Sequence[str], into: str, outer_rank: int) -> str:
    """Fuse ``sdfg``'s arrays ``fields``, every one of one common outer shape of ``outer_rank``
    dimensions, into the new transient ``into``, a :class:`~dace.data.ContainerArray` of one
    :class:`~dace.data.Structure` with one member per field: an :class:`~dace.data.Array` of the
    field's shape suffix beyond the common outer shape, or a :class:`~dace.data.Scalar` when the
    suffix is empty. A tasklet reads and writes one member of one record element; no whole record is
    read or written, so two members written in one state stay independent. A transient source is
    removed once its accesses move into the record; an argument keeps its descriptor and is copied
    in and out member by member."""
    descs = {field: array_desc(sdfg, field) for field in fields}
    if not fields or len(set(fields)) != len(fields) or not into.isidentifier() or into in sdfg.arrays:
        raise LayoutError(f"zip of {list(fields)} into {into!r}: name one new record array")
    if outer_rank < 1 or any(len(descs[field].shape) < outer_rank for field in fields):
        raise LayoutError(f"zip of {list(fields)} into {into!r}: the outer rank {outer_rank} exceeds a source")
    for field in fields:
        if not field.isidentifier():
            raise LayoutError(f"zip of {list(fields)}: {field!r} is no member name")
    check_record_uses(sdfg, fields, outer_rank)
    record = data.Structure(
        {
            field: (
                data.Array(descs[field].dtype, list(descs[field].shape[outer_rank:]), transient=True)
                if len(descs[field].shape) > outer_rank
                else data.Scalar(descs[field].dtype)
            )
            for field in fields
        },
        f"relayout_zip_{into}",
        transient=True,
    )
    outer = tuple(descs[fields[0]].shape[:outer_rank])
    for field in fields:
        if tuple(descs[field].shape[:outer_rank]) != outer:
            raise LayoutError(
                f"zip of {list(fields)} into {into!r}: {field!r} has the outer shape "
                f"{[str(extent) for extent in descs[field].shape[:outer_rank]]}, not the common "
                f"{[str(extent) for extent in outer]}"
            )
    sdfg.add_datadesc(into, data.ContainerArray(record, outer, transient=True), find_new_name=False)
    io = {field: (is_read(sdfg, field), is_written(sdfg, field), fully_written(sdfg, field)) for field in fields}
    for state in sdfg.states():
        for field in fields:
            expand_direct_copies(state, field)
            copy_through_tasklets(state, field, lambda memlet: True)
            for node in [n for n in state.data_nodes() if n.data == field]:
                record_access(state, node, into, field, outer_rank)
    for field, (is_in, is_out, is_whole) in io.items():
        if descs[field].transient:
            sdfg.remove_data(field, validate=False)
            continue
        inner = [str(extent) for extent in descs[field].shape[outer_rank:]]
        outer_text = [str(extent) for extent in outer]
        if is_in or (is_out and not is_whole):
            record_transfer(
                sdfg.add_state_before(sdfg.start_block, f"zip_in_{field}"), field, into, field, outer_text, inner, True
            )
        if is_out:
            for end in exit_states(sdfg, f"zip_out_{field}"):
                record_transfer(end, field, into, field, outer_text, inner, False)
    propagation.propagate_memlets_sdfg(sdfg)
    return into


def check_record_uses(sdfg: dace.SDFG, fields: Sequence[str], outer_rank: int) -> None:
    """Every point access of every source fit for the record path: a tasklet at its leaf, an exact
    scalar subset, and no interstate, nested or plain-copy use; anything else is refused before
    the record is built."""
    for field in fields:
        if any(True for _ in nested_uses(sdfg, field)):
            raise LayoutError(f"zip of {list(fields)}: {field!r} flows into a nested SDFG; inline it first")
    named = sorted(set(fields) & control_flow_reads(sdfg))
    if named:
        raise LayoutError(
            f"zip of {list(fields)}: an interstate edge or a condition reads {named}; it would read a record member"
        )
    for state in sdfg.states():
        chains: set[tuple[nodes.Node, ...]] = set()
        for field in fields:
            for node in [n for n in state.data_nodes() if n.data == field]:
                for edge in list(state.out_edges(node)) + list(state.in_edges(node)):
                    if edge not in state.edges():
                        continue
                    for leaf in state.memlet_tree(edge).leaves():
                        chains.add(tuple(e.dst for e in state.memlet_path(leaf)[:-1]))
        threaded = {
            frozenset(node.map if isinstance(node, (nodes.MapEntry, nodes.MapExit)) else node for node in chain)
            for chain in chains
        }
        threaded.discard(frozenset())  # a direct access threads no scope and cannot diverge from one
        if any(a < b for a in threaded for b in threaded):
            raise LayoutError(
                f"zip of {list(fields)}: the sources thread different nested map scopes in {state.label}; "
                "thread the same scopes or split the point accesses before zipping a record"
            )
    for field in fields:
        for state in sdfg.states():
            for node in [n for n in state.data_nodes() if n.data == field]:
                for edge in list(state.out_edges(node)) + list(state.in_edges(node)):
                    if edge not in state.edges():
                        continue
                    for leaf in state.memlet_tree(edge).leaves():
                        reads = state.memlet_path(leaf)[0].src is node
                        code = leaf.dst if reads else leaf.src
                        if leaf.data.wcr is not None:
                            raise LayoutError(
                                f"{state.label}: a reduction into {field!r} would race on its record element"
                            )
                        if leaf.data.other_subset is not None:
                            raise LayoutError(
                                f"{state.label}: {leaf.data} of {field!r} carries another subset; "
                                "a view of a record source is no member access"
                            )
                        if isinstance(code, nodes.AccessNode):
                            raise LayoutError(
                                f"{state.label}: {leaf.data} of {field!r} flows into {code.data!r} with no tasklet "
                                "in between; route the copy through a tasklet before zipping a record"
                            )
                        if isinstance(code, nodes.Tasklet | nodes.EntryNode | nodes.ExitNode):
                            for begin, end, _ in as_range(leaf.data.subset).ranges:
                                if str(begin) != str(end):
                                    raise LayoutError(
                                        f"{state.label}: {leaf.data} of {field!r} spans a range; split it into "
                                        "point accesses before zipping a record"
                                    )
                        else:
                            raise LayoutError(
                                f"{state.label}: {leaf.data} reaches {field!r} through a {type(code).__name__}; "
                                "a library or nested use is no record member access"
                            )


def record_access(state: SDFGState, node: nodes.AccessNode, into: str, member: str, outer_rank: int) -> None:
    """Every point access of a tasklet through ``node`` of the source ``member`` moved to member
    ``member`` of the record ``into``: a read takes the record element at the common outer indices
    and picks the member at the source's inner ones, a write stores it there; no whole record is
    read or written, so two members written in one state stay independent."""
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
            path = state.memlet_path(leaf)
            ranges = list(as_range(leaf.data.subset).ranges)
            outer, inner = ranges[:outer_rank], ranges[outer_rank:]
            at = ", ".join(str(begin) for begin, _, _ in inner)
            element = dace.Memlet(data=into, subset=subsets.Range(copy.deepcopy(outer)), dynamic=leaf.data.dynamic)
            code = tasklet.code.as_string
            cpp = tasklet.language is dace.Language.CPP
            ctype = state.sdfg.arrays[node.data].dtype.ctype
            if reads:
                tasklet.remove_in_connector(conn)
                tasklet.add_in_connector(f"{conn}__z")
                state.add_memlet_path(
                    state.add_read(into), *[e.dst for e in path[:-1]], tasklet, dst_conn=f"{conn}__z", memlet=element
                )
                access = f"{conn}__z.{member}[{at}]" if inner else f"{conn}__z.{member}"
                line = f"const {ctype} {conn} = {access};" if cpp else f"{conn} = {access}"
                tasklet.code = CodeBlock(f"{line}\n{code}", tasklet.language)
            else:
                exits = [e.src for e in path[1:]]
                tasklet.remove_out_connector(conn)
                tasklet.add_out_connector(f"{conn}__z")
                state.add_memlet_path(tasklet, *exits, state.add_write(into), src_conn=f"{conn}__z", memlet=element)
                access = f"{conn}__z.{member}[{at}]" if inner else f"{conn}__z.{member}"
                line = f"{access} = {conn};" if cpp else f"{access} = {conn}"
                declaration = f"{ctype} {conn};\n" if cpp else ""
                tasklet.code = CodeBlock(f"{declaration}{code}\n{line}", tasklet.language)
        for old in list(tree):
            remove_path_edge(state, old)
    state.remove_node(node)


def record_transfer(
    state: SDFGState, field: str, into: str, member: str, outer: Sequence[str], inner: Sequence[str], inward: bool
) -> None:
    """A map over the common outer shape and the member's own copying argument ``field`` into member
    ``member`` of ``into`` (or back): member by member, never a whole record."""
    params = [f"__r{d}" for d in range(len(outer) + len(inner))]
    ranges = {p: f"0:{extent}" for p, extent in zip(params, [*outer, *inner], strict=True)}
    outer_at = ", ".join(params[: len(outer)])
    inner_at = ", ".join(params[len(outer) :])
    at = ", ".join(params)
    if inward:
        state.add_mapped_tasklet(
            f"{CONVERSION}zip_in_{field}",
            ranges,
            {"__inp": dace.Memlet(f"{field}[{at}]")},
            f"__z.{member}[{inner_at}] = __inp" if inner else f"__z.{member} = __inp",
            {"__z": dace.Memlet(f"{into}[{outer_at}]")},
            external_edges=True,
        )
    else:
        state.add_mapped_tasklet(
            f"{CONVERSION}zip_out_{field}",
            ranges,
            {"__z": dace.Memlet(f"{into}[{outer_at}]")},
            f"__out = __z.{member}[{inner_at}]" if inner else f"__out = __z.{member}",
            {"__out": dace.Memlet(f"{field}[{at}]")},
            external_edges=True,
        )
