# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``zip``: arrays of one shape fused into one new transient, stacked along a new dimension (one element
type) or as an array of structs with one member per array (different element types).

With an outer rank, a block record: sources of one common outer shape fused into one
:class:`~dace.data.ContainerArray` of :class:`~dace.data.Structure`, an array member per source with a shape
beyond the outer rank and a scalar member per source without one. In both struct forms a tasklet reads and
writes one member of one element, never a whole element.
"""

import copy
from collections.abc import Collection, Sequence

import dace
from dace import data, nodes, subsets, symbolic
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
)
from relayout.passes.sdfg.placement import Field
from relayout.passes.sdfg.rewrite_accesses import (
    expand_direct_copies,
    kept_uses,
    move_array,
    nested_uses,
)
from relayout.passes.sdfg.unzip_array import remove_replaced, reroute, store_where_assigned

__all__ = ["zip_arrays"]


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
    stacked along a new dimension at ``dim`` (None: last, so ``into[..., k]`` is ``fields[k]``), the inverse of
    :func:`unzip_array`. Arguments keep their descriptors and are converted in and out (:func:`move_array`).
    Different element types make a struct array instead, ``outer_rank`` a block record (see the module). The
    nested SDFGs and library nodes in ``keep`` keep the field's own array
    (:func:`~relayout.passes.sdfg.rewrite_accesses.bridge`), which only the stacked form has a boundary for."""
    named = kept_uses(sdfg, fields, keep)
    if named and (outer_rank is not None or len({sdfg.arrays[field].dtype for field in fields}) != 1):
        raise LayoutError(
            f"zip of {list(fields)} into a struct: keep_layout {named} touch a field; zip arrays of one type"
        )
    if outer_rank is not None:
        return zip_record(sdfg, fields, into, outer_rank)
    descs = [array_desc(sdfg, field) for field in fields]
    shapes = {tuple(str(extent) for extent in desc.shape) for desc in descs}
    if len(shapes) != 1:
        raise LayoutError(f"zip of {list(fields)}: the arrays must share one shape")
    if len({desc.dtype for desc in descs}) != 1:
        if dim is not None:
            raise LayoutError(
                f"zip of {list(fields)}: arrays of different element types make a struct, which has no dim"
            )
        return zip_scalar_struct(sdfg, fields, into)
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


def zip_scalar_struct(sdfg: dace.SDFG, fields: Sequence[str], into: str) -> str:
    """The struct array ``into`` of the struct ``relayout_zip_<into>``, one member per field, named after it.
    Two members written in one state are refused, as DaCe sees two unordered writes of one element, and so is
    a reduction into a member."""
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
                member_access(state, node, into, field, len(shape))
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
                member_transfer(end, field, into, shape_text, [], False)
    propagation.propagate_memlets_sdfg(sdfg)
    return into


def member_access(state: SDFGState, node: nodes.AccessNode, into: str, member: str, outer_rank: int) -> None:
    """Every point access of a tasklet through ``node`` moved to member ``member`` of the element of ``into`` at
    the first ``outer_rank`` indices, the rest indexing the member. ``node`` becomes one access node of
    ``into``, so a write still runs before the reads of it."""
    record = isinstance(state.sdfg.arrays[into], data.ContainerArray)
    ctype = state.sdfg.arrays[node.data].dtype.ctype
    access = state.add_access(into)
    for edge in state.all_edges(node):
        for leaf in list(state.memlet_tree(edge).leaves()):
            reads = state.memlet_path(leaf)[0].src is node
            tasklet = leaf.dst if reads else leaf.src
            conn = leaf.dst_conn if reads else leaf.src_conn
            if not isinstance(tasklet, nodes.Tasklet) or conn is None:
                raise LayoutError(f"{state.label}: {leaf.data} reaches a struct member outside a tasklet")
            if leaf.data.wcr is not None:
                raise LayoutError(f"{state.label}: a reduction into {node.data!r} would race on its struct element")
            ranges = list(as_range(leaf.data.subset).ranges)
            if any(not symbolic.equal_valued(begin, end) for begin, end, _ in ranges[:outer_rank]):
                raise LayoutError(
                    f"{state.label}: {tasklet.label!r} takes the range {leaf.data}; give it point accesses"
                )
            inner = ", ".join(str(begin) for begin, _, _ in ranges[outer_rank:])
            element = dace.Memlet(
                data=into,
                subset=subsets.Range(copy.deepcopy(ranges[:outer_rank])),
                # a dynamic output is a pointer to the element, through which the other members stay untouched
                dynamic=leaf.data.dynamic or not (reads or record),
            )
            code = tasklet.code.as_string
            cpp = tasklet.language is dace.Language.CPP
            arrow = "->" if cpp and not reads and not record else "."
            cell = f"{conn}__z{arrow}{member}" + (f"[{inner}]" if inner else "")
            if reads:
                tasklet.remove_in_connector(conn)
                tasklet.add_in_connector(f"{conn}__z")
                code = f"const {ctype} {conn} = {cell};\n{code}" if cpp else f"{conn} = {cell}\n{code}"
            else:
                tasklet.remove_out_connector(conn)
                tasklet.add_out_connector(f"{conn}__z")
                if not cpp:
                    code = store_where_assigned(code, conn, f"{cell} = {conn}")
                elif leaf.data.dynamic:  # C++ code writes a dynamic output through a pointer
                    code = f"{ctype}* {conn} = &{cell};\n{code}"
                else:
                    code = f"{ctype} {conn};\n{code}\n{cell} = {conn};"
            tasklet.code = CodeBlock(code, tasklet.language)
            reroute(state, leaf, node, access, element, f"{conn}__z")
    remove_replaced(state, node)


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


def zip_record(sdfg: dace.SDFG, fields: Sequence[str], into: str, outer_rank: int) -> str:
    """The block record ``into`` (see the module), refused before anything changes where an access has no
    record form (:func:`check_record_uses`)."""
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
                member_access(state, node, into, field, outer_rank)
    for field, (is_in, is_out, is_whole) in io.items():
        if descs[field].transient:
            sdfg.remove_data(field, validate=False)
            continue
        inner = [str(extent) for extent in descs[field].shape[outer_rank:]]
        outer_text = [str(extent) for extent in outer]
        if is_in or (is_out and not is_whole):
            start = sdfg.add_state_before(sdfg.start_block, f"zip_in_{field}")
            member_transfer(start, field, into, outer_text, inner, True)
        if is_out:
            for end in exit_states(sdfg, f"zip_out_{field}"):
                member_transfer(end, field, into, outer_text, inner, False)
    propagation.propagate_memlets_sdfg(sdfg)
    return into


def check_record_uses(sdfg: dace.SDFG, fields: Sequence[str], outer_rank: int) -> None:
    """Refuse every access of a source that is no exact point access of a tasklet."""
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
                for edge in state.all_edges(node):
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
                for edge in state.all_edges(node):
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
                        if isinstance(code, nodes.Tasklet) and code.language is dace.Language.CPP:
                            if leaf.data.dynamic and not reads:
                                raise LayoutError(
                                    f"{state.label}: C++ tasklet {code.label!r} writes {field!r} conditionally; "
                                    "a record member is stored by value"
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


def member_transfer(
    state: SDFGState, field: str, into: str, outer: Sequence[str], inner: Sequence[str], inward: bool
) -> None:
    """A map copying argument ``field`` into its member of ``into`` (``inward``) or back."""
    params = [f"__r{d}" for d in range(len(outer) + len(inner))]
    ranges = {p: f"0:{extent}" for p, extent in zip(params, [*outer, *inner], strict=True)}
    element = {"__z": dace.Memlet(f"{into}[{', '.join(params[: len(outer)])}]")}
    value = {"__value": dace.Memlet(f"{field}[{', '.join(params)}]")}
    cell = f"__z.{field}" + (f"[{', '.join(params[len(outer) :])}]" if inner else "")
    state.add_mapped_tasklet(
        f"{CONVERSION}zip_{'in' if inward else 'out'}_{field}",
        ranges,
        value if inward else element,
        f"{cell} = __value" if inward else f"__value = {cell}",
        element if inward else value,
        external_edges=True,
    )
