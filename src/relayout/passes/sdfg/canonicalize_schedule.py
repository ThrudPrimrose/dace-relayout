# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The schedule after a layout: maps and loops re-tiled to the blocks their arrays are cut into, untiled where a
layout merged the blocks back, and reordered so the innermost parameter walks the unit-stride axis.

A layout rewrites accesses, not loops: a map over ``j`` reading an array blocked by 4 reads
``A[j // 4, j % 4]``. :func:`canonicalize_schedule` tiles such a map by 4 (``j = 4*j_o + j``, the inner
``j`` in ``[0, 4)``) so the access is ``A[j_o, j]``; a tiled map whose accesses read only
``4*j_o + j`` (an unblocked array) merges its two parameters back into one; then dace's
``MinimizeAccessStrides`` orders every perfect map and loop nest by stride. A sequential loop (a
``LoopRegion`` from 0 by 1) whose body reads its variable ``v`` as ``v // 4``, ``v % 4`` or plainly is
strip-mined the same way, into a loop over ``v_o`` around a loop over ``v`` in ``[0, 4)``: dace's ``LoopTiling``
with both loops normalized, so ``v // 4`` reads ``v_o``. Padding moves no index, so it needs nothing here.

Before the stride ordering, a map that accesses a laid-out array (``laid_out``) gets the parameter that walks that
array's new unit-stride (last) axis as its innermost parameter: the layout was chosen for that axis, so where
the stride ordering sees a tie (another array unit-stride along another parameter) the layout decides.

:func:`canonicalize_schedule` is the one entry point: tiling and the unit-stride ordering run in one worklist over the
maps (a tiling revisits only the maps it created or changed), the loops are tiled in one sweep before it.
"""

from collections.abc import Collection, Iterable, Iterator

from relayout.flavour import extended_only

extended_only("relayout.passes.sdfg.canonicalize_schedule")

import dace
import sympy
from dace import nodes, subsets, symbolic
from dace.sdfg.graph import Edge
from dace.properties import CodeBlock
from relayout.passes.sdfg.common import as_expr, as_range
from dace.sdfg.state import BreakBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation.dataflow.map_collapse import MapCollapse
from dace.transformation.dataflow.map_dim_shuffle import MapDimShuffle
from dace.transformation.dataflow.strip_mining import StripMining
from dace.transformation.interstate.loop_tiling import LoopTiling
from dace.transformation.interstate.loop_to_map import build_lift_context, live_after_loop
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.normalization.normalize_loops_and_maps import NormalizeLoopsAndMaps
from dace.transformation.passes.canonicalize.normalization.substitute_iterator import replace_iterator
from dace.transformation.passes.minimize_access_strides import MinimizeAccessStrides

from ordered_set import OrderedSet

__all__ = ["block_widths", "canonicalize_schedule", "loop_width", "tile_by_block", "tile_loop"]


def leaf_edges(state: SDFGState, entry: nodes.MapEntry) -> list[Edge[dace.Memlet]]:
    """The point accesses inside ``entry``'s scope: memlets into or out of a node that is no scope node."""
    scope = state.scope_subgraph(entry)
    return [
        e
        for e in scope.edges()
        if not e.data.is_empty() and not isinstance(e.dst, nodes.EntryNode) and not isinstance(e.src, nodes.ExitNode)
    ]


#: A memlet's ``%``: dace's ``CMod`` (C's, the dividend's sign), or sympy's ``Mod``. A block offset is never negative,
#: so the two agree on every index this pass rewrites.
MODULOS = (symbolic.CMod, sympy.Mod)
#: dace's integer divisions, by the name their functions print: ``py_floor`` (Python's ``//``) and ``int_floor`` (C's
#: truncating ``/``). A block offset is never negative, so they agree on every index this pass rewrites.
FLOORS = ("py_floor", "__int_floor", "int_floor")


def widths_of(expressions: Iterable[sympy.Basic], names: Collection[str]) -> dict[str, int]:
    """Each name in ``names`` that some expression reads as ``name // b`` or ``name % b``, with one constant ``b``
    across all of them."""
    widths = {name: OrderedSet[int]([]) for name in names}
    for expression in expressions:
        for atom in expression.atoms(sympy.Function, sympy.Mod):
            if (isinstance(atom, MODULOS) or type(atom).__name__ in FLOORS) and len(atom.args) == 2:
                base, width = atom.args
                if str(base) in widths and isinstance(width, sympy.Integer):
                    widths[str(base)].add(int(width))
    return {name: next(iter(ws)) for name, ws in widths.items() if len(ws) == 1}


def block_widths(state: SDFGState, entry: nodes.MapEntry) -> dict[str, int]:
    """Each parameter of ``entry`` that :func:`tile_by_block` can tile (from 0 by 1) and some access reads
    as ``p // b`` or ``p % b``, with one constant ``b`` across them (a plain use of ``p`` becomes ``b*p_o + p``
    when tiled and is no obstacle)."""
    params = [
        p for p, (begin, _, step) in zip(entry.map.params, entry.map.range, strict=True) if begin == 0 and step == 1
    ]
    expressions = (
        sympy.sympify(bounds[0]) for edge in leaf_edges(state, entry) for bounds in as_range(edge.data.subset).ranges
    )
    scope = [n.map for n in state.scope_subgraph(entry).nodes() if isinstance(n, nodes.MapEntry)]
    taken = taken_names(state) | enclosing_params(state, entry) | {p for inner in scope for p in inner.params}
    return {p: w for p, w in widths_of(expressions, params).items() if not {f"{p}_o", f"tile_{p}"} & taken}


def taken_names(block: ControlFlowBlock) -> set[str]:
    """The names a block index new in ``block`` must not take: the program's symbols and arrays, and the variables of
    the loops around ``block``."""
    sdfg = block.sdfg
    assigned = {name for edge in sdfg.all_interstate_edges() for name in edge.data.assignments}
    return {*sdfg.symbols, *sdfg.arrays, *assigned, *enclosing_loop_variables(block)}


def enclosing_params(state: SDFGState, entry: nodes.MapEntry) -> set[str]:
    """The parameters of the maps around ``entry`` (a tiled parameter's block index ``p_o`` among them)."""
    scopes = state.scope_dict()
    out: set[str] = set()
    outer = scopes[entry]
    while isinstance(outer, nodes.MapEntry):
        out.update(outer.map.params)
        outer = scopes[outer]
    return out


def multiple_of(expression: sympy.Basic, width: int) -> bool:
    """Whether ``expression``, a polynomial in integer map parameters, is a multiple of ``width``."""
    expression = sympy.expand(expression)
    if expression == 0:
        return True
    symbols = sorted(expression.free_symbols, key=str)
    if not symbols:
        return isinstance(expression, sympy.Integer) and int(expression) % width == 0
    try:
        poly = sympy.Poly(expression, *symbols)
    except sympy.PolynomialError:
        return False
    return all(isinstance(c, sympy.Integer) and int(c) % width == 0 for c in poly.coeffs())


def simplify_blocks(expression: sympy.Basic, inner: sympy.Symbol, width: int) -> sympy.Basic:
    """``expression`` with ``(width*q + inner) // width`` as ``q`` and ``(width*q + inner) % width`` as ``inner``,
    knowing ``0 <= inner < width``: ``q`` is the block index of a tile, or 0 where dace moved the block index out of
    the floor. The parameters are integers, whether or not their symbols say so, and a symbol is matched by name
    (dace's symbols carry their declaration's assumptions, so one made here need not equal the memlet's)."""
    by_name = {str(symbol): symbol for symbol in expression.free_symbols if isinstance(symbol, sympy.Symbol)}
    inner = by_name.get(str(inner), inner)
    replacements = {}
    for atom in expression.atoms(sympy.Function, sympy.Mod):
        if len(atom.args) != 2 or atom.args[1] != width:
            continue
        blocks = atom.args[0] - inner
        if not multiple_of(blocks, width):
            continue
        if isinstance(atom, MODULOS):
            replacements[atom] = inner
        elif type(atom).__name__ in FLOORS:
            replacements[atom] = sympy.expand(blocks / width)
    return expression.xreplace(replacements)


def simplified(subset: subsets.Subset | None, inner: sympy.Symbol, width: int) -> subsets.Range:
    """``subset`` with its blocks read off (:func:`simplify_blocks`)."""
    return subsets.Range(
        [tuple(simplify_blocks(sympy.sympify(v), inner, width) for v in r) for r in as_range(subset).ranges]
    )


def tile_by_block(sdfg: dace.SDFG, state: SDFGState, entry: nodes.MapEntry, param: str, width: int) -> nodes.MapEntry:
    """Tile ``entry``'s ``param`` by ``width``: an outer map over ``param_o`` (the block index) around an
    inner one over ``param`` (the position in the block), so ``param // width`` is ``param_o`` and
    ``param % width`` is ``param``. Returns the outer map's entry."""
    begin, _, step = entry.map.range[entry.map.params.index(param)]
    if begin != 0 or step != 1:
        raise ValueError(f"{entry.map.label}: {param!r} runs from {begin} by {step}; a tile starts at 0 by 1")
    StripMining.apply_to(
        sdfg,
        options={"dim_idx": entry.map.params.index(param), "tile_size": width, "skew": True, "new_dim_prefix": "tile"},
        map_entry=entry,
    )
    tile = f"tile_{param}"
    outer_entry = state.entry_node(entry)
    if not isinstance(outer_entry, nodes.MapEntry) or tile not in outer_entry.map.params:
        raise ValueError(f"{entry.map.label}: StripMining left no tile map around it")
    k = outer_entry.map.params.index(tile)
    _, end, _ = outer_entry.map.range[k]
    block = f"{param}_o"
    outer_entry.map.params[k] = block
    ranges = list(outer_entry.map.range.ranges)
    ranges[k] = (0, symbolic.int_ceil(as_expr(end) + 1, width) - 1, 1)
    outer_entry.map.range = dace.subsets.Range(ranges)
    state.replace(tile, f"{width}*{block}")
    inner = symbolic.symbol(param)
    for edge in leaf_edges(state, outer_entry):
        edge.data.subset = simplified(edge.data.subset, inner, width)
    return outer_entry


def block_params(entry: nodes.MapEntry) -> list[tuple[sympy.Symbol, int]]:
    """``(param, width)`` for each parameter of ``entry`` that iterates ``0:width``, a constant block."""
    out = []
    for param, (begin, end, step) in zip(entry.map.params, entry.map.range, strict=True):
        width = sympy.sympify(as_expr(end)) + 1
        if begin == 0 and step == 1 and width.is_Integer:
            out.append((symbolic.symbol(param), int(width)))
    return out


def simplify_tiles(sdfg: dace.SDFG) -> None:
    """Every point access through a tile (``width*q + inner``, the inner in ``0:width``) read as its block index and
    offset: ``(width*q + inner) // width`` is ``q``, ``% width`` is ``inner``."""
    for state in sdfg.states():
        for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
            for inner, width in block_params(entry):
                for edge in leaf_edges(state, entry):
                    edge.data.subset = simplified(edge.data.subset, inner, width)


def untile(sdfg: dace.SDFG) -> int:
    """Merge a tile back into one parameter: a map over ``inner`` in ``0:width`` directly inside a map
    over ``outer`` in ``0:count``, both used only as ``width*outer + inner`` (an unblocked array), become
    one map over ``0:width*count``. Returns the number merged."""
    merged = 0
    for state in sdfg.states():
        scopes = state.scope_dict()
        for inner_entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]:
            outer_entry = scopes[inner_entry]
            if (
                not isinstance(outer_entry, nodes.MapEntry)
                or len(inner_entry.map.params) != 1
                or len(outer_entry.map.params) != 1
            ):
                continue
            (outer_name,), (inner_name,) = outer_entry.map.params, inner_entry.map.params
            (o_begin, o_end, o_step), (i_begin, i_end, i_step) = outer_entry.map.range[0], inner_entry.map.range[0]
            width = sympy.sympify(as_expr(i_end)) + 1
            if not (o_begin == 0 and i_begin == 0 and o_step == 1 and i_step == 1 and width.is_Integer):
                continue
            flat = sympy.Symbol(inner_name, integer=True, nonnegative=True)
            rewritten, ok = [], True
            for edge in leaf_edges(state, inner_entry):
                ranges = []
                for r in as_range(edge.data.subset).ranges:
                    # Matched by name: the memlet's symbols carry their declaration's assumptions.
                    values = [sympy.sympify(v) for v in r]
                    by_name = {str(sym): sym for v in values for sym in v.free_symbols if isinstance(sym, sympy.Symbol)}
                    outer = by_name.get(outer_name, symbolic.symbol(outer_name))
                    inner = by_name.get(inner_name, symbolic.symbol(inner_name))
                    # A blocked access reads the tile's block and offset (``// width``, ``% width``) and keeps it.
                    blocks = [simplify_blocks(v, inner, int(width)) for v in values]
                    ranges.append(tuple(v.subs(int(width) * outer + inner, flat) for v in blocks))
                names = {outer_name, inner_name}
                if any(sym is not flat and str(sym) in names for r in ranges for v in r for sym in v.free_symbols):
                    ok = False
                    break
                rewritten.append((edge, ranges))
            uses = [n for n in state.scope_subgraph(inner_entry).nodes() if isinstance(n, nodes.CodeNode)]
            if not ok or any({outer_name, inner_name} & n.free_symbols for n in uses):
                continue
            # not applicable where the outer map holds more than the inner one
            if not MapCollapse.can_be_applied_to(state.sdfg, outer_map_entry=outer_entry, inner_map_entry=inner_entry):
                continue
            for edge, ranges in rewritten:
                edge.data.subset = dace.subsets.Range(ranges)
            count = sympy.sympify(as_expr(o_end)) + 1
            MapCollapse.apply_to(state.sdfg, outer_map_entry=outer_entry, inner_map_entry=inner_entry)
            collapsed = next(
                n.map
                for n in state.nodes()
                if isinstance(n, nodes.MapEntry) and n.map.params == [outer_name, inner_name]
            )
            collapsed.params = [inner_name]
            collapsed.range = dace.subsets.Range([(0, int(width) * count - 1, 1)])
            merged += 1
            break
    return merged


def unit_stride_params(state: SDFGState, entry: nodes.MapEntry, laid_out: set[str]) -> set[str]:
    """The parameters of ``entry`` that index the last (unit-stride) axis of a ``laid_out`` array with coefficient
    one, in the map's own accesses and in those of the nested SDFGs inside it."""
    params = set(entry.map.params)
    found: set[str] = set()

    def visit(begin: object, rename: dict[str, sympy.Basic]) -> None:
        # By name: a symbol carries its declaration's assumptions, so one made here need not equal the memlet's.
        expression = sympy.sympify(begin)
        expression = sympy.expand(
            expression.xreplace({sym: rename[str(sym)] for sym in expression.free_symbols if str(sym) in rename})
        )
        by_name = {str(sym): sym for sym in expression.free_symbols}
        for name in params & set(by_name):
            if expression.coeff(by_name[name]) == 1:
                found.add(name)

    def visit_nested(sdfg: dace.SDFG, arrays: set[str], rename: dict[str, sympy.Basic]) -> None:
        for edge, _ in sdfg.all_edges_recursive():
            memlet = edge.data
            if isinstance(memlet, dace.Memlet) and memlet.data in arrays and isinstance(memlet.subset, subsets.Range):
                visit(memlet.subset.ranges[-1][0], rename)

    for edge in leaf_edges(state, entry):
        if edge.data.data in laid_out:
            visit(as_range(edge.data.subset).ranges[-1][0], {})
    for node in state.scope_subgraph(entry).nodes():
        if isinstance(node, nodes.NestedSDFG):
            inner = {e.dst_conn for e in state.in_edges(node) if e.data.data in laid_out}
            inner |= {e.src_conn for e in state.out_edges(node) if e.data.data in laid_out}
            rename = {k: sympy.sympify(v) for k, v in node.symbol_mapping.items()}
            visit_nested(node.sdfg, inner - {None}, rename)
    return found


def shuffle_unit_stride(state: SDFGState, entry: nodes.MapEntry, laid_out: set[str]) -> bool:
    """Make the parameter that walks a laid-out array's unit-stride axis the innermost one of ``entry``, when
    exactly one parameter of the map does; returns whether the map was reordered."""
    found = unit_stride_params(state, entry, laid_out)
    if len(found) != 1:
        return False
    (param,) = found
    if entry.map.params[-1] == param:
        return False
    order = [p for p in entry.map.params if p != param] + [param]
    MapDimShuffle.apply_to(state.sdfg, map_entry=entry, options={"parameters": order}, verify=False)
    return True


def loop_expressions(loop: LoopRegion) -> Iterator[sympy.Basic]:
    """What ``loop``'s body reads its variable through: the memlet bounds of its states and the interstate
    assignments and conditions that name it."""
    var = loop.loop_variable
    for state in loop.states():
        for edge in state.edges():
            if not edge.data.is_empty():
                for bounds in as_range(edge.data.subset).ranges:
                    yield sympy.sympify(bounds[0])
    for edge in loop.all_interstate_edges(recursive=True):
        for text in [*edge.data.assignments.values(), edge.data.condition.as_string]:
            if var in text:
                yield symbolic.pystr_to_symbolic(text)


def enclosing_loop_variables(block: ControlFlowBlock) -> OrderedSet[str]:
    """The variables of the loops around ``block``."""
    out = OrderedSet[str]([])
    outer = block.parent_graph
    while isinstance(outer, ControlFlowRegion):
        if isinstance(outer, LoopRegion):
            out.add(outer.loop_variable)
        outer = outer.parent_graph
    return out


def loop_width(loop: LoopRegion) -> int | None:
    """The block width :func:`tile_loop` can tile ``loop`` by: it runs from 0 by 1 and its body reads its variable
    as ``v // b`` or ``v % b`` with one constant ``b``; ``None`` otherwise, when it holds a ``break``, which would
    leave one tile only, or when its variable is read after it, which would see the position in the last tile."""
    var = loop.loop_variable
    if not var or loop.inverted:
        return None
    if any(isinstance(jump, BreakBlock) for jump in loop_analysis.loop_jumps(loop)):
        return None
    stride, end = loop_analysis.get_loop_stride(loop), loop_analysis.get_loop_end(loop)
    if loop_analysis.get_init_assignment(loop) != 0 or stride != 1 or end is None:
        return None
    inside = {region.loop_variable for region in loop.all_control_flow_regions() if isinstance(region, LoopRegion)}
    maps = [n.map for state in loop.states() for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    if f"{var}_o" in taken_names(loop) | inside | {p for m in maps for p in m.params}:
        return None
    width = widths_of(loop_expressions(loop), [var]).get(var)
    if width is None or live_after_loop(build_lift_context(loop.sdfg), loop, {var}):
        return None
    return width


def tile_loop(loop: LoopRegion, width: int) -> None:
    """Tile ``loop`` over ``v`` from 0 by 1 by ``width``: dace's ``LoopTiling``, its tile loop renamed to ``v_o`` and
    normalized to step 1 (the block index), the inner loop rebased to 0 (the position in the block), so
    ``v // width`` reads ``v_o`` and ``v % width`` reads ``v``."""
    var = loop.loop_variable
    block = f"{var}_o"
    end = loop_analysis.get_loop_end(loop)
    if end is None:
        raise ValueError(f"{loop.label}: no end to tile; loop_width admits loops with one")
    extent = as_expr(end) + 1
    LoopTiling.apply_to(loop.sdfg, options={"tile_size": width}, loop=loop)
    tiles = loop.parent_graph
    if not isinstance(tiles, LoopRegion):
        raise ValueError(f"{loop.label}: LoopTiling left no tile loop around it")
    tiles.replace_dict({tiles.loop_variable: block})
    if not NormalizeLoopsAndMaps().normalize_loop(tiles):
        raise ValueError(f"{loop.label}: the tile loop over {block} did not normalize")
    outer, inner = symbolic.symbol(block), symbolic.symbol(var)
    replace_iterator(loop, None, var, inner + width * outer)
    loop.init_statement = CodeBlock(f"{var} = 0")
    loop.loop_condition = CodeBlock(f"{var} < min({width}, {symbolic.symstr(extent)} - {width}*{block})")
    for state in loop.states():
        for edge in state.edges():
            if not edge.data.is_empty():
                edge.data.subset = simplified(edge.data.subset, inner, width)
    for edge in loop.all_interstate_edges(recursive=True):
        edge.data.assignments = {
            k: symbolic.symstr(simplify_blocks(symbolic.pystr_to_symbolic(v), inner, width)) if var in v else v
            for k, v in edge.data.assignments.items()
        }
        if var in edge.data.condition.as_string:
            edge.data.condition = CodeBlock(
                symbolic.symstr(
                    simplify_blocks(symbolic.pystr_to_symbolic(edge.data.condition.as_string), inner, width)
                )
            )


def canonicalize_schedule(sdfg: dace.SDFG, laid_out: set[str] | None = None) -> int:
    """Tile every map and loop to the blocks its accesses read, put the unit-stride parameter of the ``laid_out``
    arrays innermost in every map accessing them, then order every perfect map and loop nest by stride; returns
    the number of maps and loops tiled."""
    while untile(sdfg):
        pass
    simplify_tiles(sdfg)
    tiled = 0
    loops = [
        (loop, width)
        for loop in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(loop, LoopRegion) and (width := loop_width(loop)) is not None
    ]
    for loop, width in loops:
        tile_loop(loop, width)
    if loops:
        sdfg.reset_cfg_list()  # the tile loops are new regions
        tiled += len(loops)
    todo = [(state, n) for state in sdfg.states() for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    todo.reverse()
    while todo:
        state, entry = todo.pop()
        widths = block_widths(state, entry)
        if widths:
            param, width = next(iter(widths.items()))
            outer = tile_by_block(state.sdfg, state, entry, param, width)
            tiled += 1
            todo += [(state, outer), (state, entry)]
        elif laid_out:
            shuffle_unit_stride(state, entry, laid_out)
    MinimizeAccessStrides().apply_pass(sdfg, {})
    return tiled
