# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
r"""Untile a tiled loop nest whose body reads an array blocked to match the tile, unblocking the array.

:class:`UntileBlockedLoops` is dace's :class:`~dace.transformation.passes.canonicalize.untile_loops.UntileLoops`
that also admits a body reading ``A[..., py_floor(i, K), ii]`` (last extent ``K``): before the
substitution it flattens that array with :class:`UnblockDimensions`, the inverse of blocking, which merges each
blocked (outer, inner) dimension pair back into one, ``outer*factor + inner``. It assumes a packed blocked
array and single-tile outer accesses; multi-tile outer accesses raise. :func:`relayout.passes.sdfg.prepare.prepare`
runs it so a hand-blocked program reaches the layout search flat.

An interstate assignment holds a whole expression, so its accesses are located structurally
(``pystr_to_symbolic`` lowers ``A[i, j]`` to :class:`~dace.symbolic.Subscript`), never by text: a greedy
``name\[(.*)\]`` over ``A[i] * B[i]`` runs to B's closing bracket. Sympy re-associates the rewritten
expression as it parses (``0.5 * (A + B)`` prints as ``0.5*A + 0.5*B``); that is accepted.
"""

import copy
from dataclasses import dataclass

from relayout.flavour import extended_only

extended_only("relayout.passes.sdfg.untile_blocked_loops")

import dace
import sympy
from dace import SDFG, symbolic
from dace.sdfg import nodes
from relayout.passes.sdfg.common import SymbolicLike, as_basic, as_expr, as_range, data_name
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.untile_loops import (
    UntileLoops,
    _iter_candidate_inners,
    _tile_size,
    diff_is_zero,
    free_symbol_names,
    memlet_bound_texts,
    reads_only_through_sum,
)

from relayout.passes.sdfg.unblock_dimensions import UnblockDimensions

__all__ = ["UntileBlockedLoops"]


#: ``{array: (masks, factors)}`` for :class:`UnblockDimensions`.
BlockedArrays = dict[str, tuple[list[bool], list[int]]]


def is_unit_point(rng: tuple[SymbolicLike, SymbolicLike, SymbolicLike], target: SymbolicLike) -> bool:
    """``True`` iff ``rng`` is the unit-stride single point ``target``."""
    lo, hi, stp = (as_expr(bound) for bound in rng)
    return bool(diff_is_zero(lo, hi) and diff_is_zero(stp, sympy.Integer(1)) and diff_is_zero(lo, as_expr(target)))


def match_block_memlet(
    sdfg: SDFG, memlet: dace.Memlet, outer_var: str, inner_var: str, K_expr: symbolic.SymbolicType, K_const: int
) -> tuple[list[bool], list[int]] | None:
    """``(masks, factors)`` unblocking ``memlet``'s array if it reads ``A[..., py_floor(i, K), ii]`` with the last
    extent ``K`` and no leading axis naming ``i`` or ``ii``; else ``None``."""
    arr = sdfg.arrays.get(data_name(memlet))
    ranges = as_range(memlet.subset).ranges
    rank = len(ranges)
    if arr is None or rank < 2 or len(arr.shape) != rank:
        return None
    ii_sym = symbolic.pystr_to_symbolic(inner_var)
    if not is_unit_point(ranges[rank - 1], ii_sym) or not diff_is_zero(
        as_expr(arr.shape[rank - 1]), sympy.Integer(K_const)
    ):
        return None
    block_index = symbolic.pystr_to_symbolic(f"py_floor({outer_var}, {symbolic.symstr(K_expr)})")
    if not is_unit_point(ranges[rank - 2], block_index):
        return None
    for rng in ranges[: rank - 2]:
        for bound in rng:
            names = free_symbol_names(str(bound))
            if outer_var in names or inner_var in names:
                return None
    return [False] * (rank - 2) + [True], [1] * (rank - 2) + [K_const]


def folded_origin(text: str, outer_var: str, K_expr: symbolic.SymbolicType) -> str:
    """``text`` with ``py_floor(i, K)`` as ``i / K``: exact for a tile origin ``i`` that is a multiple of ``K``, so
    ``K*py_floor(i, K)`` reads as ``i`` and a lone block index stays fractional (and is refused)."""
    block_index = symbolic.pystr_to_symbolic(f"py_floor({outer_var}, {symbolic.symstr(K_expr)})")
    origin = symbolic.pystr_to_symbolic(outer_var)
    expression = as_basic(symbolic.pystr_to_symbolic(text))
    return str(symbolic.symstr(sympy.expand(expression.subs(block_index, as_expr(origin) / as_expr(K_expr)))))


@dataclass(frozen=True)
class BlockedTile:
    """A loop over the points of one tile whose body reads arrays blocked to the tile."""

    points: LoopRegion
    outer_var: str
    K_expr: symbolic.SymbolicType
    arrays: BlockedArrays


def tile_memlets(points: LoopRegion) -> list[dace.Memlet]:
    """The memlets of ``points``' body that name data."""
    return [
        e.data for state in points.states() for e in state.edges() if e.data is not None and e.data.data is not None
    ]


def blocked_reads(
    points: LoopRegion, outer_var: str, K_expr: symbolic.SymbolicType, K_const: int | None, sdfg: SDFG
) -> BlockedArrays | None:
    """The arrays to unblock before every memlet of ``points`` reads the tile variables through their sum alone (none
    for arrays unblocked already, read at ``K*py_floor(i, K) + ii``); ``None`` when some memlet never does."""
    blocked: BlockedArrays = {}
    for memlet in tile_memlets(points):
        # Naming both tile variables is not enough: ``2*i + ii`` collapses to ``k`` as well.
        texts = [folded_origin(text, outer_var, K_expr) for text in memlet_bound_texts(memlet)]
        if all(reads_only_through_sum(text, outer_var, points.loop_variable) for text in texts):
            continue
        # A copy reading the array (a scalar the frontend reads it into) keeps its other side as it is.
        if K_const is None or memlet.data is None or memlet.subset is None:
            return None
        spec = match_block_memlet(sdfg, memlet, outer_var, points.loop_variable, K_expr, K_const)
        if spec is None or blocked.setdefault(memlet.data, spec) != spec:
            return None
    return blocked


def blocked_tile(outer: LoopRegion, sdfg: SDFG) -> BlockedTile | None:
    """The tile of ``outer`` to flatten, or ``None``. Every tile origin must be a multiple of ``K``, else each element
    would shift by ``start mod K``."""
    start, stride = loop_analysis.get_init_assignment(outer), loop_analysis.get_loop_stride(outer)
    tile = _tile_size(stride) if stride is not None else None
    if start is None or tile is None or symbolic.simplify(sympy.Mod(start, tile[0])) != 0:
        return None
    for points in _iter_candidate_inners(outer):
        if points.loop_variable:
            arrays = blocked_reads(points, outer.loop_variable, tile[0], tile[1], sdfg)
            if arrays is not None and unblock_is_safe(sdfg, arrays):
                return BlockedTile(points, outer.loop_variable, tile[0], arrays)
    return None


def flatten_tile(sdfg: SDFG, tile: BlockedTile) -> None:
    """Unblock ``tile``'s arrays and write each block origin ``K*py_floor(i, K)`` of its body as ``i``."""
    UnblockDimensions(unblock_map=tile.arrays).apply_pass(sdfg, {})
    for memlet in tile_memlets(tile.points):
        for subset in (memlet.subset, memlet.other_subset):
            if subset is not None:
                folded = as_range(subset)
                folded.ranges = [
                    tuple(symbolic.pystr_to_symbolic(folded_origin(str(b), tile.outer_var, tile.K_expr)) for b in r)
                    for r in folded.ranges
                ]


def unblock_is_safe(sdfg: SDFG, blocked_arrays: BlockedArrays) -> bool:
    """``True`` iff every access to every array in ``blocked_arrays`` is one ``UnblockDimensions`` can rewrite: none
    crosses a NestedSDFG boundary, reaches it through the other side of a copy, or has another rank."""
    for arr_name, spec in blocked_arrays.items():
        masks = spec[0]
        arr = sdfg.arrays.get(arr_name)
        expected = len(masks) + sum(1 for m in masks if m)
        if arr is None or len(arr.shape) != expected:
            return False
        for state in sdfg.states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG) and any(
                    e.data is not None and e.data.data == arr_name for e in state.in_edges(node) + state.out_edges(node)
                ):
                    return False
            for edge in state.edges():
                if edge.data is None or edge.data.is_empty():
                    continue
                if edge.data.data != arr_name:
                    # a copy named after its other side would index the array through ``other_subset``
                    ends = (edge.src, edge.dst)
                    if edge.data.other_subset is not None and any(
                        isinstance(n, nodes.AccessNode) and n.data == arr_name for n in ends
                    ):
                        return False
                    continue
                if edge.data.subset is None or len(as_range(edge.data.subset).ranges) != expected:
                    return False
    return True


def loop_position(sdfg: SDFG, loop: LoopRegion) -> int:
    """``loop``'s position among the control-flow regions of ``sdfg``, the same in a copy of it."""
    return next(k for k, region in enumerate(sdfg.all_control_flow_regions()) if region is loop)


class UntileBlockedLoops(UntileLoops):
    """:class:`UntileLoops` that also untiles a nest whose body reads an array blocked to match the tile
    (``A[..., py_floor(i, K), ii]`` with extent ``K``), unblocking that array in the same rewrite. The array is
    unblocked only where :class:`UntileLoops` then collapses the nest, which a copy of the SDFG decides."""

    def modifies(self) -> ppl.Modifies:
        # Descriptors: an unblocked array changes rank.
        return super().modifies() | ppl.Modifies.Descriptors

    def untile_loop(self, outer: LoopRegion, sdfg: SDFG) -> bool:
        if super().untile_loop(outer, sdfg):
            return True
        tile = blocked_tile(outer, sdfg)
        if tile is None:
            return False
        trial = copy.deepcopy(sdfg)
        trial_outer = list(trial.all_control_flow_regions())[loop_position(sdfg, outer)]
        assert isinstance(trial_outer, LoopRegion)
        trial_tile = blocked_tile(trial_outer, trial)
        assert trial_tile is not None
        flatten_tile(trial, trial_tile)
        if not super().untile_loop(trial_outer, trial):
            return False
        flatten_tile(sdfg, tile)
        return bool(super().untile_loop(outer, sdfg))
