# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unblock arrays: each blocked (outer, inner) dimension pair merged back into one, ``outer*factor + inner``,
the inverse of blocking.
"""

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import dace
import sympy
from dace.transformation import pass_pipeline as ppl

from relayout.passes.sdfg.common import (
    SymbolicLike,
    array_desc,
    as_basic,
    as_expr,
    as_range,
    rewrite_control_flow,
    simplified,
)
from relayout.passes.sdfg.rewrite_accesses import nested_uses, rewrite_subscripts

__all__ = ["UnblockDimensions"]


@dataclass
class UnblockDimensions(ppl.Pass):
    """``unblock_map``: ``{array_name: (masks, factors)}`` -- the same mapping the Block transform used; length equals the original (unblocked) rank."""

    def __init__(self, unblock_map: dict[str, tuple[list[bool], list[int]]], verbose: bool = False) -> None:
        self.unblock_map = unblock_map
        self.verbose = verbose

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors | ppl.Modifies.InterstateEdges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def inner_slot(self, masks: list[bool], d: int) -> int:
        """Appended-inner-dimension index for original masked dimension ``d``."""
        return len(masks) + sum(1 for m in masks[:d] if m)

    def recover_extent(self, blocked_dim: SymbolicLike, factor: int) -> sympy.Basic:
        """Invert Block's per-dimension division to recover the original extent: unwraps ``int_ceil``/``int_floor(E, factor)`` to ``E`` exactly, falling back to ``count * factor`` for a folded integer count."""
        expr = dace.symbolic.pystr_to_symbolic(blocked_dim)
        if (
            type(expr).__name__ in ("int_ceil", "int_floor")
            and len(expr.args) == 2
            and dace.symbolic.simplify(as_expr(expr.args[1]) - factor) == 0
        ):
            return as_basic(expr.args[0])
        return simplified(as_expr(expr) * factor)

    def unblocked_shape(
        self, blocked_shape: Sequence[SymbolicLike], masks: list[bool], factors: list[int]
    ) -> list[SymbolicLike]:
        new_shape: list[SymbolicLike] = []
        for d, m in enumerate(masks):
            if m:
                new_shape.append(self.recover_extent(blocked_shape[d], factors[d]))
            else:
                new_shape.append(blocked_shape[d])
        return new_shape

    def unblocked_subset(self, subset: dace.subsets.Range, masks: list[bool], factors: list[int]) -> dace.subsets.Range:
        ranges = list(subset.ranges)
        expected = len(masks) + sum(1 for m in masks if m)
        if len(ranges) != expected:
            raise ValueError(
                f"UnblockDimensions: subset rank {len(ranges)} != expected blocked rank {expected} for masks {masks}"
            )

        # Merge (outer, inner) -> outer*factor + inner; over-approximates for multi-tile outer ranges (not a form Block emits).
        new_ranges = []
        for d, m in enumerate(masks):
            if not m:
                new_ranges.append(ranges[d])
                continue
            ob, oe, os = ranges[d]
            ib, ie, iss = ranges[self.inner_slot(masks, d)]
            factor = factors[d]
            # (i//f)*f + i%f -> i (symbols nonnegative).
            new_b = simplified(as_expr(ob) * factor + as_expr(ib))
            new_e = simplified(as_expr(oe) * factor + as_expr(ie))
            new_ranges.append((new_b, new_e, iss))
        return dace.subsets.Range(new_ranges)

    def replace_array(self, sdfg: dace.SDFG, arr_name: str, new_shape: list[SymbolicLike]) -> None:
        datadesc = copy.deepcopy(array_desc(sdfg, arr_name))
        sdfg.remove_data(arr_name, validate=False)
        sdfg.add_array(
            name=arr_name,
            shape=new_shape,
            dtype=datadesc.dtype,
            transient=datadesc.transient,
            storage=datadesc.storage,
            lifetime=datadesc.lifetime,
            alignment=datadesc.alignment,
            debuginfo=datadesc.debuginfo,
            find_new_name=False,
        )

    def replace_array_recursive(self, sdfg: dace.SDFG, arr_name: str, masks: list[bool], factors: list[int]) -> None:
        shape = array_desc(sdfg, arr_name).shape  # a nested array states its own, in its own symbols
        self.replace_array(sdfg, arr_name, self.unblocked_shape(shape, masks, factors))
        for nsdfg, inner in nested_uses(sdfg, arr_name):
            self.replace_array_recursive(nsdfg, inner, masks, factors)

    def replace_memlets_recursive(self, sdfg: dace.SDFG, arr_name: str, masks: list[bool], factors: list[int]) -> None:
        for state in sdfg.states():
            for edge in state.edges():
                if (
                    edge.data is not None
                    and edge.data.data != arr_name
                    and edge.data.other_subset is not None
                    and any(isinstance(n, dace.nodes.AccessNode) and n.data == arr_name for n in (edge.src, edge.dst))
                ):
                    # The other side of a copy keeps its own subset; one that indexes ``arr_name`` would need unblocking
                    raise NotImplementedError(f"UnblockDimensions: a copy into '{arr_name}' named after its source.")
                if edge.data is not None and edge.data.data == arr_name:
                    new_subset = self.unblocked_subset(as_range(edge.data.subset), masks, factors)
                    # keep wcr: reduction still accumulates.
                    edge.data = dace.memlet.Memlet(
                        data=edge.data.data,
                        subset=new_subset,
                        other_subset=edge.data.other_subset,
                        wcr=edge.data.wcr,
                        wcr_nonatomic=edge.data.wcr_nonatomic,
                        dynamic=edge.data.dynamic,
                    )
        for nsdfg, inner in nested_uses(sdfg, arr_name):
            self.replace_memlets_recursive(nsdfg, inner, masks, factors)

    def replace_control_flow_recursive(
        self, sdfg: dace.SDFG, arr_name: str, masks: list[bool], factors: list[int]
    ) -> None:
        expected = len(masks) + sum(1 for m in masks if m)

        def merge_indices(indices: list[str]) -> list[str]:
            if len(indices) != expected:
                raise ValueError(
                    f"UnblockDimensions: '{arr_name}' is accessed with {len(indices)} indices, "
                    f"expected its blocked rank {expected} for masks {masks}"
                )
            return [
                f"({indices[d]}) * {factors[d]} + ({indices[self.inner_slot(masks, d)]})" if m else indices[d]
                for d, m in enumerate(masks)
            ]

        rewrite_control_flow(sdfg, lambda text: rewrite_subscripts(text, arr_name, arr_name, merge_indices))
        for nsdfg, inner in nested_uses(sdfg, arr_name):
            self.replace_control_flow_recursive(nsdfg, inner, masks, factors)

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int:
        for arr_name, (masks, factors) in self.unblock_map.items():
            arr = sdfg.arrays[arr_name]
            expected = len(masks) + sum(1 for m in masks if m)
            if len(arr.shape) != expected:
                raise ValueError(
                    f"UnblockDimensions: array '{arr_name}' has rank {len(arr.shape)}, expected blocked "
                    f"rank {expected} for masks {masks}"
                )
            self.replace_array_recursive(sdfg, arr_name, masks, factors)
            self.replace_memlets_recursive(sdfg, arr_name, masks, factors)
            self.replace_control_flow_recursive(sdfg, arr_name, masks, factors)
        return 0
