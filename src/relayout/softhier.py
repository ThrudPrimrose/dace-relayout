# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Map a laid-out array onto SoftHier HBM nodes with ``dace.placement.Placement``.

SoftHier places an array's shares on its HBM nodes by a per-dimension block-cyclic map,
``node = (i // block) % nodes``, and keeps an element at its local row-major offset within the
share. This module turns a relayout ``IndexMap`` (the physical layout the passes produced) into
that placement, so the same layout can be run on the Alloy SoftHier backend with its HBM
channels chosen explicitly.

Only constant physical extents are mapped; a symbolic extent raises rather than guessing a
block boundary. The placement is a pure description: it does not move data or require Alloy.
"""

from collections.abc import Callable, Sequence

from relayout.expr import eval_index
from relayout.flavour import extended_only

extended_only("relayout.softhier")

from dace import placement
from relayout.layout import IndexMap

__all__ = ["block_cyclic", "placement_for"]

#: Elements per HBM block: a 64 B burst of complex128 is one element, so this is a page, not a burst.
DEFAULT_BLOCK = 1024


def block_cyclic(extents: Sequence[int], axis: int, block: int, nodes: int) -> placement.Placement:
    """Build a per-dimension block-cyclic placement over ``nodes`` shares along ``axis``.

    :param extents: Physical buffer extents, outermost first.
    :param axis: Physical axis distributed across HBM nodes (all other axes stay local).
    :param block: Block size in elements along ``axis``.
    :param nodes: Number of HBM nodes.
    :return: DaCe :class:`~dace.placement.Placement` descriptor.
    :raises ValueError: If ``axis`` is out of bounds or ``block``/``nodes`` are non-positive.
    """
    if not 0 <= axis < len(extents):
        raise ValueError(f"axis {axis} is outside the {len(extents)} physical dimensions")
    if block < 1 or nodes < 1:
        raise ValueError("block and nodes must be positive")
    node_map = node_lambda(axis, block, nodes, len(extents))
    return placement.Placement(nodes, placement.SymbolicLambda(node_map))


def node_lambda(axis: int, block: int, nodes: int, ndim: int) -> Callable[..., int]:
    """A lambda with one named parameter per physical axis; ``SymbolicLambda`` traces its signature."""
    if ndim == 1:
        return lambda i0: (i0 // block) % nodes
    if ndim == 2:
        return lambda i0, i1: (i0 // block) % nodes if axis == 0 else (i1 // block) % nodes
    if ndim == 3:
        return lambda i0, i1, i2: ((i0, i1, i2)[axis] // block) % nodes
    if ndim == 4:
        return lambda i0, i1, i2, i3: ((i0, i1, i2, i3)[axis] // block) % nodes
    if ndim == 5:
        return lambda i0, i1, i2, i3, i4: ((i0, i1, i2, i3, i4)[axis] // block) % nodes
    if ndim == 6:
        return lambda i0, i1, i2, i3, i4, i5: ((i0, i1, i2, i3, i4, i5)[axis] // block) % nodes
    raise ValueError(f"placement supports 1-6 physical dimensions, got {ndim}")


def placement_for(index_map: IndexMap, axis: int, block: int = DEFAULT_BLOCK, nodes: int = 4) -> placement.Placement:
    """Build a static block-cyclic SoftHier HBM placement for a laid-out array.

    :param index_map: Physical :class:`~relayout.layout.IndexMap` with constant extents.
    :param axis: Physical axis distributed across HBM nodes.
    :param block: Block size in elements (defaults to :data:`DEFAULT_BLOCK`).
    :param nodes: Number of HBM nodes.
    :return: DaCe :class:`~dace.placement.Placement` descriptor.
    :raises ValueError: If any physical extent in ``index_map`` is symbolic.
    """
    extents: list[int] = []
    for extent in index_map.extents():
        try:
            extents.append(int(eval_index(extent, {}, "placement_for")))
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"placement_for: symbolic extent {extent!r} is not a static placement") from error
    return block_cyclic(extents, axis, block, nodes)
