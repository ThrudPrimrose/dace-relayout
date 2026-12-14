# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The SoftHier placement mapper: block-cyclic node ids over a laid-out array."""

import pytest
from dace import placement

from relayout.layout import IndexMap
from relayout.softhier import block_cyclic, placement_for

pytestmark = pytest.mark.extended


def node_at(place: placement.Placement, index: tuple[int, ...]) -> int:
    params = place.index_map.params
    expression = place.node_of(params)
    return int(expression.subs(dict(zip(params, index, strict=True))))


def test_block_cyclic_splits_the_fast_axis() -> None:
    place = block_cyclic((90, 4096), axis=1, block=1024, nodes=4)
    assert [node_at(place, index) for index in ((0, 0), (0, 1024), (0, 2047), (0, 2048), (3, 4095))] == [0, 1, 1, 2, 3]
    assert place.local_shape((90, 4096)) == (90, 1024)


def test_placement_for_an_identity_index_map() -> None:
    index_map = IndexMap.identity(("90", "4096"))
    place = placement_for(index_map, axis=1, block=1024, nodes=4)
    assert node_at(place, (0, 0)) == 0
    assert node_at(place, (0, 4095)) == 3
    assert place.local_shape((90, 4096)) == (90, 1024)


def test_symbolic_extent_is_refused() -> None:
    index_map = IndexMap.identity(("N", "4096"))
    with pytest.raises(ValueError, match="symbolic extent"):
        placement_for(index_map, axis=1, block=1024, nodes=4)


def test_axis_outside_the_array_is_refused() -> None:
    with pytest.raises(ValueError, match="outside"):
        block_cyclic((90, 4096), axis=2, block=1024, nodes=4)
