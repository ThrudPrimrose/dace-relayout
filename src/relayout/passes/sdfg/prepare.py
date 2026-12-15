# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The SDFG in the form the layout passes read best: tiled loops over blocked arrays untiled, canonicalized,
nested SDFGs receiving whole arrays, no views but those a library node reads, implicit copies explicit.
"""

from relayout.flavour import extended_only

extended_only("relayout.passes.sdfg.prepare")

import dace
from dace import data
from dace.transformation.interstate.expand_nested_sdfg_inputs import ExpandNestedSDFGInputs
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.remove_views import RemoveViews

from relayout.passes.sdfg.common import LayoutError
from relayout.passes.sdfg.untile_blocked_loops import UntileBlockedLoops

__all__ = ["prepare"]


def prepare(sdfg: dace.SDFG, target: str = "cpu") -> dace.SDFG:
    """``sdfg`` in the form the rewrite reads best, in place: tiled loops and blocked arrays untiled,
    canonicalized (loops become maps), nested SDFGs receiving whole arrays, no views but those a
    library node reads, implicit copies explicit; a non-packed array is refused. A top-level argument's
    strides are the caller's, so a non-packed one is refused before anything changes; every other array is
    checked after the passes, which may re-lay it out."""
    arguments = [(name, desc) for name, desc in sdfg.arrays.items() if not desc.transient]
    refuse_unpacked(arguments)
    UntileBlockedLoops().apply_pass(sdfg, {})
    canonicalize(sdfg, target=target, validate=True)
    sdfg.apply_transformations_repeated(ExpandNestedSDFGInputs)
    RemoveViews().apply_pass(sdfg, {})
    InsertExplicitCopies().apply_pass(sdfg, {})
    refuse_unpacked([(name, desc) for _, name, desc in sdfg.arrays_recursive()])
    sdfg.validate()
    return sdfg


def refuse_unpacked(arrays: list[tuple[str, data.Data]]) -> None:
    """Raise for the first array of ``arrays`` whose strides are neither packed C nor packed Fortran order."""
    for name, desc in arrays:
        if not isinstance(desc, data.Array) or isinstance(desc, (data.View, data.ContainerArray)):
            continue
        if not (desc.is_packed_c_strides() or desc.is_packed_fortran_strides()):
            raise LayoutError(f"{name!r} has strides {desc.strides} over {desc.shape}; lay out packed arrays only")
