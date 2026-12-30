# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bring an SDFG into the form the layout passes read.

Tiled loops over blocked arrays are untiled and the SDFG is canonicalized. Nested SDFGs get whole arrays. Views stay
only where a library node reads them. Implicit copies become explicit.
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
    """Prepare ``sdfg`` in place for the rewrite.

    A non-packed array is refused. An argument with non-packed strides is refused before anything changes, because
    the caller owns them. Other arrays are checked after the passes.
    """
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
    """Raise for the first array that is neither packed C nor packed Fortran order."""
    for name, desc in arrays:
        if not isinstance(desc, data.Array) or isinstance(desc, (data.View, data.ContainerArray)):
            continue
        if not (desc.is_packed_c_strides() or desc.is_packed_fortran_strides()):
            raise LayoutError(f"{name!r} has strides {desc.strides} over {desc.shape}; lay out packed arrays only")
