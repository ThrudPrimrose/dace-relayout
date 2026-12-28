# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lay out one array of an SDFG by an index map.

The descriptor becomes the row-major buffer of the layout extents. Every access follows:

- A point access reads the physical cell.
- A range stays exact on permuted and padded axes. A cut or renumbered axis is taken whole.
- Arrays that a nested SDFG receives get the same layout.
- A library node absorbs a permutation by its rule (:mod:`relayout.rules`) or refuses it by name.

A transient is laid out in place. An argument keeps its descriptor and converts into ``laid_<name>`` and back
(:func:`~relayout.passes.sdfg.rewrite_accesses.move_array`). With ``convert=False`` the caller passes the laid-out
buffer. Nodes named in ``keep`` keep the original layout inside.
"""

from collections.abc import Collection

import dace
from dace.sdfg import propagation

from relayout.layout import IndexMap
from relayout.passes.sdfg.common import array_desc, laid_name, laid_out_descriptor
from relayout.passes.sdfg.pack_mpi_buffers import MpiBuffer, pack_mpi_buffers
from relayout.passes.sdfg.placement import Laid
from relayout.passes.sdfg.rewrite_accesses import expand_direct_copies, move_array

__all__ = ["relayout_array"]


def relayout_array(
    sdfg: dace.SDFG,
    name: str,
    layout: IndexMap,
    pending: list[MpiBuffer] | None = None,
    convert: bool = True,
    keep: Collection[str] = (),
) -> str:
    """Lay array ``name`` out by ``layout``. Returns the name the program now uses.

    A converted argument becomes ``laid_<name>``. Without ``pending``, MPI buffers are packed at once. With
    ``pending``, the caller packs them and propagates the memlets once after the last array. ``keep`` names nodes
    that keep the original layout.
    """
    desc = array_desc(sdfg, name)
    if layout.is_identity():
        return name
    in_place = desc.transient or not convert
    for state in sdfg.states():  # while the descriptor still has the logical shape
        expand_direct_copies(state, name)
    laid = name if in_place else laid_name(name)
    laid_desc = laid_out_descriptor(desc, layout, transient=desc.transient)
    if in_place:
        sdfg.arrays[name] = laid_desc
    else:
        laid_desc.transient = True
        sdfg.add_datadesc(laid, laid_desc)
    own = [] if pending is None else pending
    move_array(sdfg, name, laid, Laid(layout), own, convert=convert, rank=len(desc.shape), keep=keep, original=desc)
    if pending is None:
        pack_mpi_buffers(own)
        propagation.propagate_memlets_sdfg(sdfg)
    return laid
