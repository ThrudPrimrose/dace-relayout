# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lay out one array of a Python function by an index map.

One rewrite serves permute, block, split, pad and shuffle. :mod:`relayout.passes.sdfg.relayout_array` is the SDFG
counterpart.
"""

import ast

from relayout.layout import IndexMap
from relayout.passes.py.common import (
    add_entry,
    arguments,
    ensure_numpy,
    keep_sizes,
    kernel,
    laid_name,
    statement,
    tuple_text,
)
from relayout.passes.py.pack_mpi_buffers import MpiBuffer, pack_mpi_buffers
from relayout.passes.py.placement import Laid
from relayout.passes.py.rewrite_accesses import move_array, rewrite_accesses

__all__ = ["relayout_array"]


def relayout_array(
    tree: ast.Module,
    name: str,
    layout: IndexMap,
    function: str | None = None,
    pending: list[MpiBuffer] | None = None,
    convert: bool = True,
) -> str:
    """Lay array ``name`` out by ``layout``. Returns the name the function now uses.

    ``function`` None means the only function. A local keeps ``name``. An argument gets ``laid_<name>`` with loops
    at entry and exit. With ``convert`` False the caller passes it laid out, and it keeps ``name``. Dead cells hold
    zeros. Without ``pending``, the MPI buffers are packed at once.
    """
    if layout.is_identity():
        return name
    func = kernel(tree, function)
    ensure_numpy(tree)
    layout = layout.with_shape(keep_sizes(func, name, layout.shape))
    own: list[MpiBuffer] = [] if pending is None else pending
    if not convert and name in arguments(func):
        add_entry(func, rewrite_accesses(func, name, name, Laid(layout), layout.shape, own))
        if pending is None:
            pack_mpi_buffers(func, own)
        return name
    laid = laid_name(name) if name in arguments(func) else name
    extents = tuple_text(layout.extents())

    def allocate(dtype: str) -> list[ast.stmt]:
        return [statement(f"{laid} = np.zeros({extents}, dtype={dtype})")]

    move_array(func, name, laid, Laid(layout), layout.shape, allocate, own)
    if pending is None:
        pack_mpi_buffers(func, own)
    return laid
