# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A request's operations carried out on an SDFG: ``cast``, ``zip`` and ``unzip`` in program order, then
every array a digit operation touched laid out (:func:`~relayout.passes.sdfg.relayout_array.relayout_array`)
and the MPI buffers packed once all are. ``convert`` says whether the program converts its arguments in and out
(default) or the caller passes them laid out; ``requests.resident`` names the arguments that are passed laid out
whatever ``convert`` says, and ``requests.keep_layout`` the nested SDFGs and library nodes that keep the
original layout inside (:func:`~relayout.passes.sdfg.rewrite_accesses.bridge`). With ``requests.schedule_cleanup``
the schedule is then cleaned up (:func:`~relayout.passes.sdfg.canonicalize_schedule.canonicalize_schedule`).
"""

from collections.abc import Callable

import dace
import numpy as np
from dace import data, nodes
from dace.sdfg import propagation

from relayout.ops import ArraySpec, Cast, DigitOperation, Precision, Requests, Unzip, Zip
from relayout.ordered import OrderedSet
from relayout.passes.sdfg.pack_mpi_buffers import MpiBuffer, pack_mpi_buffers
from relayout.passes.sdfg.relayout_array import relayout_array
from relayout.passes.sdfg.unzip_array import unzip_array
from relayout.passes.sdfg.zip_arrays import zip_arrays
from relayout.passes.sdfg.common import LayoutError
from relayout.passes.single_node import unapplied

__all__ = ["SdfgCast", "apply_requests"]


#: The cast a caller injects into :func:`apply_requests` for an SDFG: the SDFG, the current working
#: array name, the requested precision and ``convert``, returning the working array name. It has the
#: behavior of the relocated relayout SDFG cast adapter (FP-Arena's floating-point type change), which
#: relayout no longer ships.
type SdfgCast = Callable[[dace.SDFG, str, Precision, bool], str]


def apply_requests(
    sdfg: dace.SDFG, requests: Requests, convert: bool = True, *, cast: SdfgCast | None = None
) -> dict[str, str]:
    """Carry ``requests``' operations out on ``sdfg`` (single node): ``cast`` (the ``cast`` callback,
    the relocated relayout SDFG cast adapter), ``zip`` and ``unzip`` (:func:`zip_arrays`,
    :func:`unzip_array`) in program order, so a cast before a zip makes a struct of the cast types;
    then every array a digit operation touched is laid out as the operations leave it
    (:func:`relayout_array`; without ``convert`` the caller passes every laid-out argument laid out,
    and the program converts none, and an argument in ``requests.resident`` is passed laid out whatever
    ``convert`` says). The nested SDFGs and library nodes in ``requests.keep_layout`` keep the original
    layout inside, converted around them. With ``requests.schedule_cleanup``, the maps and loops are then tiled to
    the layout's blocks and ordered by stride, the laid-out arrays' unit-stride axes innermost. Returns the name
    each requested array is now worked on. A request the caller must carry out in part is refused
    (:func:`~relayout.passes.single_node.unapplied`).

    A ``resident`` name that no digit operation lays out, and a ``keep_layout`` name that is no nested SDFG or
    library node of ``sdfg``, are refused before any operation mutates it.

    A request containing ``cast`` and no callback is refused before any request operation mutates
    the SDFG; requests without one neither need nor import the callback and retain their results."""

    refusal = unapplied(requests)
    if refusal is not None:
        raise LayoutError(refusal)
    needs_callback = (
        "a cast request needs a cast callback: pass one (the relocated relayout SDFG cast adapter) or drop the request"
    )
    if any(isinstance(op, Cast) for op in requests.operations) and cast is None:
        raise LayoutError(needs_callback)

    if requests.keep_layout and any(isinstance(op, Cast) for op in requests.operations):
        raise LayoutError(
            f"keep_layout {list(requests.keep_layout)} with a cast: the cast callback changes every access, the kept "
            "nodes' included, so they would read the cast type; cast without keep_layout or drop the cast"
        )
    laid_out = {op.array for op in requests.operations if isinstance(op, DigitOperation)}
    unlaid = [name for name in requests.resident if name not in laid_out]
    if unlaid:
        raise LayoutError(f"resident {unlaid} are no laid-out arrays of the request (laid out: {sorted(laid_out)})")
    present = OrderedSet[str]()
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.NestedSDFG):
            present.add(node.sdfg.name)
        elif isinstance(node, nodes.LibraryNode):
            present.add(node.label)
    absent = [name for name in requests.keep_layout if name not in present]
    if absent:
        raise LayoutError(f"keep_layout {absent} match no nested SDFG or library node of {sdfg.name!r}")

    def arrays() -> dict[str, data.Array]:
        return {n: d for n, d in sdfg.arrays.items() if isinstance(d, data.Array) and not isinstance(d, data.View)}

    state = requests.run(
        [
            ArraySpec(name, len(desc.shape), element=np.dtype(desc.dtype.as_numpy_dtype()).name)
            for name, desc in arrays().items()
        ]
    )
    working: dict[str, str] = {}
    stacked: dict[str, int] = {}  # a zipped array's field dimension, which its unzip splits along by default
    for op in requests.operations:
        if isinstance(op, Cast):
            if cast is None:  # refused above; the local guard narrows the callback for the type checkers
                raise LayoutError(needs_callback)
            working[op.array] = cast(
                sdfg, working.get(op.array, op.array), op.to, convert and op.array not in requests.resident
            )
        elif isinstance(op, Zip):
            zip_arrays(sdfg, [working.pop(name, name) for name in op.arrays], op.into, op.dim)
            if not isinstance(sdfg.arrays[op.into].dtype, dace.struct):
                stacked[op.into] = len(sdfg.arrays[op.into].shape) - 1 if op.dim is None else op.dim
        elif isinstance(op, Unzip):
            source = working.pop(op.array, op.array)  # a cast array splits as cast
            last = len(sdfg.arrays[source].shape) - 1
            dim = stacked.pop(op.array, last) if op.dim is None else op.dim
            unzip_array(sdfg, source, op.into, dim)
    pending: list[MpiBuffer] = []
    for name in sorted(laid_out):
        target = working.get(name, name)
        shape = [str(extent) for extent in arrays()[target].shape]
        working[name] = relayout_array(
            sdfg,
            target,
            state.layout(name, shape),
            pending,
            convert and name not in requests.resident,
            requests.keep_layout,
        )
    pack_mpi_buffers(pending)
    propagation.propagate_memlets_sdfg(sdfg)
    if requests.schedule_cleanup:
        from relayout.passes.sdfg.canonicalize_schedule import canonicalize_schedule  # extended only

        canonicalize_schedule(sdfg, {working[name] for name in laid_out})
    return working
