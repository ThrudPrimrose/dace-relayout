# Copyright 2026 ETH Zurich and the relayout authors.
"""A request's operations carried out on an SDFG: ``cast``, ``zip`` and ``unzip`` in program order, then
every array a digit operation touched laid out (:func:`~relayout.passes.sdfg.relayout_array.relayout_array`)
and the MPI buffers packed once all are.
"""

from collections.abc import Callable

import dace
import numpy as np
from dace import data
from dace.sdfg import propagation

from relayout.ops import ArraySpec, Cast, DigitOperation, Precision, Requests, Unzip, Zip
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
    and the program converts none). Returns the name each requested array is now worked on. A
    request the caller must carry out in part is refused (:func:`~relayout.passes.single_node.unapplied`).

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
            working[op.array] = cast(sdfg, working.get(op.array, op.array), op.to, convert)
        elif isinstance(op, Zip):
            zip_arrays(sdfg, [working.pop(name, name) for name in op.arrays], op.into, op.dim)
            if not isinstance(sdfg.arrays[op.into].dtype, dace.struct):
                stacked[op.into] = len(sdfg.arrays[op.into].shape) - 1 if op.dim is None else op.dim
        elif isinstance(op, Unzip):
            source = working.pop(op.array, op.array)  # a cast array splits as cast
            last = len(sdfg.arrays[source].shape) - 1
            dim = stacked.pop(op.array, last) if op.dim is None else op.dim
            unzip_array(sdfg, source, op.into, dim)
    laid_out = {op.array for op in requests.operations if isinstance(op, DigitOperation)}
    pending: list[MpiBuffer] = []
    for name in sorted(laid_out):
        target = working.get(name, name)
        shape = [str(extent) for extent in arrays()[target].shape]
        working[name] = relayout_array(sdfg, target, state.layout(name, shape), pending, convert)
    pack_mpi_buffers(pending)
    propagation.propagate_memlets_sdfg(sdfg)
    return working
