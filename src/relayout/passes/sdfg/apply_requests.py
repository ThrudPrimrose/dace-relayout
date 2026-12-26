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

import copy
from collections.abc import Callable

import dace
import numpy as np
from dace import data, nodes
from dace.sdfg import propagation

from relayout.layout import IndexMap
from relayout.ops import (
    ArraySpec,
    Cast,
    DigitOperation,
    Precision,
    Requests,
    Unzip,
    UnzipComplex,
    Zip,
    ZipComplex,
    complex_parts,
    run,
)
from ordered_set import OrderedSet
from relayout.passes.sdfg.pack_mpi_buffers import MpiBuffer, pack_mpi_buffers
from relayout.passes.sdfg.relayout_array import relayout_array
from relayout.passes.sdfg.split_complex import COMPONENT, complex_arrays, split_complex, with_copies
from relayout.passes.sdfg.unzip_array import unzip_array
from relayout.passes.sdfg.zip_complex import zip_complex
from relayout.passes.sdfg.zip_arrays import zip_arrays
from relayout.passes.sdfg.common import LayoutError, array_desc
from relayout.passes.sdfg.placement import Laid
from relayout.passes.sdfg.rewrite_accesses import Kept, bridge, isolate, kept_uses
from relayout.passes.single_node import unapplied

__all__ = ["SdfgCast", "apply_requests"]


#: Callback injected into :func:`apply_requests` to apply a floating-point precision cast on an SDFG.
#: Takes ``(sdfg, array_name, precision, convert)`` and returns the working array name.
type SdfgCast = Callable[[dace.SDFG, str, Precision, bool], str]


def element(dtype: dace.typeclass) -> str | None:
    """The numpy name of ``dtype``; None for an opaque C type (e.g. ``MPI_Request``), which has none."""
    if isinstance(dtype, dace.dtypes.opaque):
        return None
    name: str = np.dtype(dtype.as_numpy_dtype()).name
    return name


def apply_requests(
    sdfg: dace.SDFG, requests: Requests, convert: bool = True, *, cast: SdfgCast | None = None
) -> dict[str, str]:
    """Apply single-node layout, cast, zip, and unzip ``requests`` to ``sdfg`` in place.

    :param sdfg: Target DaCe SDFG mutated in place.
    :param requests: Validated :class:`~relayout.ops.Requests` specifying operations, ``resident`` arrays,
        ``keep_layout`` boundaries, and optional ``schedule_cleanup``.
    :param convert: If ``True``, convert non-resident arguments at program entry/exit; if ``False``, assume
        laid-out arguments are passed directly by the caller. An argument that ``zip`` or ``unzip`` regroups is
        always converted, so ``False`` refuses it (a complex array split into its parts is passed as them).
    :param cast: Optional callback implementing SDFG precision casts (required if ``requests`` contains a ``Cast``).
    :return: Mapping from each cast or laid-out array name to its working container name in ``sdfg``. An array
        ``unzip`` or ``unzip_complex`` splits has two containers and no entry: its parts are the names of the
        ``unzip``, or :func:`~relayout.ops.complex_parts` of the array.
    :raises LayoutError: If any request operation is unsupported, a ``cast`` lacks a callback, ``resident`` names no
        argument the request lays out and leaves whole, ``keep_layout`` names no node, or ``convert=False`` meets a
        regrouped argument.
    """

    refusal = unapplied(requests)
    if refusal is not None:
        raise LayoutError(refusal)
    needs_callback = (
        "a cast request needs a cast callback: pass one (the relocated relayout SDFG cast adapter) or drop the request"
    )
    if any(isinstance(op, Cast) for op in requests.operations) and cast is None:
        raise LayoutError(needs_callback)

    laid_out = {op.array for op in requests.operations if isinstance(op, DigitOperation)}
    arguments = {name for name, desc in sdfg.arrays.items() if not desc.transient}
    regrouped = {op.array for op in requests.operations if isinstance(op, Unzip)}
    regrouped |= {name for op in requests.operations if isinstance(op, Zip) for name in op.arrays}
    wrong = [name for name in requests.resident if name not in (laid_out & arguments) - regrouped]
    if wrong:
        raise LayoutError(
            f"resident {wrong} are no laid-out arguments of {sdfg.name!r} the request leaves whole (laid out: "
            f"{sorted(laid_out)}, zipped or unzipped: {sorted(regrouped)})"
        )
    in_parts = {
        op.array
        for op in requests.operations
        if isinstance(op, Unzip) and op.array in arguments and splits_complex(sdfg, {}, op)
    }
    converted = sorted((regrouped & arguments) - in_parts)
    if converted and not convert:
        raise LayoutError(f"zip or unzip converts the arguments {converted}; convert=False cannot pass them laid out")
    present = OrderedSet[str]([])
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

    state = requests.run([spec(name, desc) for name, desc in arrays().items()])

    def split_apart(names: list[str]) -> None:
        """Refuse a split of an array that a ``keep_layout`` node takes: it changes the node's interior."""
        named = kept_uses(sdfg, names, requests.keep_layout)
        if named:
            raise LayoutError(f"keep_layout {named} touch {names}, which the request splits into parts")

    working: dict[str, str] = {}
    stacked: dict[str, int] = {}  # a zipped array's field dimension, which its unzip splits along by default
    for op in requests.operations:
        if isinstance(op, UnzipComplex):
            names = list(op.arrays) if op.arrays is not None else complex_arrays(sdfg)
            sources = {working.pop(n, n): complex_parts(n) for n in names}
            split_apart(list(sources))
            split_complex(sdfg, with_copies(sdfg, sources), op.compute.value, () if convert else tuple(sources))
            continue
        if isinstance(op, ZipComplex):
            names = list(op.arrays) if op.arrays is not None else part_pairs(sdfg)
            zip_complex(sdfg, {name: complex_parts(name) for name in names})
            continue
        if splits_complex(sdfg, working, op):
            assert isinstance(op, Unzip)
            source = working.pop(op.array, op.array)
            split_apart([source])
            split_complex(sdfg, with_copies(sdfg, {source: op.into}), passed=() if convert else (source,))
            continue
        if isinstance(op, Cast):
            if cast is None:  # refused above; the local guard narrows the callback for the type checkers
                raise LayoutError(needs_callback)
            source = working.get(op.array, op.array)
            original = copy.deepcopy(array_desc(sdfg, source))  # the callback may retype it in place
            kept = isolate(sdfg, source, original, requests.keep_layout)
            working[op.array] = cast(sdfg, source, op.to, convert and op.array not in requests.resident)
            keep_precision(sdfg, kept, original, op)
            shape = [str(extent) for extent in original.shape]
            bridge(kept, working[op.array], shape, Laid(IndexMap.identity(shape)))
        elif isinstance(op, Zip):
            fields = [working.pop(name, name) for name in op.arrays]
            zip_arrays(sdfg, fields, op.into, op.dim, keep=requests.keep_layout)
            if not isinstance(sdfg.arrays[op.into].dtype, dace.struct):
                stacked[op.into] = len(sdfg.arrays[op.into].shape) - 1 if op.dim is None else op.dim
        elif isinstance(op, Unzip):
            source = working.pop(op.array, op.array)  # a cast array splits as cast
            last = len(sdfg.arrays[source].shape) - 1
            dim = stacked.pop(op.array, last) if op.dim is None else op.dim
            split_apart([source])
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


def spec(name: str, desc: data.Data) -> ArraySpec:
    """The request's view of array ``name``: a complex array is the native struct ``(re, im)``."""
    if desc.dtype in COMPONENT:
        return ArraySpec(name, len(desc.shape), members=("re", "im"), native=True, element=element(desc.dtype))
    return ArraySpec(name, len(desc.shape), element=element(desc.dtype))


def part_pairs(sdfg: dace.SDFG) -> list[str]:
    """The complex arrays a default ``zip_complex`` makes of ``sdfg``'s arrays (:meth:`~relayout.ops.ZipComplex.chosen`)."""
    # a part may be an array or a scalar
    specs = [spec(name, desc) for name, desc in sdfg.arrays.items() if name.endswith(("_re", "_im"))]
    return sorted(ZipComplex().chosen(run((), specs, None, sdfg.name)))


def splits_complex(sdfg: dace.SDFG, working: dict[str, str], op: object) -> bool:
    """Whether ``op`` is an unzip of a complex array into its real and imaginary part."""
    if not isinstance(op, Unzip) or op.dim is not None:
        return False
    return sdfg.arrays[working.get(op.array, op.array)].dtype in COMPONENT


def keep_precision(sdfg: dace.SDFG, kept: list[Kept], original: data.Array, op: Cast) -> None:
    """Refuse the cast when it reached a ``keep_layout`` node: its transient (isolated before the cast) and, for a
    nested SDFG, the array behind its connector must still have the original element type."""
    for item in kept:
        types = [sdfg.arrays[item.transient].dtype]
        if isinstance(item.node, nodes.NestedSDFG):
            connectors = {e.dst_conn for e in item.state.in_edges(item.node) if e.data.data == item.transient}
            connectors |= {e.src_conn for e in item.state.out_edges(item.node) if e.data.data == item.transient}
            types += [item.node.sdfg.arrays[c].dtype for c in sorted(connectors)]
        if any(t != original.dtype for t in types):
            raise LayoutError(
                f"cast of {op.array!r} to {op.to.value} reached {item.node.label!r} in keep_layout: the cast callback "
                f"changed its element type ({', '.join(str(t) for t in types)}, original {original.dtype})"
            )
