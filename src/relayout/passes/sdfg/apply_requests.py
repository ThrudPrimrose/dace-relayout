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
from collections.abc import Callable, Mapping, Sequence

import dace
import numpy as np
from dace import data, nodes
from dace.sdfg import propagation

from relayout.layout import IndexMap
from relayout.ops import (
    ArraySpec,
    Cast,
    ComplexCompute,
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
from relayout.passes.sdfg.split_complex import COMPONENT, split_complex, with_copies
from relayout.passes.sdfg.unzip_array import unzip_array
from relayout.passes.sdfg.zip_complex import WHOLE, zip_complex
from relayout.passes.sdfg.zip_arrays import zip_arrays
from relayout.passes.sdfg.common import LayoutError, array_desc
from relayout.passes.sdfg.placement import Laid
from relayout.passes.sdfg.rewrite_accesses import Kept, bridge, isolate, kept_uses, nested_uses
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
    :return: Mapping from each cast, laid-out or ``zip_complex``ed array name to its working container name in ``sdfg``.
        An array ``unzip`` or ``unzip_complex`` splits has no entry: its parts are the names of the ``unzip``, or
        :func:`~relayout.ops.complex_parts` of the array, each with an entry when it is cast. A cast of a complex
        array that a later operation splits is carried out on its parts.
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
        if isinstance(op, Unzip) and op.array in arguments and splits_complex(op, sdfg.arrays)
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

    working: dict[str, str] = {}  # the container of each array the operations made or moved; any other is its own
    gone: set[str] = set()  # the containers replaced: an argument stays in the program for its conversions
    named: set[str] = set()  # the arrays the result names
    stacked: dict[str, int] = {}  # a zipped array's field dimension, which its unzip splits along by default
    waiting: dict[str, Cast] = {}  # the casts of complex arrays, which name the type of their parts

    def take(name: str) -> str:
        """The container of array ``name``, which the operation replaces."""
        container = working.pop(name, name)
        gone.add(container)
        return container

    def store(name: str, container: str) -> None:
        working[name] = container
        gone.discard(container)

    def current() -> dict[str, data.Data]:
        """The arrays as the operations so far leave them, by the name a request gives them."""
        name_of = {container: name for name, container in working.items()}
        views = {name for name, desc in sdfg.arrays.items() if isinstance(desc, data.View)}
        return {str(name_of.get(c, c)): desc for c, desc in sdfg.arrays.items() if c not in gone | views}

    def convert_type(op: Cast) -> None:
        if cast is None:  # refused above; the local guard narrows the callback for the type checkers
            raise LayoutError(needs_callback)
        source = take(op.array)
        inside = [
            name
            for child, inner in nested_uses(sdfg, source)
            if child.name not in requests.keep_layout
            for name in kept_uses(child, [inner], requests.keep_layout)
        ]
        if inside:
            raise LayoutError(f"cast of {op.array!r} reaches {inside} in keep_layout inside another nested SDFG")
        original = copy.deepcopy(array_desc(sdfg, source))  # the callback may retype it in place
        kept = isolate(sdfg, source, original, requests.keep_layout)
        store(op.array, cast(sdfg, source, op.to, convert and op.array not in requests.resident))
        named.add(op.array)
        keep_precision(sdfg, kept, original, op)
        shape = [str(extent) for extent in original.shape]
        bridge(kept, working[op.array], shape, Laid(IndexMap.identity(shape)))

    def split_parts(into: Mapping[str, Sequence[str]], compute: ComplexCompute = ComplexCompute.REAL) -> None:
        """The complex arrays ``into`` as their parts, which take the cast that waits for the whole."""
        passed = () if convert else tuple(working.get(name, name) for name in into)
        sources = with_copies(sdfg, {working.get(name, name): into[name] for name in into}, compute)
        split_apart(list(sources))
        name_of = {container: name for name, container in working.items()}
        for source, parts in split_complex(sdfg, sources, compute, passed).items():
            name = name_of.get(source, source)
            take(name)
            stacked.pop(name, None)
            for part in parts:
                store(part, part)
            if name in waiting:
                to = waiting.pop(name).to
                for part in parts:
                    convert_type(Cast(part, to))

    for op in requests.operations:
        if isinstance(op, UnzipComplex):
            whole = [name for name, desc in current().items() if desc.dtype in COMPONENT]
            split_parts({name: complex_parts(name) for name in op.arrays or sorted(whole)}, op.compute)
        elif isinstance(op, ZipComplex):
            pairs = {}
            for name in op.arrays or part_pairs(current()):
                parts = [take(part) for part in complex_parts(name)]
                store(name, zip_container(sdfg, name, parts[0]))
                named.add(name)
                pairs[working[name]] = parts
            zip_complex(sdfg, pairs)
        elif isinstance(op, Cast):
            if current()[op.array].dtype in COMPONENT:
                waiting[op.array] = op
            else:
                convert_type(op)
        elif isinstance(op, Zip):
            fields = [take(name) for name in op.arrays]
            zip_arrays(sdfg, fields, op.into, op.dim, keep=requests.keep_layout)
            store(op.into, op.into)
            if not isinstance(sdfg.arrays[op.into].dtype, dace.struct):
                stacked[op.into] = len(sdfg.arrays[op.into].shape) - 1 if op.dim is None else op.dim
        elif isinstance(op, Unzip) and op.array not in stacked and splits_complex(op, current()):
            split_parts({op.array: op.into})
        elif isinstance(op, Unzip):
            source = take(op.array)  # a cast array splits as cast
            last = len(sdfg.arrays[source].shape) - 1
            dim = stacked.pop(op.array, last) if op.dim is None else op.dim
            split_apart([source])
            unzip_array(sdfg, source, op.into, dim)
            for part in op.into:
                store(part, part)
            if op.array in waiting:
                to = waiting.pop(op.array).to
                waiting.update({part: Cast(part, to) for part in op.into})
    for op in waiting.values():
        convert_type(op)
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
    return {name: working[name] for name in sorted(named | laid_out) if name in working}


def spec(name: str, desc: data.Data) -> ArraySpec:
    """The request's view of array ``name``: a complex array is the native struct ``(re, im)``."""
    if desc.dtype in COMPONENT:
        return ArraySpec(name, len(desc.shape), members=("re", "im"), native=True, element=element(desc.dtype))
    return ArraySpec(name, len(desc.shape), element=element(desc.dtype))


def part_pairs(arrays: Mapping[str, data.Data]) -> list[str]:
    """The complex arrays a default ``zip_complex`` makes of ``arrays`` (:meth:`~relayout.ops.ZipComplex.chosen`)."""
    # a part may be an array or a scalar
    specs = [spec(name, desc) for name, desc in arrays.items() if name.endswith(("_re", "_im"))]
    return sorted(ZipComplex().chosen(run((), specs, None, "zip_complex")))


def zip_container(sdfg: dace.SDFG, name: str, part: str) -> str:
    """Where the zip of ``part`` and its twin is stored: in ``name``, unless an argument of that name has the type the
    parts had before a cast; it keeps its conversions into the parts and back, and the zip takes a new name."""
    whole = WHOLE.get(sdfg.arrays[part].dtype)
    if whole is None or name not in sdfg.arrays or sdfg.arrays[name].dtype == whole:
        return name
    return str(sdfg._find_new_name(f"{name}_{whole.to_string()}"))


def splits_complex(op: Unzip, arrays: Mapping[str, data.Data]) -> bool:
    """Whether ``op`` splits a complex array of ``arrays`` into its real and imaginary part."""
    return op.dim is None and arrays[op.array].dtype in COMPONENT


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
