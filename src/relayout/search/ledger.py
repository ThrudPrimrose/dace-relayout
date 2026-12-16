# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A cost ledger read from the SDFG itself: local traffic per kernel and communication traffic per call.

The local half is :func:`relayout.search.cost.count_nest` applied to every top-level map nest: it counts
the cache blocks each access touches from the memlets, the array strides and the loop ranges, with the
layout already lowered into the SDFG. The communication half prices every MPI library node (collective or
point-to-point) from its buffer and the critical-path message formula of ``docs/mpi_cost_models.rst``.

This is a reporting prototype, not the selector: :mod:`relayout.search.assign` still consumes
``count_nest`` directly. An indirect access with no static count raises in strict mode; replay it with
``cost.replayed_blocks`` and pass the per-iteration counts as ``replay``.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import dace
from dace import nodes, symbolic
from dace.sdfg.state import SDFGState

from relayout.search.cost import LogGP, count_nest, nest_memory_time
from relayout.search.program import symbol_values

__all__ = [
    "CollectiveKind",
    "CommTraffic",
    "KernelLedger",
    "Ledger",
    "collective_kind",
    "comm_messages",
    "node_kind",
    "payload_bytes",
    "ranks_of",
    "sdfg_ledger",
    "wire_bytes",
]

type CollectiveKind = str

#: Operations with a critical-path message count, most specific name first.
KINDS = (
    ("alltoallv", "alltoall"),
    ("alltoall", "alltoall"),
    ("allgather", "allgather"),
    ("allreduce", "allreduce"),
    ("reduce_scatter", "reduce_scatter"),
    ("reducescatter", "reduce_scatter"),
    ("reduce", "reduce"),
    ("bcast", "bcast"),
    ("broadcast", "bcast"),
    ("barrier", "barrier"),
)
POINT_TO_POINT = ("isend", "irecv", "send", "recv")
#: Communication nodes without a row in the table above; they are marked unmodeled, not priced as zero.
UNPRICED = ("gather", "scatter", "redistribute", "scan")


@dataclass(frozen=True, slots=True)
class CommTraffic:
    """One communication call: operation, critical-path messages, wire bytes, and the buffer's bytes."""

    operation: str
    messages: float
    bytes_moved: float
    buffer_bytes: float = 0.0


@dataclass(frozen=True, slots=True)
class KernelLedger:
    """One state: its top-level nests' iterations, local traffic, and communication calls."""

    label: str
    iterations: float
    messages: float
    bytes_moved: float
    arrays: dict[str, tuple[float, float]] = field(default_factory=dict)
    comm: list[CommTraffic] = field(default_factory=list)
    unmodeled: tuple[str, ...] = ()

    def total_messages(self) -> float:
        return self.messages + sum(c.messages for c in self.comm)

    def total_bytes(self) -> float:
        return self.bytes_moved + sum(c.bytes_moved for c in self.comm)


@dataclass(frozen=True, slots=True)
class Ledger:
    """Every state of a program, plus the program totals."""

    kernels: tuple[KernelLedger, ...]

    def modeled(self) -> None:
        """Raise if any traffic is unmodeled, so no time or total is silently partial."""
        unmodeled = [(k.label, u) for k in self.kernels for u in k.unmodeled]
        if unmodeled:
            raise ValueError(f"the ledger has unmodeled traffic: {unmodeled}")

    def totals(self) -> tuple[float, float]:
        """``(messages, bytes)`` over every kernel and communication call; raises if anything is unmodeled."""
        self.modeled()
        return (
            sum(k.total_messages() for k in self.kernels),
            sum(k.total_bytes() for k in self.kernels),
        )

    def local_time(self, p: LogGP, concurrency: float) -> float:
        """Serialized local time of every kernel's memory traffic at ``p``; raises if unmodeled."""
        self.modeled()
        return sum(nest_memory_time(p, k.bytes_moved, k.messages, concurrency) for k in self.kernels if k.messages)

    def network_time(
        self,
        latency: float,
        inverse_bandwidth: float,
        concurrency: float = float("inf"),
        overhead: float = 0.0,
    ) -> float:
        """Estimate serialized communication time without double-counting latency.

        :param latency: Per-step latency :math:`L` in seconds.
        :param inverse_bandwidth: Inverse wire bandwidth :math:`G` in seconds per byte.
        :param concurrency: Concurrent messages in flight (``inf`` leaves only the byte term).
        :param overhead: Per-message software overhead :math:`o` in seconds.
        :return: Modeled network time in seconds.
        :raises ValueError: If any kernel in the ledger contains unmodeled traffic.
        """
        self.modeled()
        total = 0.0
        for kernel in self.kernels:
            for call in kernel.comm:
                byte_time = call.bytes_moved * inverse_bandwidth
                latency_time = 0.0 if concurrency == float("inf") else call.messages * latency / concurrency
                total += max(byte_time, latency_time) + overhead * call.messages
        return total


def collective_kind(operation: str) -> CollectiveKind | None:
    """The collective family of ``operation``, or ``None`` for a point-to-point node."""
    lowered = operation.lower()
    for token, kind in KINDS:
        if token in lowered:
            return kind
    if any(token in lowered for token in POINT_TO_POINT):
        return "point-to-point"
    return None


def node_kind(node: nodes.Node) -> CollectiveKind | None:
    """The collective family of a communication library node, or ``None`` for any other node.

    The class name alone is ambiguous: the standard library's local ``Reduce`` shares its name with the
    MPI one. Communication nodes are the library nodes with a buffer connector (``_inbuffer``,
    ``_outbuffer``, ``_buffer``, ``_inp_buffer``) and the barrier, which moves no data.
    """
    if not isinstance(node, nodes.LibraryNode):
        return None
    kind = collective_kind(type(node).__name__)
    if kind == "barrier":
        return kind
    connectors = (*node.in_connectors, *node.out_connectors)
    return kind if any("buffer" in name for name in connectors) else None


def comm_messages(operation: str, ranks: int) -> float:
    """Critical-path messages of one call at ``ranks`` ranks; raises for an unknown operation."""
    kind = collective_kind(operation)
    if kind is None:
        raise ValueError(f"{operation!r}: no message-count rule; name the operation in KINDS or POINT_TO_POINT")
    steps = max(0, math.ceil(math.log2(max(1, ranks))))
    match kind:
        case "alltoall":
            return float(2 * (ranks - 1))
        case "allgather":
            return float(steps)
        case "allreduce":
            return float(2 * steps)
        case "reduce_scatter":
            return float(steps)
        case "reduce" | "bcast":
            return float(steps)
        case "barrier":
            return 1.0
        case _:
            return 1.0


def wire_bytes(operation: str, buffer_bytes: float, ranks: int) -> float:
    """Bytes this rank puts on the wire for one call with the given buffer size.

    ``buffer_bytes`` is the whole communication buffer the node holds (which for ``Alltoall`` includes the
    chunk the rank keeps). With ``h = ceil(log2 P)`` tree steps the factors are ``(P-1)/P`` for all-to-all
    and reduce-scatter, ``(P-1)`` for all-gather, ``h`` for all-reduce, reduce and broadcast (the buffer
    once per step on the critical path), one buffer for point-to-point, and zero for the barrier.
    """
    kind = collective_kind(operation)
    if kind is None:
        raise ValueError(f"{operation!r}: no wire-byte rule")
    steps = max(0, math.ceil(math.log2(max(1, ranks))))
    match kind:
        case "alltoall":
            return buffer_bytes * (ranks - 1) / ranks
        case "allgather":
            return buffer_bytes * (ranks - 1)
        case "allreduce":
            return buffer_bytes * steps
        case "reduce_scatter":
            return buffer_bytes * (ranks - 1) / ranks
        case "reduce" | "bcast":
            return buffer_bytes * steps
        case "point-to-point":
            return buffer_bytes
        case "barrier":
            return 0.0
        case _:
            raise ValueError(f"{operation!r}: no wire-byte rule")


def ranks_of(symbols: Mapping[str, int]) -> int | None:
    """The rank count named in ``symbols``, or ``None`` when no known symbol carries it."""
    for name in ("P", "P0", "num_ranks", "nranks"):
        if name in symbols:
            return int(symbols[name])
    return None


def payload_bytes(state: SDFGState, node: nodes.Node, sdfg: dace.SDFG, symbols: Mapping[str, int]) -> float:
    """The bytes of the node's communication buffer (an ``_inbuffer``/``_outbuffer``/``_buffer`` edge).

    Collectives and sends read the contribution input buffer (``n`` in the wire-byte formulas); a
    receive writes an output buffer, so both directions are inspected. A node without a buffer edge, or
    with a non-range subset, raises rather than reporting zero.
    """
    edges = [edge for edge in state.in_edges(node) if edge.dst_conn and "buffer" in edge.dst_conn] + [
        edge for edge in state.out_edges(node) if edge.src_conn and "buffer" in edge.src_conn
    ]
    if not edges:
        raise ValueError(f"{type(node).__name__} {node.label!r}: no buffer edge")
    edge = edges[0]
    subset = edge.data.subset
    if not isinstance(subset, dace.subsets.Range):
        raise ValueError(f"{type(node).__name__} {node.label!r}: buffer subset {subset} is not a range")
    if edge.data.data not in sdfg.arrays:
        raise ValueError(f"{type(node).__name__} {node.label!r}: buffer {edge.data.data!r} is not an SDFG array")
    desc = sdfg.arrays[edge.data.data]
    count = float(symbolic.evaluate(subset.num_elements(), symbol_values(symbols)))
    return count * float(desc.dtype.bytes)


def sdfg_ledger(
    sdfg: dace.SDFG,
    symbols: Mapping[str, int],
    line_bytes: int = 128,
    sector_bytes: int = 32,
    ranks: int | None = None,
    replay: Mapping[str, tuple[float, float]] | None = None,
    strict: bool = True,
) -> Ledger:
    """Compute a per-state memory and communication cost :class:`Ledger` for ``sdfg``.

    :param sdfg: Target SDFG to analyze.
    :param symbols: Concrete symbol values for evaluating symbolic shapes and loop bounds.
    :param line_bytes: Cache-line size in bytes for local traffic accounting.
    :param sector_bytes: Memory transaction sector size in bytes.
    :param ranks: MPI rank count override (defaults to :func:`ranks_of` on ``symbols``).
    :param replay: Optional per-array ``(messages, sectors)`` replay counts for dynamic/indirect accesses.
    :param strict: If ``True``, raise on unmodeled constructs instead of recording them in ``unmodeled``.
    :return: :class:`Ledger` containing one :class:`KernelLedger` per state.
    :raises ValueError: If ``sdfg`` communicates without a rank count or hits unmodeled traffic under ``strict=True``.
    """
    has_comm = any(node_kind(node) is not None for state in sdfg.states() for node in state.nodes())
    rank_count = ranks if ranks is not None else ranks_of(symbols)
    if has_comm and rank_count is None:
        raise ValueError("the SDFG communicates but no rank count is known: pass ranks= or a P symbol")
    rank_count = rank_count or 1

    kernels: list[KernelLedger] = []
    for state in sdfg.states():
        entries = [n for n in state.scope_children()[None] if isinstance(n, nodes.MapEntry)]
        messages = moved = iterations = 0.0
        arrays: dict[str, tuple[float, float]] = {}
        unmodeled: list[str] = []
        for entry in entries:
            try:
                counts = count_nest(state, entry, line_bytes, sector_bytes, replayed=dict(replay or {}))
                iterations += float(symbolic.evaluate(counts.iterations, symbol_values(symbols)))
                messages += counts.messages(symbols)
                moved += counts.bytes_moved(symbols)
                for name, traffic in counts.arrays.items():
                    per_messages, per_bytes = arrays.get(name, (0.0, 0.0))
                    arrays[name] = (
                        per_messages
                        + float(symbolic.evaluate(traffic.messages * counts.iterations, symbol_values(symbols))),
                        per_bytes
                        + float(symbolic.evaluate(traffic.bytes_moved * counts.iterations, symbol_values(symbols))),
                    )
            except (ValueError, TypeError) as error:
                unmodeled.append(f"{state.label}/{entry.label}: {error}")
        if not entries:
            has_code = any(
                isinstance(node, nodes.CodeNode) and not isinstance(node, nodes.NestedSDFG) for node in state.nodes()
            )
            has_comm = any(node_kind(node) is not None for node in state.nodes())
            if has_code and not has_comm:
                unmodeled.append(f"{state.label}: no top-level map nest (scalar code or loop is not priced)")
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            try:
                nested = sdfg_ledger(
                    node.sdfg,
                    symbols,
                    line_bytes,
                    sector_bytes,
                    ranks=rank_count,
                    replay=replay,
                    strict=False,
                )
            except (ValueError, TypeError, KeyError) as error:
                unmodeled.append(f"{state.label}/{node.label}: nested SDFG: {error}")
                continue
            messages += sum(kernel.total_messages() for kernel in nested.kernels)
            moved += sum(kernel.total_bytes() for kernel in nested.kernels)
            unmodeled.extend(
                f"{state.label}/{node.label}: {item}" for kernel in nested.kernels for item in kernel.unmodeled
            )
        comm = []
        for node in state.nodes():
            kind = node_kind(node)
            if kind is None:
                lowered = type(node).__name__.lower()
                if any(token in lowered for token in UNPRICED):
                    unmodeled.append(f"{state.label}/{node.label}: {type(node).__name__} has no price rule")
                continue
            if kind == "barrier":
                comm.append(CommTraffic(type(node).__name__, 1.0, 0.0, 0.0))
                continue
            buffer = payload_bytes(state, node, sdfg, symbols)
            comm.append(
                CommTraffic(
                    type(node).__name__,
                    comm_messages(type(node).__name__, rank_count),
                    wire_bytes(type(node).__name__, buffer, rank_count),
                    buffer,
                )
            )
        kernels.append(
            KernelLedger(state.label, iterations, messages, moved, arrays=arrays, comm=comm, unmodeled=tuple(unmodeled))
        )
    ledger = Ledger(tuple(kernels))
    if strict:
        broken = [(k.label, u) for k in ledger.kernels for u in k.unmodeled]
        if broken:
            raise ValueError(f"unmodeled traffic (pass replay= or strict=False): {broken}")
    return ledger
