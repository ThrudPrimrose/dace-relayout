# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A cost ledger read from the SDFG itself: local traffic per state and communication traffic per call.

The local half is the walk of :mod:`relayout.search.traffic`, the one :func:`relayout.search.cost.count_nest` uses,
over every state, with the layout already lowered into the SDFG. The communication half prices every MPI library node
(collective or point-to-point) from its buffer and the critical-path message formula of ``docs/mpi_cost_models.rst``.

What has no static count raises in strict mode and is listed as unmodeled otherwise. Replay an indirect access with
``cost.replayed_blocks`` and pass the per-iteration counts as ``replay``.
"""

import enum
import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import dace
from dace import nodes
from dace.libraries.comm.nodes import CommF2c, CommRank, CommSize, Wait, Waitall
from dace.sdfg.state import SDFGState

from relayout.passes.sdfg.common import as_range, data_name
from relayout.search.cost import LogGP, nest_memory_time
from relayout.search.traffic import Frame, Traffic, Uncountable, bind, numbers, region_traffic, runs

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


class CollectiveKind(enum.StrEnum):
    """The families a communication node is priced as."""

    ALLTOALL = "alltoall"
    ALLGATHER = "allgather"
    ALLREDUCE = "allreduce"
    REDUCE_SCATTER = "reduce_scatter"
    REDUCE = "reduce"
    BCAST = "bcast"
    BARRIER = "barrier"
    POINT_TO_POINT = "point-to-point"


#: Operation name tokens and their family, most specific token first.
KINDS = (
    ("alltoallv", CollectiveKind.ALLTOALL),
    ("alltoall", CollectiveKind.ALLTOALL),
    ("allgather", CollectiveKind.ALLGATHER),
    ("allreduce", CollectiveKind.ALLREDUCE),
    ("reduce_scatter", CollectiveKind.REDUCE_SCATTER),
    ("reducescatter", CollectiveKind.REDUCE_SCATTER),
    ("reduce", CollectiveKind.REDUCE),
    ("bcast", CollectiveKind.BCAST),
    ("broadcast", CollectiveKind.BCAST),
    ("barrier", CollectiveKind.BARRIER),
    ("isend", CollectiveKind.POINT_TO_POINT),
    ("irecv", CollectiveKind.POINT_TO_POINT),
    ("send", CollectiveKind.POINT_TO_POINT),
    ("recv", CollectiveKind.POINT_TO_POINT),
)
#: Communication nodes that move no data: a query, or the end of an operation priced at its own node.
FREE = (CommF2c, CommRank, CommSize, Wait, Waitall)


@dataclass(frozen=True, slots=True)
class CommTraffic:
    """One communication call: operation, critical-path messages and wire bytes over all its runs, and the bytes of
    its buffer."""

    operation: str
    messages: float
    bytes_moved: float
    buffer_bytes: float = 0.0


@dataclass(frozen=True, slots=True)
class KernelLedger:
    """One state over all its runs: the iterations of its innermost maps, local traffic, and communication calls."""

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
            raise ValueError(f"the ledger has unmodeled traffic (pass replay= or strict=False): {unmodeled}")

    def totals(self) -> tuple[float, float]:
        """``(messages, bytes)`` over every kernel and communication call. Raises if anything is unmodeled."""
        self.modeled()
        return (
            sum(k.total_messages() for k in self.kernels),
            sum(k.total_bytes() for k in self.kernels),
        )

    def local_time(self, p: LogGP, concurrency: float) -> float:
        """Serialized local time of every kernel's memory traffic at ``p``. Raises if unmodeled."""
        self.modeled()
        return sum(nest_memory_time(p, k.bytes_moved, k.messages, concurrency) for k in self.kernels if k.messages)

    def network_time(
        self,
        latency: float,
        inverse_bandwidth: float,
        concurrency: float = float("inf"),
        overhead: float = 0.0,
    ) -> float:
        """Serialized communication time in seconds: each call takes the longer of its byte time and its latency over
        ``concurrency``, so latency is not charged twice. Raises if unmodeled."""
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
    return next((kind for token, kind in KINDS if token in lowered), None)


def node_kind(node: nodes.Node) -> CollectiveKind | None:
    """The collective family of a communication library node, or ``None`` for any other node.

    The class name alone is ambiguous: the standard library's local ``Reduce`` shares its name with the
    MPI one. Communication nodes are the library nodes with a buffer connector (``_inbuffer``,
    ``_outbuffer``, ``_buffer``, ``_inp_buffer``) and the barrier, which moves no data.
    """
    if not isinstance(node, nodes.LibraryNode):
        return None
    kind = collective_kind(type(node).__name__)
    if kind is CollectiveKind.BARRIER:
        return kind
    connectors = (*node.in_connectors, *node.out_connectors)
    return kind if any("buffer" in name for name in connectors) else None


def comm_messages(operation: str, ranks: int) -> float:
    """Critical-path messages of one call at ``ranks`` ranks. Raises for an unknown operation."""
    kind = collective_kind(operation)
    if kind is None:
        raise ValueError(f"{operation!r}: no message-count rule; name the operation in KINDS")
    steps = max(0, math.ceil(math.log2(max(1, ranks))))
    match kind:
        case CollectiveKind.ALLTOALL:
            return float(2 * (ranks - 1))
        case CollectiveKind.ALLREDUCE:
            return float(2 * steps)
        case CollectiveKind.ALLGATHER | CollectiveKind.REDUCE_SCATTER | CollectiveKind.REDUCE | CollectiveKind.BCAST:
            return float(steps)
        case CollectiveKind.BARRIER | CollectiveKind.POINT_TO_POINT:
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
        case CollectiveKind.ALLTOALL | CollectiveKind.REDUCE_SCATTER:
            return buffer_bytes * (ranks - 1) / ranks
        case CollectiveKind.ALLGATHER:
            return buffer_bytes * (ranks - 1)
        case CollectiveKind.ALLREDUCE | CollectiveKind.REDUCE | CollectiveKind.BCAST:
            return buffer_bytes * steps
        case CollectiveKind.POINT_TO_POINT:
            return buffer_bytes
        case CollectiveKind.BARRIER:
            return 0.0


def ranks_of(symbols: Mapping[str, int]) -> int | None:
    """The rank count named in ``symbols``, or ``None`` when no known symbol carries it."""
    for name in ("P", "P0", "num_ranks", "nranks"):
        if name in symbols:
            return int(symbols[name])
    return None


def payload_bytes(state: SDFGState, node: nodes.Node, frame: Frame, symbols: Mapping[str, int]) -> float:
    """The bytes of the node's communication buffer (an ``_inbuffer``/``_outbuffer``/``_buffer`` edge) under ``frame``.
    A collective or a send names its input, a receive its output. Raises without one."""
    edges = [edge for edge in state.in_edges(node) if edge.dst_conn and "buffer" in edge.dst_conn] + [
        edge for edge in state.out_edges(node) if edge.src_conn and "buffer" in edge.src_conn
    ]
    if not edges:
        raise Uncountable(f"{type(node).__name__} {node.label!r}: no buffer edge")
    memlet = edges[0].data
    count = bind(frame.resolve(as_range(memlet.subset).num_elements()), numbers(symbols))
    if not count.is_number:
        raise Uncountable(f"{type(node).__name__} {node.label!r}: its buffer holds {count} elements")
    return float(count) * int(state.sdfg.arrays[data_name(memlet)].dtype.bytes)


def comm_traffic(
    state: SDFGState, node: nodes.LibraryNode, frame: Frame, symbols: Mapping[str, int], ranks: int
) -> CommTraffic:
    """The price of ``node`` over all its runs."""
    operation, kind = type(node).__name__, node_kind(node)
    if kind is None:
        raise Uncountable(f"{operation} has no price rule (expand a library node that computes)")
    times = (runs(frame.loops, symbols)[0] or [1])[-1]
    buffer = 0.0 if kind is CollectiveKind.BARRIER else payload_bytes(state, node, frame, symbols)
    return CommTraffic(
        operation, times * comm_messages(operation, ranks), times * wire_bytes(operation, buffer, ranks), buffer
    )


def kernel_ledger(label: str, traffic: Traffic, symbols: Mapping[str, int], ranks: int) -> KernelLedger:
    """``traffic`` at ``symbols``, with what has no count there listed as unmodeled."""
    arrays: dict[str, tuple[float, float]] = {}
    comm: list[CommTraffic] = []
    iterations = 0
    with traffic.refusing(label):
        iterations = traffic.iterations(symbols)
    for array in traffic.arrays:
        with traffic.refusing(label):
            arrays[array] = traffic.count(symbols, array)
    for state, node, frame in traffic.libraries:
        if not isinstance(node, FREE):
            with traffic.refusing(f"{state.label}/{node.label}"):
                comm.append(comm_traffic(state, node, frame, symbols, ranks))
    messages, moved = (sum(counts[k] for counts in arrays.values()) for k in (0, 1))
    return KernelLedger(label, iterations, messages, moved, arrays, comm, tuple(traffic.refused))


def sdfg_ledger(
    sdfg: dace.SDFG,
    symbols: Mapping[str, int],
    line_bytes: int = 128,
    sector_bytes: int = 32,
    ranks: int | None = None,
    replay: Mapping[str, tuple[float, float]] | None = None,
    strict: bool = True,
) -> Ledger:
    """The :class:`Ledger` of ``sdfg`` at ``symbols``, one entry per state. Raises when the program communicates and
    neither ``ranks`` nor :func:`ranks_of` tells the rank count, when ``replay`` names no array it accesses, and under
    ``strict`` when anything is unmodeled."""
    like = Traffic(line_bytes, sector_bytes, replay or {})
    blocks = list(region_traffic(sdfg, Frame(), like))
    unused = set(like.replayed) - {array for _, traffic in blocks for array in traffic.arrays}
    if unused:
        raise ValueError(f"replay names {sorted(unused)}, which the program does not access")
    rank_count = ranks if ranks is not None else ranks_of(symbols)
    if rank_count is None and any(node_kind(node) for _, traffic in blocks for _, node, _ in traffic.libraries):
        raise ValueError("the SDFG communicates but no rank count is known: pass ranks= or a P symbol")
    ledger = Ledger(tuple(kernel_ledger(label, traffic, symbols, rank_count or 1) for label, traffic in blocks))
    if strict:
        ledger.modeled()
    return ledger
