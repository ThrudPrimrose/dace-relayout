# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An ICON-inspired three-cell-neighbor exchange and consuming stencil.

This is a synthetic control, not an ICON application result. Global cell identity is independent of ownership and
physical storage. Each rank uses the same explicit connectivity as the single-rank reference to derive unique
cross-rank sources, per-peer messages, and an interior-plus-halo mapping. The three physical candidates preserve
connectivity, arithmetic, message entries, and wire bytes.

Run, for example:

    mpirun -n 2 python examples/initial_experiments/icon_cell_exchange.py --out icon_cell_exchange.json

Provenance is recorded in ``docs/icon_halo_stencil.md``. The periodic degree-three graph is only a deterministic synthetic
fixture; replaying an ICON grid requires replacing its connectivity, not changing the exchange implementation.
"""

from __future__ import annotations

import argparse
import pathlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from records import Frozen

if TYPE_CHECKING:
    from mpi4py import MPI

SENTINEL = -1234567.0
TAG = 730


@dataclass(frozen=True, slots=True)
class Layout:
    """C-contiguous physical axis order and extra lanes after each block's logical ``nproma`` lanes."""

    name: str
    order: tuple[str, str, str]
    lane_padding: int = 0

    def __post_init__(self) -> None:
        if set(self.order) != {"lane", "level", "block"} or self.lane_padding < 0:
            raise ValueError(f"invalid physical layout {self}")


LAYOUTS = {
    "horizontal": Layout("horizontal", ("level", "block", "lane")),
    "vertical": Layout("vertical", ("block", "lane", "level")),
    "horizontal-padded": Layout("horizontal-padded", ("level", "block", "lane"), 3),
}


@dataclass(frozen=True, slots=True)
class Mesh:
    """Global three-neighbor cell connectivity and a contiguous, potentially uneven ownership division."""

    neighbors: np.ndarray
    owners: np.ndarray
    ranks: int
    nproma: int

    def __post_init__(self) -> None:
        cells = self.owners.size
        if self.neighbors.shape != (cells, 3) or self.owners.ndim != 1:
            raise ValueError("neighbors must have one global source triple per owned cell")
        if self.ranks < 1 or self.nproma < 1 or cells < self.ranks:
            raise ValueError("a mesh needs a positive rank count and lane width, and at least one cell per rank")
        if np.any(self.neighbors < 0) or np.any(self.neighbors >= cells):
            raise ValueError("every neighbor entry must resolve to a global cell")
        if np.any(self.owners < 0) or np.any(self.owners >= self.ranks):
            raise ValueError("every cell owner must be a rank in the mesh")


def make_mesh(cells: int, ranks: int, nproma: int, reverse: bool = False) -> Mesh:
    """A periodic synthetic degree-three graph; optional reversal changes neighbor order, not its source multiset."""
    if cells < 6 or cells % 2:
        raise ValueError("the synthetic periodic graph needs an even cell count of at least six")
    identity = np.arange(cells, dtype=np.int64)
    neighbors = np.column_stack(((identity - 1) % cells, (identity + 1) % cells, (identity + cells // 2) % cells))
    if reverse:
        neighbors = neighbors[:, ::-1].copy()
    owners = identity * ranks // cells
    return Mesh(neighbors, owners, ranks, nproma)


@dataclass(frozen=True, slots=True)
class Packet:
    """One peer's globally agreed message order and this rank's local packet indices."""

    send_cells: np.ndarray
    receive_cells: np.ndarray
    send_slots: np.ndarray
    receive_slots: np.ndarray

    def send_bytes(self, levels: int) -> int:
        return self.send_cells.size * levels * np.dtype(np.float64).itemsize

    def receive_bytes(self, levels: int) -> int:
        return self.receive_cells.size * levels * np.dtype(np.float64).itemsize


@dataclass(frozen=True, slots=True)
class ExchangePlan:
    """The owned/halo mapping and packets derived entirely from one mesh's logical connectivity."""

    mesh: Mesh
    rank: int
    owned: np.ndarray
    halo: np.ndarray
    neighbor_slots: np.ndarray
    packets: dict[int, Packet]

    @property
    def local_cells(self) -> int:
        return self.owned.size + self.halo.size


def unique_sources(mesh: Mesh, destinations: np.ndarray, source_rank: int) -> np.ndarray:
    """Unique global source cells owned by ``source_rank`` and read by ``destinations``, in agreed message order."""
    sources = mesh.neighbors[destinations].ravel()
    return np.unique(sources[mesh.owners[sources] == source_rank])


def build_plan(mesh: Mesh, rank: int) -> ExchangePlan:
    """Construct deduplicated peers, send/recv maps, and local slots for every connectivity read exactly once."""
    if not 0 <= rank < mesh.ranks:
        raise ValueError(f"rank {rank} is outside the mesh's {mesh.ranks} ranks")
    owned = np.flatnonzero(mesh.owners == rank)
    owned_lookup = np.full(mesh.owners.size, -1, dtype=np.int64)
    owned_lookup[owned] = np.arange(owned.size)
    receive_by_peer: dict[int, np.ndarray] = {}
    send_by_peer: dict[int, np.ndarray] = {}
    for peer in range(mesh.ranks):
        if peer == rank:
            continue
        receive = unique_sources(mesh, owned, peer)
        send = unique_sources(mesh, np.flatnonzero(mesh.owners == peer), rank)
        if receive.size:
            receive_by_peer[peer] = receive
        if send.size:
            send_by_peer[peer] = send
    halo = (
        np.concatenate([receive_by_peer[peer] for peer in sorted(receive_by_peer)])
        if receive_by_peer
        else (np.empty(0, dtype=np.int64))
    )
    halo_lookup = np.full(mesh.owners.size, -1, dtype=np.int64)
    halo_lookup[halo] = owned.size + np.arange(halo.size)
    neighbor_slots = np.where(
        mesh.owners[mesh.neighbors[owned]] == rank,
        owned_lookup[mesh.neighbors[owned]],
        halo_lookup[mesh.neighbors[owned]],
    )
    if np.any(neighbor_slots < 0):
        raise RuntimeError("a logical neighbor read has no owned or halo destination")
    packets: dict[int, Packet] = {}
    offset = owned.size
    for peer in sorted(set(receive_by_peer) | set(send_by_peer)):
        receive = receive_by_peer.get(peer, np.empty(0, dtype=np.int64))
        send = send_by_peer.get(peer, np.empty(0, dtype=np.int64))
        packets[peer] = Packet(
            send,
            receive,
            owned_lookup[send],
            offset + np.arange(receive.size, dtype=np.int64),
        )
        offset += receive.size
    return ExchangePlan(mesh, rank, owned, halo, neighbor_slots, packets)


@dataclass(slots=True)
class LocalField:
    """A local field in one physical layout; owned slots precede halo slots in the logical slot numbering."""

    plan: ExchangePlan
    layout: Layout
    levels: int
    values: np.ndarray
    padding: np.ndarray


def coordinates(plan: ExchangePlan, slots: np.ndarray, levels: int) -> dict[str, np.ndarray]:
    """Broadcast physical coordinates for ``slots`` at every vertical level."""
    lanes = slots % plan.mesh.nproma
    blocks = slots // plan.mesh.nproma
    return {
        "lane": lanes[:, None],
        "level": np.broadcast_to(np.arange(levels)[None, :], (slots.size, levels)),
        "block": blocks[:, None],
    }


def make_field(plan: ExchangePlan, layout: Layout, owned_values: np.ndarray, levels: int) -> LocalField:
    """Fill a new physical field, leaving every halo and padded/unused element at the sentinel."""
    if owned_values.shape != (plan.owned.size, levels):
        raise ValueError(f"owned values have shape {owned_values.shape}, expected {(plan.owned.size, levels)}")
    blocks = (plan.local_cells + plan.mesh.nproma - 1) // plan.mesh.nproma
    extents = {"lane": plan.mesh.nproma + layout.lane_padding, "level": levels, "block": blocks}
    values = np.full(tuple(extents[axis] for axis in layout.order), SENTINEL, dtype=np.float64)
    padding = np.ones(values.shape, dtype=bool)
    all_slots = np.arange(plan.local_cells, dtype=np.int64)
    at = coordinates(plan, all_slots, levels)
    indices = tuple(at[axis] for axis in layout.order)
    padding[indices] = False
    field = LocalField(plan, layout, levels, values, padding)
    write_slots(field, np.arange(plan.owned.size, dtype=np.int64), owned_values)
    return field


def read_slots(field: LocalField, slots: np.ndarray) -> np.ndarray:
    """Read logical local slots at all levels through the field's physical axis order."""
    at = coordinates(field.plan, slots, field.levels)
    return field.values[tuple(at[axis] for axis in field.layout.order)]


def write_slots(field: LocalField, slots: np.ndarray, values: np.ndarray) -> None:
    """Write logical local slots at all levels without changing padding or unrelated storage."""
    at = coordinates(field.plan, slots, field.levels)
    field.values[tuple(at[axis] for axis in field.layout.order)] = values


def pack(plan: ExchangePlan, field: LocalField) -> dict[int, np.ndarray]:
    """Handwritten gather baseline: a separate contiguous payload for each peer in agreed global-cell order."""
    return {peer: np.ascontiguousarray(read_slots(field, packet.send_slots)) for peer, packet in plan.packets.items()}


def communicate(comm: MPI.Comm, plan: ExchangePlan, sent: dict[int, np.ndarray], levels: int) -> dict[int, np.ndarray]:
    """Exchange equal-entry prepacked messages with nonblocking peer sends and receives."""
    received = {
        peer: np.empty((packet.receive_cells.size, levels), dtype=np.float64)
        for peer, packet in plan.packets.items()
        if packet.receive_cells.size
    }
    expected = {peer: (packet.send_cells.size, levels) for peer, packet in plan.packets.items()}
    for peer, message in sent.items():
        if message.shape != expected[peer] or not message.flags.c_contiguous:
            raise ValueError(f"peer {peer} payload has shape/layout {message.shape}, expected {expected[peer]}")
    from mpi4py import MPI

    requests = [comm.Irecv(received[peer], source=peer, tag=TAG) for peer in sorted(received)]
    requests += [comm.Isend(sent[peer], dest=peer, tag=TAG) for peer in sorted(sent) if sent[peer].size]
    if requests:
        MPI.Request.Waitall(requests)
    return received


def unpack(plan: ExchangePlan, field: LocalField, received: dict[int, np.ndarray]) -> None:
    """Scatter each peer's receive message into its connectivity-derived halo slots."""
    for peer, message in received.items():
        packet = plan.packets[peer]
        if message.shape != (packet.receive_cells.size, field.levels):
            raise ValueError(f"peer {peer} received payload has the wrong shape {message.shape}")
        write_slots(field, packet.receive_slots, message)


def exchange(comm: MPI.Comm, field: LocalField) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Pack, communicate, and unpack one field; return both packet sets for numerical controls."""
    sent = pack(field.plan, field)
    received = communicate(comm, field.plan, sent, field.levels)
    unpack(field.plan, field, received)
    return sent, received


def weights(levels: int) -> np.ndarray:
    """Fixed level-dependent center and three positional neighbor coefficients of the control stencil."""
    level = np.arange(levels, dtype=np.float64)
    return np.column_stack(
        (0.5 + 0.001 * level, 0.2 * (1 + 0.01 * level), 0.15 * (1 + 0.01 * level), 0.1 * (1 + 0.01 * level))
    )


def reference(neighbors: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Single-rank arithmetic for every cell, used for both correctness and received-value checks."""
    coefficient = weights(values.shape[1])
    return (
        values * coefficient[None, :, 0]
        + values[neighbors[:, 0]] * coefficient[None, :, 1]
        + values[neighbors[:, 1]] * coefficient[None, :, 2]
        + values[neighbors[:, 2]] * coefficient[None, :, 3]
    )


def stencil(field: LocalField) -> np.ndarray:
    """Consume owned and communicated halo values in exactly the single-rank reference's arithmetic order."""
    owned = np.arange(field.plan.owned.size, dtype=np.int64)
    coefficient = weights(field.levels)
    return (
        read_slots(field, owned) * coefficient[None, :, 0]
        + read_slots(field, field.plan.neighbor_slots[:, 0]) * coefficient[None, :, 1]
        + read_slots(field, field.plan.neighbor_slots[:, 1]) * coefficient[None, :, 2]
        + read_slots(field, field.plan.neighbor_slots[:, 2]) * coefficient[None, :, 3]
    )


def initial_values(cells: int, levels: int) -> np.ndarray:
    """A nontrivial cell/level ramp whose permuted or stale values cannot compare equal accidentally."""
    cell = np.arange(cells, dtype=np.float64)[:, None]
    level = np.arange(levels, dtype=np.float64)[None, :]
    return 0.125 * (cell + 1) + 0.03125 * (level + 1) + 0.0001 * cell * (level + 1)


def check_consistency(comm: MPI.Comm, valid: bool, message: str) -> None:
    """Raise on every rank together, avoiding a single-rank assertion followed by an MPI deadlock."""
    from mpi4py import MPI

    if not comm.allreduce(valid, op=MPI.LAND):
        raise AssertionError(message)


def check_steps(comm: MPI.Comm, mesh: Mesh, layout: Layout, levels: int, steps: int) -> None:
    """Check received values, repeated consuming-stencil outputs, and untouched physical padding exactly."""
    plan = build_plan(mesh, comm.Get_rank())
    expected_global = initial_values(mesh.owners.size, levels)
    owned = expected_global[plan.owned].copy()
    for step in range(steps):
        field = make_field(plan, layout, owned, levels)
        _, received = exchange(comm, field)
        for peer, message in received.items():
            expected = expected_global[plan.packets[peer].receive_cells]
            check_consistency(comm, np.array_equal(message, expected), f"bad receive from peer {peer} at step {step}")
        result = stencil(field)
        expected_global = reference(mesh.neighbors, expected_global)
        check_consistency(comm, np.array_equal(result, expected_global[plan.owned]), f"bad stencil at step {step}")
        check_consistency(comm, np.all(field.values[field.padding] == SENTINEL), f"padding changed at step {step}")
        owned = result


class CellRecord(Frozen):
    """One layout's timings on one rank."""

    kind: Literal["measured"]
    pattern: str
    layout: str
    physical_axis_order: tuple[str, str, str]
    lane_padding: int
    levels: int
    repetitions: int
    owned_cells: int
    halo_cells: int
    peers: list[int]
    send_entries_by_peer: dict[str, int]
    receive_entries_by_peer: dict[str, int]
    send_bytes: int
    receive_bytes: int
    conversion_seconds: list[float]
    prepacked_transport_seconds: list[float]
    phases_seconds: dict[str, list[float]]


class CellDocument(Frozen):
    format: Literal[1]
    kind: Literal["measured"]
    pattern: str
    scope: str
    source_revision: str
    ranks: int
    cells: int
    levels: int
    nproma: int
    correctness_steps: int
    reverse_neighbors: bool
    records: list[CellRecord]


def make_span(comm: MPI.Comm, started: float) -> float:
    """Elapsed seconds on the slowest rank."""
    return max(comm.allgather(time.perf_counter() - started))


def measure(comm: MPI.Comm, mesh: Mesh, layout: Layout, levels: int, repeats: int) -> CellRecord:
    """Time pack, transport, unpack, stencil, and total; time identical prepacked transport separately."""
    if repeats < 2:
        raise ValueError("measurement needs at least two repetitions")
    plan = build_plan(mesh, comm.Get_rank())
    owned = initial_values(mesh.owners.size, levels)[plan.owned]
    records = []
    conversion = []
    transport = []
    for repetition in range(repeats):
        started = time.perf_counter()
        field = make_field(plan, layout, owned, levels)
        conversion.append(make_span(comm, started))
        sent = pack(plan, field)
        comm.Barrier()
        started = time.perf_counter()
        received = communicate(comm, plan, sent, levels)
        transport.append(make_span(comm, started))
        comm.Barrier()
        started = time.perf_counter()
        sent = pack(plan, field)
        packed = time.perf_counter()
        received = communicate(comm, plan, sent, levels)
        communicated_part = time.perf_counter()
        unpack(plan, field, received)
        unpacked_part = time.perf_counter()
        result = stencil(field)
        finished = time.perf_counter()
        if not np.all(np.isfinite(result)):
            raise RuntimeError("a timed stencil produced a non-finite result")
        times = comm.allgather(
            (
                packed - started,
                communicated_part - packed,
                unpacked_part - communicated_part,
                finished - unpacked_part,
                finished - started,
            )
        )
        records.append(np.max(np.asarray(times), axis=0))
    names = ("pack", "communication", "unpack", "stencil", "total")
    return CellRecord(
        kind="measured",
        pattern="ICON-inspired",
        layout=layout.name,
        physical_axis_order=layout.order,
        lane_padding=layout.lane_padding,
        levels=levels,
        repetitions=repeats,
        owned_cells=plan.owned.size,
        halo_cells=plan.halo.size,
        peers=sorted(plan.packets),
        send_entries_by_peer={str(peer): packet.send_cells.size for peer, packet in plan.packets.items()},
        receive_entries_by_peer={str(peer): packet.receive_cells.size for peer, packet in plan.packets.items()},
        send_bytes=sum(packet.send_bytes(levels) for packet in plan.packets.values()),
        receive_bytes=sum(packet.receive_bytes(levels) for packet in plan.packets.values()),
        conversion_seconds=conversion,
        prepacked_transport_seconds=transport,
        phases_seconds={name: [record[index] for record in records] for index, name in enumerate(names)},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=int, default=960)
    parser.add_argument("--levels", type=int, default=90)
    parser.add_argument("--nproma", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--reverse-neighbors", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("icon_cell_exchange.json"))
    args = parser.parse_args()
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    mesh = make_mesh(args.cells, comm.Get_size(), args.nproma, args.reverse_neighbors)
    for layout in LAYOUTS.values():
        check_steps(comm, mesh, layout, args.levels, args.steps)
    records = [measure(comm, mesh, layout, args.levels, args.repeats) for layout in LAYOUTS.values()]
    if comm.Get_rank() == 0:
        document = CellDocument(
            format=1,
            kind="measured",
            pattern="ICON-inspired",
            scope="synthetic degree-three cell-neighbor exchange and consuming stencil; not full ICON",
            source_revision="7de853356c97db40d9f57105c58e72c3bf822cb0",
            ranks=comm.Get_size(),
            cells=args.cells,
            levels=args.levels,
            nproma=args.nproma,
            correctness_steps=args.steps,
            reverse_neighbors=args.reverse_neighbors,
            records=records,
        )
        args.out.write_text(document.model_dump_json(indent=1) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
