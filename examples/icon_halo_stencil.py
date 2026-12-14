# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Repeatable ICON-inspired typed halo exchange and consuming semi-structured stencil.

The runtime uses explicit per-entity nonblocking messages, real owned-plus-halo fields, and three
cell-connectivity families. Physical candidates are existing relayout ``IndexMap`` objects; no separate
layout algebra is introduced. It is a synthetic numerical control, not a model of ICON performance or
coverage. See ``docs/icon_halo_stencil.md`` for source-to-pattern mapping and claim limits.

Run, for example:

    python examples/icon_halo_stencil.py --layout horizontal --out icon_halo_stencil.json
    mpirun -n 2 python examples/icon_halo_stencil.py --repeats 10 --out icon_halo_stencil.json
"""

from __future__ import annotations

import argparse
import pathlib
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from relayout.convert import placement, to_layout
from relayout.corpus.icon_halo_stencil import (
    EntityPartition,
    LocalProblem,
    build_local,
    field_values,
    make_mesh,
    reference_step,
    stencil,
)
from relayout.layout import IndexMap
from relayout.ops import ArraySpec, Block, Pad, Permute, run

if TYPE_CHECKING:
    from mpi4py import MPI

SENTINEL = -1234567.0
TAGS = {"cell": 710, "edge": 711, "vertex": 712}


@dataclass(slots=True)
class LocalField:
    """An extended field in an existing ``IndexMap``, with an inverse flat-position table."""

    part: EntityPartition
    layout: IndexMap
    levels: int
    values: npt.NDArray[np.float64]
    positions: npt.NDArray[np.int64]
    dead: npt.NDArray[np.bool_]


def entity_layout(kind: str, name: str, slots: int, levels: int, nproma: int) -> IndexMap:
    """Reuse ``Block``/``Pad``/``Permute`` lowering to describe horizontal and vertical candidates."""
    operations = [Block(name, "i0", str(nproma), ("b", "l"))]
    if kind == "horizontal-padded":
        operations.append(Pad(name, "l", "3"))
    if kind in ("horizontal", "horizontal-padded"):
        operations.append(Permute(name, ("i1", "b", "l")))
    elif kind == "vertical":
        operations.append(Permute(name, ("b", "l", "i1")))
    else:
        raise ValueError(f"unknown layout {kind!r}")
    return run(operations, [ArraySpec(name, 2)], (), "operations").layout(name, [str(slots), str(levels)])


def make_field(
    kind: str, name: str, part: EntityPartition, logical: npt.NDArray[np.float64], nproma: int
) -> LocalField:
    """Convert once with the public numerical conversion and leave every physical dead cell poisoned."""
    slots, levels = logical.shape
    layout = entity_layout(kind, name, slots, levels, nproma)
    stored = to_layout(logical, layout, {})
    logical_indices, live = placement(layout, {})
    assert stored.shape == live.shape
    positions = np.full((slots, levels), -1, dtype=np.int64)
    positions[logical_indices[0][live], logical_indices[1][live]] = np.flatnonzero(live)
    assert np.all(positions >= 0), "the local map must cover every owned and halo cell at every level"
    dead = ~live.reshape(-1)
    flat = stored.reshape(-1)
    flat[dead] = SENTINEL
    return LocalField(part, layout, levels, flat, positions, dead)


def partitions(problem: LocalProblem) -> dict[str, EntityPartition]:
    """The three typed partitions named like their logical field entries."""
    return {"cell": problem.cells, "edge": problem.edges, "vertex": problem.vertices}


def make_fields(problem: LocalProblem, kind: str) -> dict[str, LocalField]:
    """Create cell, edge and vertex storage with the same layout choice and independent maps."""
    parts = partitions(problem)
    return {
        name: make_field(kind, name, parts[name], values, problem.mesh.nproma)
        for name, values in problem.values.items()
    }


def read_slots(field: LocalField, slots: npt.NDArray[np.int64]) -> npt.NDArray[np.float64]:
    """Gather local logical entity rows through the precomputed inverse of the physical map."""
    return np.ascontiguousarray(field.values[field.positions[slots]])


def write_slots(field: LocalField, slots: npt.NDArray[np.int64], values: npt.NDArray[np.float64]) -> None:
    """Scatter received rows into live storage only; padding and other slots stay untouched."""
    field.values[field.positions[slots]] = values


def pack(field: LocalField) -> dict[int, npt.NDArray[np.float64]]:
    """Gather each peer's deduplicated owned sources in the reciprocal receiver's agreed order."""
    messages = {}
    for peer, count in enumerate(field.part.send_counts):
        if count:
            messages[peer] = read_slots(field, field.part.send_indices[peer, :count])
    return messages


def communicate(
    comm: MPI.Comm,
    part: EntityPartition,
    sent: dict[int, npt.NDArray[np.float64]],
    levels: int,
    tag: int,
) -> dict[int, npt.NDArray[np.float64]]:
    """Exchange one typed field with nonblocking peer messages and pre-sized contiguous buffers."""
    received = {}
    for peer, count in enumerate(part.receive_counts):
        if count:
            received[peer] = np.empty((count, levels), dtype=np.float64)
    for peer, message in sent.items():
        expected = (int(part.send_counts[peer]), levels)
        if message.shape != expected or not message.flags.c_contiguous:
            raise ValueError(f"send to peer {peer} has {message.shape}, expected contiguous {expected}")
    requests = [comm.Irecv(received[peer], source=peer, tag=tag) for peer in sorted(received)]
    requests += [comm.Isend(sent[peer], dest=peer, tag=tag) for peer in sorted(sent)]
    if requests:
        from mpi4py import MPI

        MPI.Request.Waitall(requests)
    return received


def unpack(field: LocalField, received: dict[int, npt.NDArray[np.float64]]) -> None:
    """Populate each ghost exactly once from its source-owner's message."""
    for peer, message in received.items():
        count = int(field.part.receive_counts[peer])
        if message.shape != (count, field.levels):
            raise ValueError(f"receive from peer {peer} has {message.shape}, expected {(count, field.levels)}")
        write_slots(field, field.part.receive_slots[peer, :count], message)


def synchronize(
    comm: MPI.Comm, fields: dict[str, LocalField]
) -> tuple[dict[str, dict[int, npt.NDArray[np.float64]]], dict[str, dict[int, npt.NDArray[np.float64]]]]:
    """Pack, exchange and unpack SYNC_C/SYNC_E/SYNC_V-like controls; return payloads for verification."""
    sent = {name: pack(field) for name, field in fields.items()}
    received = {
        name: communicate(comm, field.part, sent[name], field.levels, TAGS[name]) for name, field in fields.items()
    }
    for name, field in fields.items():
        unpack(field, received[name])
    return sent, received


def local_stencil(problem: LocalProblem, fields: dict[str, LocalField]) -> npt.NDArray[np.float64]:
    """Consume all owned cells and the updated halos through the explicit local connectivity tables."""
    logical = {
        name: read_slots(field, np.arange(len(field.part.extended), dtype=np.int64)) for name, field in fields.items()
    }
    return stencil(
        logical["cell"],
        logical["edge"],
        logical["vertex"],
        problem.cell_neighbors,
        problem.cell_edges,
        problem.cell_vertices,
        problem.mesh.coefficients,
    )


def current_values(problem: LocalProblem, fields: dict[str, LocalField]) -> dict[str, npt.NDArray[np.float64]]:
    """Read complete extended fields in logical order for controls and timed setup."""
    parts = partitions(problem)
    return {name: read_slots(field, parts[name].extended) for name, field in fields.items()}


def check_consistency(comm: MPI.Comm, valid: bool, message: str) -> None:
    """Fail collectively so a single-rank numerical mismatch cannot leave its peers blocked in MPI."""
    if comm.Get_size() == 1:
        if not valid:
            raise AssertionError(message)
        return
    from mpi4py import MPI

    if not comm.allreduce(bool(valid), op=MPI.LAND):
        raise AssertionError(message)


def check_steps(comm: MPI.Comm, problem: LocalProblem, kinds: list[str], steps: int) -> None:
    """Verify reciprocal ghosts, repeated ghost refresh, exact stencil values and untouched padding."""
    if steps < 1:
        raise ValueError("correctness needs at least one step")
    mesh = problem.mesh
    for kind in kinds:
        expected = {
            name: field_values(mesh.cells, mesh.levels, entity)
            for entity, name in enumerate(("cell", "edge", "vertex"))
        }
        for step in range(steps):
            owned = {name: values[problem.cells.owned] for name, values in expected.items()}
            logical_problem = LocalProblem(
                mesh,
                problem.ranks,
                problem.rank,
                problem.cells,
                problem.edges,
                problem.vertices,
                problem.cell_neighbors,
                problem.cell_edges,
                problem.cell_vertices,
                {
                    name: np.concatenate(
                        (
                            owned[name],
                            np.full((len(partitions(problem)[name].extended) - len(owned[name]), mesh.levels), np.nan),
                        )
                    )
                    for name in expected
                },
            )
            fields = make_fields(logical_problem, kind)
            received = synchronize(comm, fields)[1]
            for name, field in fields.items():
                for peer, message in received[name].items():
                    ids = field.part.receive_identifiers[peer, : message.shape[0]]
                    valid = np.array_equal(message, expected[name][ids])
                    check_consistency(comm, valid, f"rank {problem.rank}: bad {name} ghost from {peer}, step {step}")
                check_consistency(
                    comm,
                    np.all(field.values[field.dead] == SENTINEL),
                    f"rank {problem.rank}: {kind} changed {name} padding, step {step}",
                )
            result = local_stencil(problem, fields)
            expected_result = reference_step(mesh, expected["cell"], expected["edge"], expected["vertex"])
            check_consistency(
                comm,
                np.array_equal(result, expected_result[problem.cells.owned]),
                f"rank {problem.rank}: {kind} stencil differs at step {step}",
            )
            expected = {
                "cell": expected_result,
                "edge": field_values(mesh.cells, mesh.levels, 1) + (step + 1) / 1000,
                "vertex": field_values(mesh.cells, mesh.levels, 2) - (step + 1) / 1000,
            }


class Frozen(BaseModel):
    """Base of every record: immutable, no unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class EntityStats(Frozen):
    owned: int
    ghosts: int
    logical_send_bytes: int
    send_entries_by_peer: tuple[int, ...]
    receive_entries_by_peer: tuple[int, ...]


class HaloRecord(Frozen):
    """One layout's timings on one rank."""

    kind: Literal["measured"]
    pattern: str
    layout: str
    core: str
    rank: int
    repetitions: int
    levels: int
    entities: dict[str, EntityStats]
    conversion_seconds: tuple[float, ...]
    prepacked_transport_seconds: tuple[float, ...]
    phases_seconds: dict[str, tuple[float, ...]]


class Verification(Frozen):
    independent_global_reference: bool
    exact_owned_values: bool
    steps: int


class HaloDocument(Frozen):
    format: Literal[1]
    kind: Literal["measured"]
    pattern: str
    scope: str
    verification: Verification
    ranks: int
    cells: int
    levels: int
    nproma: int
    reverse_neighbors: bool
    records_by_layout: dict[str, list[HaloRecord]]


def make_span(comm: MPI.Comm, started: float) -> float:
    """Elapsed seconds on the slowest rank, including rank skew already present at ``started``."""
    return max(comm.allgather(time.perf_counter() - started))


def measure(comm: MPI.Comm, problem: LocalProblem, kind: str, repeats: int) -> HaloRecord:
    """Record conversion, packed transport, and the complete pack/exchange/unpack/stencil path."""
    if repeats < 2:
        raise ValueError("measurement needs at least two repetitions")
    conversion = []
    transport = []
    phases = []
    fields = make_fields(problem, kind)
    for repetition in range(repeats):
        started = time.perf_counter()
        fields = make_fields(problem, kind)
        conversion.append(make_span(comm, started))
        sent = {name: pack(field) for name, field in fields.items()}
        comm.Barrier()
        started = time.perf_counter()
        for name, field in fields.items():
            communicate(comm, field.part, sent[name], field.levels, TAGS[name])
        transport.append(make_span(comm, started))
        comm.Barrier()
        started = time.perf_counter()
        pack_seconds = communication_seconds = unpack_seconds = 0.0
        for name, field in fields.items():
            before = time.perf_counter()
            messages = pack(field)
            after_pack = time.perf_counter()
            received = communicate(comm, field.part, messages, field.levels, TAGS[name])
            after_communication = time.perf_counter()
            unpack(field, received)
            after_unpack = time.perf_counter()
            pack_seconds += after_pack - before
            communication_seconds += after_communication - after_pack
            unpack_seconds += after_unpack - after_communication
        result = local_stencil(problem, fields)
        finished = time.perf_counter()
        if not np.all(np.isfinite(result)):
            raise RuntimeError(f"rank {problem.rank}: a timed stencil contains NaN or infinity")
        samples = comm.allgather(
            (
                pack_seconds,
                communication_seconds,
                unpack_seconds,
                finished - started - pack_seconds - communication_seconds - unpack_seconds,
                finished - started,
            )
        )
        phases.append(np.max(np.asarray(samples), axis=0))
    names = ("pack", "communication", "unpack", "stencil", "total")
    return HaloRecord(
        kind="measured",
        pattern="ICON-inspired",
        layout=kind,
        core="numpy",
        rank=comm.Get_rank(),
        repetitions=repeats,
        levels=problem.mesh.levels,
        entities={
            name: EntityStats(
                owned=len(part.owned),
                ghosts=len(part.extended) - len(part.owned),
                logical_send_bytes=part.logical_bytes(problem.mesh.levels),
                send_entries_by_peer=part.send_counts.tolist(),
                receive_entries_by_peer=part.receive_counts.tolist(),
            )
            for name, part in (("cell", problem.cells), ("edge", problem.edges), ("vertex", problem.vertices))
        },
        conversion_seconds=conversion,
        prepacked_transport_seconds=transport,
        phases_seconds={name: [record[index] for record in phases] for index, name in enumerate(names)},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=int, default=192)
    parser.add_argument("--levels", type=int, default=16)
    parser.add_argument("--nproma", type=int, default=32)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--layout",
        choices=("horizontal", "vertical", "horizontal-padded", "all"),
        default="all",
    )
    parser.add_argument("--reverse-neighbors", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("icon_halo_stencil.json"))
    args = parser.parse_args()
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    mesh = make_mesh(args.cells, args.levels, args.nproma, args.reverse_neighbors)
    problem = build_local(mesh, comm.Get_size(), comm.Get_rank())
    kinds = ["horizontal", "vertical", "horizontal-padded"] if args.layout == "all" else [args.layout]
    check_steps(comm, problem, kinds, args.steps)
    records = [measure(comm, problem, kind, args.repeats) for kind in kinds]
    gathered = [comm.gather(record, root=0) for record in records]
    if comm.Get_rank() == 0:
        document = HaloDocument(
            format=1,
            kind="measured",
            pattern="ICON-inspired",
            scope="synthetic typed cell/edge/vertex halo exchange and consuming stencil; not full ICON",
            verification=Verification(independent_global_reference=True, exact_owned_values=True, steps=args.steps),
            ranks=comm.Get_size(),
            cells=args.cells,
            levels=args.levels,
            nproma=args.nproma,
            reverse_neighbors=args.reverse_neighbors,
            records_by_layout={kind: ranks for kind, ranks in zip(kinds, gathered, strict=True)},
        )
        args.out.write_text(document.model_dump_json(indent=1) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
