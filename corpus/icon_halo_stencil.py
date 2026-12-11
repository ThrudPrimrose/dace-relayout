# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON-inspired semi-structured communication control, not an ICON equation or grid.

The synthetic periodic control has three entity types and explicit connectivity: each cell reads its
center and three cell neighbors, three incident edges, and three incident vertices at the same level.
That isolates owned/halo packing and indirect access. The global cell identifier is the flattened
``(block, lane)`` identifier ``block * nproma + lane``; no partial final block is padded into the mesh.

Pattern source (ICON ``release-2026.10-public``): the grid domain carries three-entry cell connectivity,
and three-dimensional fields are synchronized through exchange routines. See
``docs/icon_halo_stencil.md`` for exact revisioned URLs and the deliberately smaller control equation.
"""

from dataclasses import dataclass

import dace
import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class Mesh:
    """A synthetic global control mesh and its level-dependent coefficients."""

    cells: int
    levels: int
    nproma: int
    cell_neighbors: npt.NDArray[np.int64]
    cell_edges: npt.NDArray[np.int64]
    cell_vertices: npt.NDArray[np.int64]
    coefficients: npt.NDArray[np.float64]

    @property
    def blocks(self) -> int:
        return -(-self.cells // self.nproma)

    def block_lane(self, identifiers: npt.NDArray[np.int64]) -> tuple[npt.NDArray[np.int64], ...]:
        """Global identifiers as their two semi-structured components."""
        return identifiers // self.nproma, identifiers % self.nproma


@dataclass(frozen=True, slots=True)
class EntityPartition:
    """One entity type's owned-plus-halo indexing and deduplicated point-to-point messages."""

    owned: npt.NDArray[np.int64]
    extended: npt.NDArray[np.int64]
    send_indices: npt.NDArray[np.int64]
    receive_slots: npt.NDArray[np.int64]
    send_identifiers: npt.NDArray[np.int64]
    receive_identifiers: npt.NDArray[np.int64]
    send_counts: npt.NDArray[np.int64]
    receive_counts: npt.NDArray[np.int64]

    @property
    def owned_count(self) -> int:
        return len(self.owned)

    @property
    def capacity(self) -> int:
        return int(self.send_indices.shape[1])

    def logical_bytes(self, levels: int) -> int:
        return int(self.send_counts.sum()) * levels * np.dtype(np.float64).itemsize

    def wire_bytes(self, ranks: int, levels: int) -> int:
        return ranks * self.capacity * levels * np.dtype(np.float64).itemsize


@dataclass(frozen=True, slots=True)
class LocalProblem:
    """All local connectivity and logical fields (ghosts initially NaN) for one rank."""

    mesh: Mesh
    ranks: int
    rank: int
    cells: EntityPartition
    edges: EntityPartition
    vertices: EntityPartition
    cell_neighbors: npt.NDArray[np.int64]
    cell_edges: npt.NDArray[np.int64]
    cell_vertices: npt.NDArray[np.int64]
    values: dict[str, npt.NDArray[np.float64]]


def owners(count: int, ranks: int, identifiers: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """The balanced contiguous owner of every global identifier."""
    if count < 1 or ranks < 1:
        raise ValueError("the entity and rank counts must be positive")
    return identifiers * ranks // count


def make_mesh(cells: int = 19, levels: int = 4, nproma: int = 4, reverse: bool = False) -> Mesh:
    """Make an explicit three-neighbor control; ``reverse`` reverses slots, not their multiset."""
    if cells < 8 or levels < 1 or nproma < 1:
        raise ValueError("the control needs at least 8 cells, one level and a positive nproma")
    identifiers = np.arange(cells, dtype=np.int64)
    neighbors = np.stack(((identifiers - 1) % cells, (identifiers + 1) % cells, (identifiers + 2) % cells), axis=1)
    edges = np.stack((identifiers, (identifiers + 1) % cells, (identifiers + 2) % cells), axis=1)
    vertices = np.stack((identifiers, (identifiers + 2) % cells, (identifiers + 4) % cells), axis=1)
    if reverse:
        neighbors = neighbors[:, ::-1].copy()
    level = np.arange(levels, dtype=np.float64)
    coefficients = np.stack(
        (
            0.5 + level / 100,
            0.125 - level / 200,
            0.0625 + level / 300,
            -0.03125 + level / 400,
            0.015625 + level / 500,
            0.0078125 - level / 600,
        )
    )
    return Mesh(cells, levels, nproma, neighbors, edges, vertices, coefficients)


def field_values(count: int, levels: int, entity: int) -> npt.NDArray[np.float64]:
    """Deterministic non-symmetric values, so an index permutation cannot cancel out."""
    identifiers = np.arange(count, dtype=np.float64)[:, None]
    level = np.arange(levels, dtype=np.float64)[None, :]
    return entity * 0.125 + (identifiers + 1) / 32 + (level + 1) / 128 + ((identifiers * 17 + level * 13) % 11) / 256


def partition(table: npt.NDArray[np.int64], total: int, ranks: int, rank: int) -> EntityPartition:
    """Plan deduplicated messages for one entity type from a cell-to-entity connectivity table."""
    if not 0 <= rank < ranks:
        raise ValueError(f"rank {rank} is outside 0..{ranks - 1}")
    rank_owners = owners(total, ranks, np.arange(total, dtype=np.int64))
    destination_owners = np.repeat(rank_owners, table.shape[1])
    source_owners = rank_owners[table.reshape(-1)]
    plans: list[list[list[int]]] = [[[] for peer in range(ranks)] for owner in range(ranks)]
    for identifier, source_owner, destination_owner in zip(
        table.reshape(-1), source_owners, destination_owners, strict=True
    ):
        source, source_rank, destination_rank = int(identifier), int(source_owner), int(destination_owner)
        if source_rank != destination_rank and source not in plans[source_rank][destination_rank]:
            plans[source_rank][destination_rank].append(source)
    capacity = max((len(entries) for rank_plans in plans for entries in rank_plans), default=0)
    owned = np.flatnonzero(rank_owners == rank).astype(np.int64)
    remote = [identifier for peer in range(ranks) if peer != rank for identifier in plans[peer][rank]]
    extended = np.concatenate((owned, np.asarray(remote, dtype=np.int64)))
    send_identifiers = np.zeros((ranks, capacity), dtype=np.int64)
    receive_identifiers = np.zeros((ranks, capacity), dtype=np.int64)
    send_indices = np.zeros((ranks, capacity), dtype=np.int64)
    receive_slots = np.zeros((ranks, capacity), dtype=np.int64)
    send_counts = np.zeros(ranks, dtype=np.int64)
    receive_counts = np.zeros(ranks, dtype=np.int64)
    owned_at = {int(identifier): index for index, identifier in enumerate(owned)}
    extended_at = {int(identifier): index for index, identifier in enumerate(extended)}
    for peer in range(ranks):
        if peer == rank:
            continue
        sending, receiving = plans[rank][peer], plans[peer][rank]
        send_counts[peer], receive_counts[peer] = len(sending), len(receiving)
        send_identifiers[peer, : len(sending)] = sending
        receive_identifiers[peer, : len(receiving)] = receiving
        send_indices[peer, : len(sending)] = [owned_at[identifier] for identifier in sending]
        receive_slots[peer, : len(receiving)] = [extended_at[identifier] for identifier in receiving]
    assert int(receive_counts.sum()) == len(remote)
    return EntityPartition(
        owned,
        extended,
        send_indices,
        receive_slots,
        send_identifiers,
        receive_identifiers,
        send_counts,
        receive_counts,
    )


def build_local(mesh: Mesh, ranks: int, rank: int) -> LocalProblem:
    """Resolve owned and halo connectivity independently from any physical storage layout."""
    cells = partition(mesh.cell_neighbors, mesh.cells, ranks, rank)
    edges = partition(mesh.cell_edges, mesh.cells, ranks, rank)
    vertices = partition(mesh.cell_vertices, mesh.cells, ranks, rank)
    cell_at = {int(identifier): index for index, identifier in enumerate(cells.extended)}
    edge_at = {int(identifier): index for index, identifier in enumerate(edges.extended)}
    vertex_at = {int(identifier): index for index, identifier in enumerate(vertices.extended)}

    def local(table: npt.NDArray[np.int64], at: dict[int, int]) -> npt.NDArray[np.int64]:
        owned_table = table[cells.owned]
        return np.asarray([at[int(identifier)] for identifier in owned_table.reshape(-1)], dtype=np.int64).reshape(
            owned_table.shape
        )

    values: dict[str, npt.NDArray[np.float64]] = {}
    for entity, part in (("cell", cells), ("edge", edges), ("vertex", vertices)):
        local_values = np.full((len(part.extended), mesh.levels), np.nan)
        local_values[: part.owned_count] = field_values(mesh.cells, mesh.levels, len(values))[part.owned]
        values[entity] = local_values
    return LocalProblem(
        mesh,
        ranks,
        rank,
        cells,
        edges,
        vertices,
        local(mesh.cell_neighbors, cell_at),
        local(mesh.cell_edges, edge_at),
        local(mesh.cell_vertices, vertex_at),
        values,
    )


def stencil(
    cell: npt.NDArray[np.float64],
    edge: npt.NDArray[np.float64],
    vertex: npt.NDArray[np.float64],
    cell_neighbors: npt.NDArray[np.int64],
    cell_edges: npt.NDArray[np.int64],
    cell_vertices: npt.NDArray[np.int64],
    coefficients: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """The single-rank numerical definition; local tables may address owned and halo entries alike."""
    destinations = len(cell_neighbors)
    out = coefficients[0][None, :] * cell[:destinations]
    for neighbor in range(3):
        out = out + coefficients[neighbor + 1][None, :] * cell[cell_neighbors[:, neighbor]]
    out = out + coefficients[4][None, :] * (edge[cell_edges[:, 0]] + edge[cell_edges[:, 1]] + edge[cell_edges[:, 2]])
    result: npt.NDArray[np.float64] = out + coefficients[5][None, :] * (
        vertex[cell_vertices[:, 0]] + vertex[cell_vertices[:, 1]] + vertex[cell_vertices[:, 2]]
    )
    return result


def reference_step(
    mesh: Mesh,
    cell: npt.NDArray[np.float64],
    edge: npt.NDArray[np.float64],
    vertex: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """An explicit-loop global reference, independent of local ownership, halos, messages and relayout."""
    out = np.zeros_like(cell)
    for c in range(mesh.cells):
        for k in range(mesh.levels):
            out[c, k] = mesh.coefficients[0, k] * cell[c, k]
            for neighbor in range(3):
                source = int(mesh.cell_neighbors[c, neighbor])
                out[c, k] += mesh.coefficients[neighbor + 1, k] * cell[source, k]
            edge_sum = 0.0
            vertex_sum = 0.0
            for incident in range(3):
                edge_sum += edge[int(mesh.cell_edges[c, incident]), k]
                vertex_sum += vertex[int(mesh.cell_vertices[c, incident]), k]
            out[c, k] += mesh.coefficients[4, k] * edge_sum
            out[c, k] += mesh.coefficients[5, k] * vertex_sum
    return out


def reference(mesh: Mesh) -> npt.NDArray[np.float64]:
    """The one-step independent single-rank reference on deterministic initial fields."""
    return reference_step(
        mesh,
        field_values(mesh.cells, mesh.levels, 0),
        field_values(mesh.cells, mesh.levels, 1),
        field_values(mesh.cells, mesh.levels, 2),
    )


def oracle(
    cell: npt.NDArray[np.float64],
    edge: npt.NDArray[np.float64],
    vertex: npt.NDArray[np.float64],
    cell_neighbors: npt.NDArray[np.int64],
    cell_edges: npt.NDArray[np.int64],
    cell_vertices: npt.NDArray[np.int64],
    coefficients: npt.NDArray[np.float64],
) -> dict[str, npt.NDArray[np.float64]]:
    """The corpus's numpy-oracle form."""
    return {"out": stencil(cell, edge, vertex, cell_neighbors, cell_edges, cell_vertices, coefficients)}


NC, NCE, NEE, NVE, NL = (dace.symbol(name) for name in ("NC", "NCE", "NEE", "NVE", "NL"))


@dace.program
def icon_cell_stencil(
    cell: dace.float64[NCE, NL],
    edge: dace.float64[NEE, NL],
    vertex: dace.float64[NVE, NL],
    cell_neighbors: dace.int64[NC, 3],
    cell_edges: dace.int64[NC, 3],
    cell_vertices: dace.int64[NC, 3],
    coefficients: dace.float64[6, NL],
    out: dace.float64[NC, NL],
) -> None:
    """An SDFG form of the control, including all three indirect connectivity table families."""
    for c, k in dace.map[0:NC, 0:NL] @ dace.ScheduleType.Sequential:
        out[c, k] = (
            coefficients[0, k] * cell[c, k]
            + coefficients[1, k] * cell[cell_neighbors[c, 0], k]
            + coefficients[2, k] * cell[cell_neighbors[c, 1], k]
            + coefficients[3, k] * cell[cell_neighbors[c, 2], k]
            + coefficients[4, k] * (edge[cell_edges[c, 0], k] + edge[cell_edges[c, 1], k] + edge[cell_edges[c, 2], k])
            + coefficients[5, k]
            * (vertex[cell_vertices[c, 0], k] + vertex[cell_vertices[c, 1], k] + vertex[cell_vertices[c, 2], k])
        )
