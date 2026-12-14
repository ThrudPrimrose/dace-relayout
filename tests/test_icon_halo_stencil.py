# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Ownership, numerical, SDFG and real-MPI gates for the ICON-inspired typed halo control."""

import importlib.util
import pathlib
import sys
from types import ModuleType

import dace
import numpy as np
import numpy.typing as npt
import pytest

from relayout.corpus.icon_halo_stencil import (
    Mesh,
    build_local,
    field_values,
    icon_cell_stencil,
    make_mesh,
    reference,
    reference_step,
)
from tests.conftest import mpi_or_skip

RUNTIME = pathlib.Path(__file__).parents[1] / "examples" / "icon_halo_stencil.py"
KINDS = ("horizontal", "vertical", "horizontal-padded")


def runtime() -> ModuleType:
    """Load the repeatable script without making the examples directory a package."""
    spec = importlib.util.spec_from_file_location("icon_halo_stencil_runtime", RUNTIME)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


class OneRank:
    """The collective surface used by the correctness and timing paths, with no communication peers."""

    @staticmethod
    def Get_size() -> int:  # noqa: N802 - mpi4py's public spelling
        return 1

    @staticmethod
    def Get_rank() -> int:  # noqa: N802
        return 0

    @staticmethod
    def allreduce(value: bool, op: object = None) -> bool:
        return value

    @staticmethod
    def allgather(value: object) -> list[object]:
        return [value]

    @staticmethod
    def Barrier() -> None:  # noqa: N802
        pass


def test_uneven_four_rank_ownership_and_halo_maps_cover_every_indirect_read() -> None:
    mesh = make_mesh(cells=19, levels=4, nproma=5)
    problems = [build_local(mesh, 4, rank) for rank in range(4)]
    for table, parts, local_tables in (
        (mesh.cell_neighbors, [p.cells for p in problems], [p.cell_neighbors for p in problems]),
        (mesh.cell_edges, [p.edges for p in problems], [p.cell_edges for p in problems]),
        (mesh.cell_vertices, [p.vertices for p in problems], [p.cell_vertices for p in problems]),
    ):
        expected_owners = np.arange(mesh.cells) * 4 // mesh.cells
        np.testing.assert_array_equal(np.concatenate([part.owned for part in parts]), np.arange(mesh.cells))
        for rank, problem in enumerate(problems):
            part = parts[rank]
            np.testing.assert_array_equal(part.owned, np.flatnonzero(expected_owners == rank))
            assert len(np.unique(part.extended)) == len(part.extended)
            global_reads = table[problem.cells.owned]
            np.testing.assert_array_equal(part.extended[local_tables[rank]], global_reads)
            for peer in range(4):
                sent = int(part.send_counts[peer])
                received = int(part.receive_counts[peer])
                send_ids = part.send_identifiers[peer, :sent]
                receive_ids = part.receive_identifiers[peer, :received]
                np.testing.assert_array_equal(part.owned[part.send_indices[peer, :sent]], send_ids)
                np.testing.assert_array_equal(part.extended[part.receive_slots[peer, :received]], receive_ids)
                np.testing.assert_array_equal(send_ids, parts[peer].receive_identifiers[rank, :sent])
                np.testing.assert_array_equal(receive_ids, parts[peer].send_identifiers[rank, :received])
                assert len(np.unique(send_ids)) == sent
                assert len(np.unique(receive_ids)) == received


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("reverse", [False, True])
def test_single_rank_independent_reference_and_sentinel_padding(kind: str, reverse: bool) -> None:
    bench = runtime()
    mesh = make_mesh(cells=19, levels=4, nproma=5, reverse=reverse)
    problem = build_local(mesh, 1, 0)
    fields = bench.make_fields(problem, kind)
    sent, received = bench.synchronize(OneRank(), fields)
    assert sent == {"cell": {}, "edge": {}, "vertex": {}}
    assert received == sent
    np.testing.assert_array_equal(bench.local_stencil(problem, fields), reference(mesh))
    for field in fields.values():
        assert field.dead.size and np.all(field.values[field.dead] == bench.SENTINEL)


@pytest.mark.parametrize("kind", KINDS)
def test_four_rank_replay_refreshes_ghosts_and_matches_explicit_reference_for_two_steps(kind: str) -> None:
    bench = runtime()
    mesh = make_mesh(cells=19, levels=3, nproma=4)
    problems = [build_local(mesh, 4, rank) for rank in range(4)]
    fields_by_rank = [bench.make_fields(problem, kind) for problem in problems]
    expected = {
        name: field_values(mesh.cells, mesh.levels, entity) for entity, name in enumerate(("cell", "edge", "vertex"))
    }
    for step in range(2):
        for problem, fields in zip(problems, fields_by_rank, strict=True):
            for name, field in fields.items():
                part = field.part
                bench.write_slots(
                    field,
                    np.arange(part.owned_count, dtype=np.int64),
                    expected[name][part.owned],
                )
                ghost_count = len(part.extended) - part.owned_count
                bench.write_slots(
                    field,
                    np.arange(part.owned_count, len(part.extended), dtype=np.int64),
                    np.full((ghost_count, mesh.levels), np.nan),
                )
                received = {
                    peer: expected[name][part.receive_identifiers[peer, : int(part.receive_counts[peer])]]
                    for peer in range(4)
                    if part.receive_counts[peer]
                }
                bench.unpack(field, received)
        result = reference_step(mesh, expected["cell"], expected["edge"], expected["vertex"])
        for problem, fields in zip(problems, fields_by_rank, strict=True):
            np.testing.assert_array_equal(bench.local_stencil(problem, fields), result[problem.cells.owned])
            for field in fields.values():
                assert np.all(field.values[field.dead] == bench.SENTINEL)
        expected["cell"] = result
        expected["edge"] = field_values(mesh.cells, mesh.levels, 1) + (step + 1) / 1000
        expected["vertex"] = field_values(mesh.cells, mesh.levels, 2) - (step + 1) / 1000


@pytest.mark.extended
def test_sdfg_consuming_stencil_matches_the_independent_reference() -> None:
    mesh = make_mesh(cells=19, levels=4, nproma=5)
    problem = build_local(mesh, 1, 0)
    out = np.empty((mesh.cells, mesh.levels), dtype=np.float64)
    cpu_args = dace.Config.get("compiler", "cpu", "args")
    # Keep the independent scalar reference bitwise: optimized C++ otherwise contracts products into FMAs.
    with dace.config.set_temporary("compiler", "cpu", "args", value=f"{cpu_args} -ffp-contract=off"):
        icon_cell_stencil(
            **problem.values,
            cell_neighbors=problem.cell_neighbors,
            cell_edges=problem.cell_edges,
            cell_vertices=problem.cell_vertices,
            coefficients=mesh.coefficients,
            out=out,
            NC=problem.cells.owned_count,
            NCE=len(problem.cells.extended),
            NEE=len(problem.edges.extended),
            NVE=len(problem.vertices.extended),
            NL=mesh.levels,
        )
    np.testing.assert_array_equal(out, reference(mesh))


def test_one_rank_correctness_and_repeatable_phase_records() -> None:
    bench = runtime()
    problem = build_local(make_mesh(cells=19, levels=3, nproma=4), 1, 0)
    bench.check_steps(OneRank(), problem, list(KINDS), steps=2)
    records = [bench.measure(OneRank(), problem, kind, repeats=2) for kind in KINDS]
    assert all(record.entities == records[0].entities for record in records)
    for record in records:
        assert set(record.phases_seconds) == {"pack", "communication", "unpack", "stencil", "total"}
        assert all(len(samples) == 2 for samples in record.phases_seconds.values())
        assert all(value >= 0 for samples in record.phases_seconds.values() for value in samples)


def test_each_layout_correctness_run_starts_from_the_same_initial_state(monkeypatch: pytest.MonkeyPatch) -> None:
    bench = runtime()
    problem = build_local(make_mesh(cells=19, levels=3, nproma=4), 1, 0)
    seen: list[npt.NDArray[np.float64]] = []
    reference_step = bench.reference_step

    def record_reference(
        mesh: Mesh,
        cell: npt.NDArray[np.float64],
        edge: npt.NDArray[np.float64],
        vertex: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        seen.append(cell.copy())
        result: npt.NDArray[np.float64] = reference_step(mesh, cell, edge, vertex)
        return result

    monkeypatch.setattr(bench, "reference_step", record_reference)
    bench.check_steps(OneRank(), problem, ["horizontal", "vertical"], steps=2)
    np.testing.assert_array_equal(seen[0], seen[2])
    assert not np.array_equal(seen[0], seen[1])


@pytest.mark.mpi
def test_real_mpi_typed_exchange_reference_and_timings() -> None:
    bench = runtime()
    comm = mpi_or_skip().COMM_WORLD
    if comm.Get_size() < 2:
        pytest.skip("needs mpirun -n >= 2")
    mesh = make_mesh(cells=19, levels=4, nproma=5, reverse=True)
    problem = build_local(mesh, comm.Get_size(), comm.Get_rank())
    bench.check_steps(comm, problem, list(KINDS), steps=2)
    records = [bench.measure(comm, problem, kind, repeats=2) for kind in KINDS]
    for kind in KINDS:
        markers = [record for record in records if record.layout == kind]
        assert len(markers) == 1
    logical_bytes = [record.entities for record in records]
    assert all(entry == logical_bytes[0] for entry in logical_bytes)
