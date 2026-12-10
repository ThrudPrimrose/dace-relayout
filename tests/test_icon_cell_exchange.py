# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Connectivity and numerical controls for the ICON-inspired exchange/stencil microbenchmark."""

import pathlib
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tests.conftest import load_example, mpi_or_skip

BENCHMARK = pathlib.Path(__file__).parents[1] / "examples" / "initial_experiments" / "icon_cell_exchange.py"


def module() -> ModuleType:
    return load_example(BENCHMARK, "icon_cell_exchange")


def check_plan_mapping(mesh: Any, plan: Any, build_plan: Callable[[Any, int], Any]) -> None:
    """Every local read resolves to its global source, and reciprocal messages have exactly the same entries."""
    expected_slots = np.empty_like(plan.neighbor_slots)
    for local, cell in enumerate(plan.owned):
        for neighbor in range(3):
            source = mesh.neighbors[cell, neighbor]
            if mesh.owners[source] == plan.rank:
                expected_slots[local, neighbor] = np.flatnonzero(plan.owned == source)[0]
            else:
                expected_slots[local, neighbor] = plan.owned.size + np.flatnonzero(plan.halo == source)[0]
    np.testing.assert_array_equal(plan.neighbor_slots, expected_slots)
    for peer, packet in plan.packets.items():
        assert peer != plan.rank
        np.testing.assert_array_equal(plan.owned[packet.send_slots], packet.send_cells)
        np.testing.assert_array_equal(plan.halo[packet.receive_slots - plan.owned.size], packet.receive_cells)
        reciprocal = build_plan(mesh, peer).packets[plan.rank]
        np.testing.assert_array_equal(packet.send_cells, reciprocal.receive_cells)
        np.testing.assert_array_equal(packet.receive_cells, reciprocal.send_cells)


def test_synthetic_mesh_has_three_explicit_neighbors_and_an_uneven_partially_blocked_control() -> None:
    icon = module()
    mesh = icon.make_mesh(cells=22, ranks=4, nproma=5)
    assert mesh.neighbors.shape == (22, 3)
    counts = np.bincount(mesh.owners)
    assert counts.max() - counts.min() == 1 and len(set(counts)) == 2
    reversed_mesh = icon.make_mesh(cells=22, ranks=4, nproma=5, reverse=True)
    for forward, backward in zip(mesh.neighbors, reversed_mesh.neighbors, strict=True):
        np.testing.assert_array_equal(np.sort(forward), np.sort(backward))
    assert len({plan.owned.size for plan in [icon.build_plan(mesh, rank) for rank in range(4)]}) == 2


def test_every_reciprocal_packet_and_local_read_matches_for_four_uneven_ranks() -> None:
    icon = module()
    mesh = icon.make_mesh(cells=22, ranks=4, nproma=5)
    for rank in range(mesh.ranks):
        check_plan_mapping(mesh, icon.build_plan(mesh, rank), icon.build_plan)


def test_repeated_and_duplicate_sources_are_deduplicated_only_in_the_message() -> None:
    icon = module()
    neighbors = np.array([[1, 2, 2], [0, 3, 2], [0, 0, 1], [2, 3, 0]], dtype=np.int64)
    mesh = icon.Mesh(neighbors, np.array([0, 0, 1, 1]), ranks=2, nproma=3)
    rank_zero = icon.build_plan(mesh, 0)
    np.testing.assert_array_equal(rank_zero.halo, [2, 3])
    assert rank_zero.neighbor_slots[0, 1] == rank_zero.neighbor_slots[0, 2]
    assert rank_zero.neighbor_slots[0, 1] != rank_zero.neighbor_slots[1, 1]
    np.testing.assert_array_equal(rank_zero.packets[1].receive_cells, [2, 3])
    np.testing.assert_array_equal(rank_zero.packets[1].send_cells, [0, 1])
    check_plan_mapping(mesh, rank_zero, icon.build_plan)
    check_plan_mapping(mesh, icon.build_plan(mesh, 1), icon.build_plan)


@pytest.mark.parametrize("layout_name", ["horizontal", "vertical", "horizontal-padded"])
def test_each_layout_preserves_local_values_and_its_sentinel_padding(layout_name: str) -> None:
    icon = module()
    mesh = icon.make_mesh(cells=11 * 2, ranks=2, nproma=5)
    plans = [icon.build_plan(mesh, rank) for rank in range(2)]
    assert plans[0].packets[1].send_bytes(4) == plans[1].packets[0].receive_bytes(4)
    assert plans[1].packets[0].send_bytes(4) == plans[0].packets[1].receive_bytes(4)
    for plan in plans:
        logical = icon.initial_values(mesh.owners.size, 4)
        local = np.concatenate((logical[plan.owned], logical[plan.halo]))
        field = icon.make_field(plan, icon.LAYOUTS[layout_name], local[: plan.owned.size], 4)
        icon.write_slots(field, np.arange(plan.owned.size, plan.local_cells), local[plan.owned.size :])
        actual = icon.read_slots(field, np.arange(plan.local_cells))
        np.testing.assert_array_equal(actual, local)
        assert field.values[field.padding].size
        assert np.all(field.values[field.padding] == icon.SENTINEL)
        assert field.values.flags.c_contiguous


@pytest.mark.parametrize("layout_name", ["horizontal", "vertical", "horizontal-padded"])
@pytest.mark.parametrize("reverse", [False, True])
def test_single_rank_stencil_is_exactly_the_independent_reference(layout_name: str, reverse: bool) -> None:
    icon = module()
    mesh = icon.make_mesh(cells=22, ranks=1, nproma=5, reverse=reverse)
    plan = icon.build_plan(mesh, 0)
    assert not plan.packets and not plan.halo.size
    values = icon.initial_values(mesh.owners.size, 7)
    field = icon.make_field(plan, icon.LAYOUTS[layout_name], values, 7)
    np.testing.assert_array_equal(icon.stencil(field), icon.reference(mesh.neighbors, values))
    assert np.all(field.values[field.padding] == icon.SENTINEL)


@pytest.mark.mpi
@pytest.mark.parametrize("reverse", [False, True])
def test_real_mpi_receives_and_repeated_stencils_match_exactly_for_every_layout(reverse: bool) -> None:
    icon = module()
    comm = mpi_or_skip().COMM_WORLD
    mesh = icon.make_mesh(cells=2 * (3 * comm.Get_size() + 2), ranks=comm.Get_size(), nproma=5, reverse=reverse)
    for layout in icon.LAYOUTS.values():
        icon.check_steps(comm, mesh, layout, levels=4, steps=3)


@pytest.mark.mpi
def test_real_mpi_equal_payload_prepacked_transport_and_complete_path_measurements() -> None:
    icon = module()
    comm = mpi_or_skip().COMM_WORLD
    mesh = icon.make_mesh(cells=2 * (3 * comm.Get_size() + 2), ranks=comm.Get_size(), nproma=5)
    records = [icon.measure(comm, mesh, layout, levels=3, repeats=2) for layout in icon.LAYOUTS.values()]
    send_entries = [record["send_entries_by_peer"] for record in records]
    receive_entries = [record["receive_entries_by_peer"] for record in records]
    assert all(entries == send_entries[0] for entries in send_entries)
    assert all(entries == receive_entries[0] for entries in receive_entries)
    assert len({record["send_bytes"] for record in records}) == 1
    assert len({record["receive_bytes"] for record in records}) == 1
    for record in records:
        assert len(record["prepacked_transport_seconds"]) == 2
        assert len(record["conversion_seconds"]) == 2
        assert set(record["phases_seconds"]) == {"pack", "communication", "unpack", "stencil", "total"}
        assert all(len(samples) == 2 for samples in record["phases_seconds"].values())
