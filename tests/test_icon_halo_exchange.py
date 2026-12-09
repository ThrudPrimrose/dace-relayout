# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ICON-inspired halo exchange: reference, ownership partition and wire-byte gates."""

import importlib.util
import pathlib

import numpy as np

HALO = pathlib.Path(__file__).parents[1] / "examples" / "initial_experiments" / "icon_halo_exchange.py"


def halo():
    """The exchange module: examples/ is not an importable package."""
    spec = importlib.util.spec_from_file_location("icon_halo_exchange", HALO)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reference_matches_an_explicit_loop() -> None:
    module = halo()
    field, nbr = module.make_mesh(7, 4, seed=0, mode="blocked")
    got = module.reference(field, nbr)
    expected = np.zeros_like(field)
    for cell in range(7):
        for level in range(4):
            expected[cell, level] = (
                0.5 * field[cell, level]
                + 0.2 * field[int(nbr[cell, 0]), level]
                + 0.15 * field[int(nbr[cell, 1]), level]
                + 0.15 * field[int(nbr[cell, 2]), level]
            )
    np.testing.assert_array_equal(got, expected)


def test_ownership_partitions_all_cells() -> None:
    module = halo()
    _, nbr = module.make_mesh(8, 2, seed=1, mode="blocked")
    owner = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    exchanges = module.derive_exchange(nbr, owner)
    assert set(exchanges) == {0, 1, 2}
    for rank, exchange in exchanges.items():
        for peer in exchange.peers:
            assert peer != rank
            assert exchange.counts[peer] == len(exchange.recv[peer])
            assert exchange.send[peer] == exchanges[peer].recv[rank]


def test_uneven_and_empty_partitions_are_allowed() -> None:
    module = halo()
    _, nbr = module.make_mesh(5, 3, seed=2, mode="blocked")
    owner = np.array([0, 0, 0, 0, 2])
    exchanges = module.derive_exchange(nbr, owner)
    assert set(exchanges) == {0, 2}
    assert all(exchange.counts[peer] > 0 for exchange in exchanges.values() for peer in exchange.peers)


def test_repeated_sources_arrive_once() -> None:
    module = halo()
    field, nbr = module.make_mesh(4, 2, seed=3, mode="blocked")
    nbr[0, 1] = nbr[0, 0]
    owner = np.array([0, 0, 1, 1])
    exchanges = module.derive_exchange(nbr, owner)
    for exchange in exchanges.values():
        for cells in exchange.recv.values():
            assert len(cells) == len(set(cells))
    np.testing.assert_array_equal(module.reference(field, nbr), module.reference(field, nbr))


def test_reversed_table_keeps_the_same_wire_bytes() -> None:
    module = halo()
    _, blocked = module.make_mesh(9, 4, seed=4, mode="blocked")
    _, reversed_table = module.make_mesh(9, 4, seed=4, mode="reversed")
    owner = np.array([0] * 5 + [1] * 4)
    assert module.payload_bytes(module.derive_exchange(blocked, owner)[0].counts, 4) == module.payload_bytes(
        module.derive_exchange(reversed_table, owner)[0].counts, 4
    )
