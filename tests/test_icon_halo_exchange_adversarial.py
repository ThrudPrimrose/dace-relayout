# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Adversarial but realistic checks for the ICON-inspired halo exchange."""

import importlib.util
import pathlib
from types import ModuleType

import numpy as np

HALO = pathlib.Path(__file__).parents[1] / "examples" / "initial_experiments" / "icon_halo_exchange.py"


def halo() -> ModuleType:
    """The exchange module: examples/ is not an importable package."""
    spec = importlib.util.spec_from_file_location("icon_halo_exchange", HALO)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_single_cell_self_loop_needs_no_peers() -> None:
    module = halo()
    # Serial single-column run: every mode must collapse to a self loop.
    for mode in ("blocked", "reversed", "unstructured"):
        field, nbr = module.make_mesh(1, 3, seed=0, mode=mode)
        assert nbr.shape == (1, 3)
        assert bool((nbr == 0).all())
        owner = np.array([0])
        exchanges = module.derive_exchange(nbr, owner)
        assert set(exchanges) == {0}
        assert exchanges[0].peers == ()
        assert exchanges[0].send == {}
        assert exchanges[0].recv == {}
        assert exchanges[0].counts == {}
        # Coefficients sum to one, so a self loop reproduces the field.
        np.testing.assert_allclose(module.reference(field, nbr), field)


def test_all_cells_on_one_rank_have_empty_exchange() -> None:
    module = halo()
    field, nbr = module.make_mesh(6, 2, seed=1, mode="blocked")
    owner = np.zeros(6, dtype=np.int64)
    exchanges = module.derive_exchange(nbr, owner)
    assert set(exchanges) == {0}
    assert exchanges[0].peers == ()
    assert exchanges[0].send == {}
    assert exchanges[0].recv == {}
    assert module.reference(field, nbr).shape == field.shape


def test_payload_bytes_match_fp64_columns() -> None:
    module = halo()
    # One column of three fp64 values is 24 bytes per cell.
    assert module.payload_bytes({1: 3}, 2) == {1: 48}
    assert module.payload_bytes({0: 2, 1: 1}, 4) == {0: 64, 1: 32}
    assert module.payload_bytes({}, 4) == {}
    # Real counts scale with levels times eight bytes.
    field_cells, nbr = module.make_mesh(8, 3, seed=2, mode="blocked")
    assert field_cells.shape == (8, 3)
    owner = np.array([0] * 4 + [1] * 4)
    counts = module.derive_exchange(nbr, owner)[0].counts
    payload = module.payload_bytes(counts, 3)
    for peer, count in counts.items():
        assert payload[peer] == count * 3 * 8


def test_unstructured_two_ranks_stay_symmetric() -> None:
    module = halo()
    field_cells, nbr = module.make_mesh(8, 2, seed=3, mode="unstructured")
    assert field_cells.shape == (8, 2)
    owner = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    exchanges = module.derive_exchange(nbr, owner)
    assert set(exchanges) == {0, 1}
    for rank, exchange in exchanges.items():
        assert tuple(sorted(exchange.peers)) == exchange.peers
        for peer in exchange.peers:
            assert peer != rank
            assert exchange.counts[peer] == len(exchange.recv[peer])
            assert len(exchange.recv[peer]) == len(set(exchange.recv[peer]))
            assert tuple(sorted(exchange.recv[peer])) == exchange.recv[peer]
            assert exchange.send[peer] == exchanges[peer].recv[rank]


def test_three_uneven_ranks_stay_symmetric() -> None:
    module = halo()
    field_cells, nbr = module.make_mesh(11, 2, seed=5, mode="blocked")
    assert field_cells.shape == (11, 2)
    owner = np.array([0] * 4 + [1] * 4 + [2] * 3)
    exchanges = module.derive_exchange(nbr, owner)
    assert set(exchanges) == {0, 1, 2}
    for rank, exchange in exchanges.items():
        assert tuple(sorted(exchange.peers)) == exchange.peers
        for peer in exchange.peers:
            assert peer != rank
            assert exchange.counts[peer] == len(exchange.recv[peer])
            assert exchange.send[peer] == exchanges[peer].recv[rank]
    # Payloads follow the same counts the exchange reports.
    for rank, exchange in exchanges.items():
        payload = module.payload_bytes(exchange.counts, 2)
        for peer, count in exchange.counts.items():
            assert payload[peer] == count * 2 * 8


def test_heavily_repeated_remote_source_arrives_once() -> None:
    module = halo()
    field, nbr = module.make_mesh(6, 2, seed=6, mode="blocked")
    owner = np.array([0, 0, 0, 1, 1, 1])
    # Two owned cells hammer the same remote cells repeatedly.
    nbr[0, 0] = 3
    nbr[0, 1] = 3
    nbr[0, 2] = 3
    nbr[1, 0] = 4
    nbr[1, 1] = 4
    exchanges = module.derive_exchange(nbr, owner)
    recv_cells = exchanges[0].recv[1]
    assert recv_cells.count(3) == 1
    assert recv_cells.count(4) == 1
    assert len(recv_cells) == len(set(recv_cells))
    assert exchanges[0].counts[1] == len(recv_cells)
    assert exchanges[0].send[1] == exchanges[1].recv[0]
    assert module.reference(field, nbr).shape == field.shape


def test_reversed_table_keeps_same_halo_sets() -> None:
    module = halo()
    blocked_field, blocked = module.make_mesh(9, 2, seed=4, mode="blocked")
    assert blocked_field.shape == (9, 2)
    reversed_field, reversed_table = module.make_mesh(9, 2, seed=4, mode="reversed")
    assert reversed_field.shape == (9, 2)
    owner = np.array([0] * 5 + [1] * 4)
    blocked_exchanges = module.derive_exchange(blocked, owner)
    reversed_exchanges = module.derive_exchange(reversed_table, owner)
    for rank in (0, 1):
        assert blocked_exchanges[rank].peers == reversed_exchanges[rank].peers
        for peer in blocked_exchanges[rank].peers:
            assert blocked_exchanges[rank].recv[peer] == reversed_exchanges[rank].recv[peer]
            assert blocked_exchanges[rank].send[peer] == reversed_exchanges[rank].send[peer]


def test_halo_replay_matches_reference() -> None:
    module = halo()
    field, nbr = module.make_mesh(8, 3, seed=8, mode="blocked")
    owner = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    exchanges = module.derive_exchange(nbr, owner)
    expected = module.reference(field, nbr)
    coeffs = (0.5, 0.2, 0.15, 0.15)
    for rank in (0, 1):
        exchange = exchanges[rank]
        # Halo values fetched once per needed remote cell.
        halo_rows: dict[int, np.ndarray] = {}
        for peer in exchange.peers:
            for halo_cell in exchange.recv[peer]:
                halo_rows[int(halo_cell)] = field[int(halo_cell)]
        owned_cells = [cell for cell in range(8) if int(owner[cell]) == rank]
        replayed = np.zeros((len(owned_cells), 3))
        for row, cell in enumerate(owned_cells):
            for level in range(3):
                total = coeffs[0] * field[cell, level]
                for pos in range(3):
                    source = int(nbr[cell, pos])
                    if int(owner[source]) == rank:
                        total += coeffs[pos + 1] * field[source, level]
                    else:
                        # Every nonlocal read must have halo cover.
                        assert source in halo_rows
                        total += coeffs[pos + 1] * halo_rows[source][level]
                replayed[row, level] = total
        np.testing.assert_allclose(replayed, expected[owned_cells])


def test_every_remote_read_is_covered_once() -> None:
    module = halo()
    field_cells, nbr = module.make_mesh(10, 2, seed=9, mode="unstructured")
    assert field_cells.shape == (10, 2)
    owner = np.array([0] * 5 + [1] * 5)
    exchanges = module.derive_exchange(nbr, owner)
    for rank, exchange in exchanges.items():
        # Independent need: remote cells each owned cell actually reads.
        want: dict[int, set[int]] = {}
        for cell in range(10):
            if int(owner[cell]) != rank:
                continue
            for source in nbr[cell].tolist():
                peer = int(owner[int(source)])
                if peer != rank:
                    want.setdefault(peer, set()).add(int(source))
        assert set(exchange.recv) == set(want)
        for peer, cells in exchange.recv.items():
            assert set(cells) == want[peer]
            assert len(cells) == len(set(cells))
            assert exchange.counts[peer] == len(cells)


def test_empty_middle_rank_is_skipped() -> None:
    module = halo()
    field_cells, nbr = module.make_mesh(6, 2, seed=7, mode="unstructured")
    assert field_cells.shape == (6, 2)
    # Rank 1 owns nothing; ranks stay sparse instead of compacted.
    owner = np.array([0, 0, 0, 2, 2, 2])
    exchanges = module.derive_exchange(nbr, owner)
    assert set(exchanges) == {0, 2}
    for rank, exchange in exchanges.items():
        for peer in exchange.peers:
            assert peer != rank
            assert exchange.counts[peer] == len(exchange.recv[peer])
            assert exchange.send[peer] == exchanges[peer].recv[rank]


def test_same_seed_gives_same_mesh() -> None:
    module = halo()
    field_one, table_one = module.make_mesh(7, 3, seed=42, mode="unstructured")
    field_two, table_two = module.make_mesh(7, 3, seed=42, mode="unstructured")
    np.testing.assert_array_equal(field_one, field_two)
    np.testing.assert_array_equal(table_one, table_two)
