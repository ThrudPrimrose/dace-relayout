# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON-inspired communicated stencil: single-rank reference and peer/halo derivation.

A cell-centered control kernel isolating layout from communication, not a dynamical-core
equation. State is ``F[c, k]`` over global cells and vertical levels; each cell reads itself and
three neighbors at the same level::

    out[c, k] = a0 * F[c, k] + a1 * F[n0, k] + a2 * F[n1, k] + a3 * F[n2, k]

Ownership is independent of local physical order. :func:`derive_exchange` builds the peer list
and per-peer send/receive indices from the same connectivity the reference uses, so replayed
ICON connectivity can replace the synthetic mesh without an API change.
"""

from dataclasses import dataclass

import numpy as np

__all__ = ["Exchange", "derive_exchange", "make_mesh", "payload_bytes", "reference"]

#: Fixed level coefficients, documented with the kernel.
COEFFS = (0.5, 0.2, 0.15, 0.15)

#: Itemsize of the fp64 fields the payload counts.
ITEMSIZE = 8


@dataclass(frozen=True, slots=True)
class Exchange:
    """One rank's logical exchange: peers and per-peer owned-source and halo indices."""

    peers: tuple[int, ...]
    send: dict[int, tuple[int, ...]]
    recv: dict[int, tuple[int, ...]]
    counts: dict[int, int]


def make_mesh(ncells: int, nlev: int, seed: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic fields and cell-neighbor table; ``mode`` is blocked, reversed or unstructured."""
    if ncells < 1 or nlev < 1:
        raise ValueError(f"mesh needs positive extents, got ncells={ncells} nlev={nlev}")
    if mode not in ("blocked", "reversed", "unstructured"):
        raise ValueError(f"unknown mesh mode {mode!r}")
    rng = np.random.default_rng(seed)
    cells = np.arange(ncells)
    ramp = cells[:, None] * nlev + np.arange(nlev)[None, :]
    field = (ramp % 17).astype(float) + rng.random((ncells, nlev)) * 0.25
    if mode == "unstructured":
        table = np.stack(
            [rng.permutation(ncells) for _ in range(3)],
            axis=1,
        ).astype(np.int64)
        table[0, :] = [0, 0, 0] if ncells == 1 else table[0, :]
        return field, table
    table = np.stack(
        [(cells - 1) % ncells, (cells + 1) % ncells, (cells * 7 + 3) % ncells],
        axis=1,
    ).astype(np.int64)
    if mode == "reversed":
        table = table[:, ::-1].copy()
    return field, table


def reference(field: np.ndarray, nbr: np.ndarray, coeffs: tuple[float, ...] = COEFFS) -> np.ndarray:
    """Full-array oracle, no ownership; the ground truth every distributed check compares against."""
    a0, a1, a2, a3 = coeffs
    gathered = field[nbr]
    return a0 * field + a1 * gathered[:, 0, :] + a2 * gathered[:, 1, :] + a3 * gathered[:, 2, :]


def derive_exchange(nbr: np.ndarray, owner: np.ndarray) -> dict[int, Exchange]:
    """Peer lists and per-peer indices from the neighbor table and a rank per cell.

    ``send[r][p]`` holds r's owned cells peer p needs; ``recv[r][p]`` holds the remote cells r
    needs from p, each deduplicated and sorted. Every nonlocal read resolves to exactly one source.
    """
    ncells = nbr.shape[0]
    if owner.shape != (ncells,):
        raise ValueError(f"owner covers {owner.shape}, neighbor table has {ncells} cells")
    if bool((nbr < 0).any()) or bool((nbr >= ncells).any()):
        raise ValueError("neighbor table holds an out-of-range cell")
    ranks = sorted({int(rank) for rank in owner.tolist()})
    owned: dict[int, list[int]] = {rank: [] for rank in ranks}
    for cell in range(ncells):
        owned[int(owner[cell])].append(cell)
    covered = sorted(cell for cells in owned.values() for cell in cells)
    if covered != list(range(ncells)):
        raise ValueError("owned sets must partition all cells")

    needed: dict[int, dict[int, set[int]]] = {rank: {} for rank in ranks}
    for rank in ranks:
        for cell in owned[rank]:
            for peer in {int(owner[source]) for source in nbr[cell].tolist()}:
                if peer != rank:
                    needed[rank].setdefault(peer, set()).update(
                        source for source in nbr[cell].tolist() if int(owner[source]) == peer
                    )
    result: dict[int, Exchange] = {}
    for rank in ranks:
        peers = tuple(sorted(needed[rank]))
        send: dict[int, tuple[int, ...]] = {}
        recv: dict[int, tuple[int, ...]] = {}
        counts: dict[int, int] = {}
        for peer in peers:
            recv_cells = tuple(sorted(needed[rank][peer]))
            send_cells = tuple(sorted(needed[peer][rank]))
            recv[peer] = recv_cells
            send[peer] = send_cells
            counts[peer] = len(recv_cells)
        result[rank] = Exchange(peers=peers, send=send, recv=recv, counts=counts)
    return result


def payload_bytes(counts: dict[int, int], nlev: int) -> dict[int, int]:
    """Byte payload per peer for one exchange of ``nlev``-tall cell columns."""
    return {peer: count * nlev * ITEMSIZE for peer, count in counts.items()}
