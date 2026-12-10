# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k24 PIC sort-migrate isolate (K4) -- cell sort plus migration.

Minimal particle-in-cell layout kernel: ``N`` particles with positions
``pos[N]`` in ``[0, cells)`` and weights ``w[N]`` deposit charge onto a grid
``grid[cells]`` (atomic-add analogue via numpy add-at), then migrate
particles across two simulated ranks by cell split.

Layout decisions: AoS versus SoA versus AoSoA-32 particle storage (all
touched at the same index, so packing is transparent), plus periodic
cell/SFC sorting amortized over steps and MPI migration by spatial boxes.
Unsorted particles scatter atomics randomly; sorted ones reuse cache lines.

Fortran mapping: Fortran ``pos(N)``, ``w(N)`` column-major vectors match
numpy ``pos[N]`` row-major vectors elementwise; the 2D AoSoA view Fortran
``P(V, N/V)`` mirrors numpy ``P[N/V, V]``.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N, Cells = dace.symbol("N"), dace.symbol("Cells")


@dace.program
def pic_deposit(pos: dace.int64[N], w: dace.float64[N], grid: dace.float64[Cells]) -> None:
    for i in dace.map[0:N] @ dace.ScheduleType.Sequential:
        grid[pos[i]] += w[i]


def oracle(pos: numpy.ndarray, w: numpy.ndarray, cells: int) -> dict[str, numpy.ndarray]:
    grid = numpy.zeros(cells, dtype=numpy.float64)
    numpy.add.at(grid, pos, w)
    return {"grid": grid}


def sort_by_cell(pos: numpy.ndarray, w: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    order = numpy.argsort(pos, kind="stable")
    return pos[order], w[order]


def migrate_split(
    pos: numpy.ndarray, w: numpy.ndarray, cells: int
) -> tuple[dict[str, numpy.ndarray], dict[str, numpy.ndarray]]:
    mid = cells // 2
    left = pos < mid
    return {"pos": pos[left], "w": w[left]}, {"pos": pos[~left], "w": w[~left]}


def make_inputs(n: int, cells: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    pos = rng.integers(0, cells, size=n).astype(numpy.int64)
    w = rng.random(n).astype(numpy.float64)
    return {"pos": pos, "w": w}


def run_closure(inputs: Arrays, n: int, cells: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Bind a fresh zeroed grid each call (deposit only; sorting/migration are host helpers)."""
    return bind_run(inputs, {"grid": lambda: numpy.zeros(cells, dtype=numpy.float64)}, {"N": n, "Cells": cells})
