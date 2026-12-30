# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Particle-in-cell deposit and migration.

``N`` particles deposit charge on ``grid[cells]``. Then they move between two ranks by cell.
The layout decisions are the particle storage (AoS, SoA or AoSoA) and the particle order.
Sorted particles reuse cache lines.
A Fortran ``P(V, N/V)`` holds the numpy ``P[N/V, V]``.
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
    """Return a runner that binds a zeroed grid. It runs the deposit only."""
    return bind_run(inputs, {"grid": lambda: numpy.zeros(cells, dtype=numpy.float64)}, {"N": n, "Cells": cells})
