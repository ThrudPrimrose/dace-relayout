# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tracer advection on a triangular C-grid.

    out[c, k] = q[c, k] - dt * sum_e edge_vel[e, k] * w[e, c] / area[c]

The layout decisions are the gathered field (``[N, NL]`` or ``[NL, N]``),
the connectivity (``[NE, 2]`` or ``[2, NE]``) and the halo packing.

The Fortran ``q(nproma, nlev)`` holds the numpy ``q[nlev, nproma]``.
The reference uses ``q[NC, NL]``.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


NC, NE, NL = (dace.symbol(s) for s in ("NC", "NE", "NL"))


@dace.program
def tracer_step(
    q: dace.float64[NC, NL],
    edge_vel: dace.float64[NE, NL],
    weights: dace.float64[NC, NE],
    area: dace.float64[NC],
    out: dace.float64[NC, NL],
) -> None:
    for c, k in dace.map[0:NC, 0:NL] @ dace.ScheduleType.Sequential:
        acc = dace.float64(0)
        for e in range(NE):
            acc = acc + edge_vel[e, k] * weights[c, e]
        out[c, k] = q[c, k] - 0.1 * acc / area[c]


def oracle(
    q: numpy.ndarray, edge_vel: numpy.ndarray, weights: numpy.ndarray, area: numpy.ndarray
) -> dict[str, numpy.ndarray]:
    return {"out": q - 0.1 * (weights @ edge_vel) / area[:, None]}


def make_inputs(nc: int, ne: int, nl: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    q = rng.random((nc, nl)).astype(numpy.float64)
    edge_vel = rng.random((ne, nl)).astype(numpy.float64)
    weights = (rng.random((nc, ne)) < 0.3).astype(numpy.float64)
    area = (0.5 + rng.random(nc)).astype(numpy.float64)
    return {"q": q, "edge_vel": edge_vel, "weights": weights, "area": area}


def run_closure(
    inputs: Arrays, nc: int, ne: int, nl: int
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Return a runner that binds a fresh output."""
    return bind_run(inputs, {"out": lambda: numpy.zeros((nc, nl))}, {"NC": nc, "NE": ne, "NL": nl})
