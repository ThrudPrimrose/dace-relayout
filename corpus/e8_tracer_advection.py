# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""e8 triangular C-grid tracer advection isolate -- ICON ocean analogue.

Minimal tracer transport on a triangular C-grid: cell tracer ``q[NC, NL]``
advected by edge-normal velocities through edge-to-cell connectivity::

    out[c, k] = q[c, k] - dt * sum_e edge_vel[e, k] * w[e, c] / area[c]

with fixed interpolation weights ``w`` and per-cell connectivity lists.
Layout decisions mirror e6: gathered field ``[N, NL]`` versus ``[NL, N]``
plus connectivity ``[NE, 2]`` AoS versus ``[2, NE]`` SoA, and halo packing
for the exchange. Column physics stays level-sequential when vertically
implicit.

Fortran mapping: Fortran ``q(nproma, nlev)`` column-major (``nproma``
fastest) mirrors numpy ``q[nlev, nproma]`` row-major; the reference below
is row-major native ``q[NC, NL]`` with identical logical ``(c, k)`` indices.
"""

import dace
import numpy


NC, NE, NL = (dace.symbol(s) for s in ("NC", "NE", "NL"))


@dace.program
def tracer_step(
    q: dace.float64[NC, NL],
    edge_vel: dace.float64[NE, NL],
    weights: dace.float64[NC, NE],
    area: dace.float64[NC],
    out: dace.float64[NC, NL],
):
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


def run_closure(inputs: dict[str, numpy.ndarray], nc: int, ne: int, nl: int):
    """Bind a fresh output each call."""

    def run(sdfg) -> dict[str, numpy.ndarray]:
        out = numpy.zeros((nc, nl), dtype=numpy.float64)
        sdfg(
            q=inputs["q"].copy(),
            edge_vel=inputs["edge_vel"].copy(),
            weights=inputs["weights"].copy(),
            area=inputs["area"].copy(),
            out=out,
            NC=nc,
            NE=ne,
            NL=nl,
        )
        return {"out": out}

    return run
