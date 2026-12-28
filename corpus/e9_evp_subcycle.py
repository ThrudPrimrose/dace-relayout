# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sea-ice EVP subcycles: velocity ``u`` relaxes toward the wind and its neighbours.

    u_new[c] = u[c] + dt * (wind[c] - u[c]) / mass[c]
    u_new[c] += dt * stiff * (mean(neighbours[c]) - u[c])

The layout decision is contiguous thermodynamics against dynamics gathered through ``neigh[NC, deg]``.
This kernel is numpy only. It has no SDFG.
The Fortran ``neigh(NC, deg)`` holds the numpy ``neigh[deg, NC]``.
"""

import numpy


def oracle(
    u: numpy.ndarray,
    wind: numpy.ndarray,
    mass: numpy.ndarray,
    neigh: numpy.ndarray,
    steps: int,
    dt: float = 0.01,
    stiff: float = 0.5,
) -> dict[str, numpy.ndarray]:
    cur = u.copy()
    for _ in range(steps):
        mean_n = numpy.stack([cur[neigh[:, d]] for d in range(neigh.shape[1])], axis=1).mean(axis=1)
        cur = cur + dt * (wind - cur) / mass + dt * stiff * (mean_n - cur)
    return {"u": cur}


def make_inputs(nc: int, deg: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    u = rng.random(nc).astype(numpy.float64)
    wind = rng.random(nc).astype(numpy.float64)
    mass = (0.5 + rng.random(nc)).astype(numpy.float64)
    neigh = rng.integers(0, nc, size=(nc, deg)).astype(numpy.int64)
    return {"u": u, "wind": wind, "mass": mass, "neigh": neigh}
