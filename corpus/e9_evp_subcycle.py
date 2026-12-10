# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""e9 EVP subcycle isolate -- sea-ice dynamics mini-app.

Minimal elastic-viscous-plastic subcycling: ice velocity ``u[NC]`` relaxed
toward wind forcing with column-contiguous thermodynamics plus indirect
neighbor dynamics::

    u_new[c] = u[c] + dt * (wind[c] - u[c]) / mass[c]
    u_new[c] += dt * stiff * (mean(neighbours[c]) - u[c])

run for ``steps`` subcycles per advective step. Layout decisions: thermo
arrays level/column-contiguous versus dynamics gathered through
``neigh[NC, deg]`` connectivity, matching the ocean halo analogue.

Fortran mapping: Fortran ``u(nproma)`` vectors match numpy ``u[NC]``
elementwise; ``neigh(NC, deg)`` column-major mirrors numpy ``neigh[deg, NC]``
transposed when preserving contiguity. Logical ``(c, n)`` indices match.

Numpy-only isolate: no SDFG; the subcycle count and neighbour-gather layout
are exposed through the oracle's parameters.
"""

import dace
import numpy


NC, Deg = (dace.symbol(s) for s in ("NC", "Deg"))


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
