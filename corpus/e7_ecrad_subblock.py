# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ecRad flux kernel: ``flux[jg, jk, c] = trans[jg, jk] * src[jg, jk, c]``.

It runs over ``ng`` wavelengths, ``nlev`` levels and ``ncol`` columns in blocks of ``nproma_sub``.
The layout decisions are subblocking, loop order and the size of ``ng``.

The Fortran ``flux(ng, nlev, ncol)`` holds the numpy ``flux[ncol, nlev, ng]``.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


Ng, Nlev, Ncol = (dace.symbol(s) for s in ("Ng", "Nlev", "Ncol"))


@dace.program
def ecrad_flux(
    trans: dace.float64[Ng, Nlev],
    src: dace.float64[Ng, Nlev, Ncol],
    flux: dace.float64[Ng, Nlev, Ncol],
) -> None:
    for g, k, c in dace.map[0:Ng, 0:Nlev, 0:Ncol] @ dace.ScheduleType.Sequential:
        flux[g, k, c] = trans[g, k] * src[g, k, c]


def oracle(trans: numpy.ndarray, src: numpy.ndarray) -> dict[str, numpy.ndarray]:
    return {"flux": trans[:, :, None] * src}


def oracle_subblocked(trans: numpy.ndarray, src: numpy.ndarray, sub: int) -> dict[str, numpy.ndarray]:
    ng, nlev, ncol = src.shape
    flux = numpy.zeros_like(src)
    for c0 in range(0, ncol, sub):
        c1 = min(c0 + sub, ncol)
        flux[:, :, c0:c1] = trans[:, :, None] * src[:, :, c0:c1]
    return {"flux": flux}


def make_inputs(ng: int, nlev: int, ncol: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    trans = rng.random((ng, nlev)).astype(numpy.float64)
    src = rng.random((ng, nlev, ncol)).astype(numpy.float64)
    return {"trans": trans, "src": src}


def run_closure(
    inputs: Arrays, ng: int, nlev: int, ncol: int
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Return a runner that binds a zeroed flux."""
    return bind_run(inputs, {"flux": lambda: numpy.zeros((ng, nlev, ncol))}, {"Ng": ng, "Nlev": nlev, "Ncol": ncol})
