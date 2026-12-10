# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""e7 ecRad subblock isolate -- wavelength versus horizontal parallelism.

Minimal ecRad layout kernel: shortwave/longwave fluxes over ``ng``
wavelengths, ``nlev`` levels, and ``ncol`` reduced-grid columns processed in
``nproma_sub``-sized subblocks so one subblock stays resident::

    flux[jg, jk, c] = trans[jg, jk] * src[jg, jk, c]

Layout decisions: ``(ng, nlev, nproma_sub)`` subblocking (T1), horizontal
``GANG`` plus wavelength ``WORKER VECTOR`` without transposing loops (T2),
and gas-optics spectral shrink of ``ng`` (T3). Both loop orders are tested
against the same oracle.

Fortran mapping: Fortran ``flux(ng, nlev, ncol)`` column-major (``ng``
fastest) mirrors numpy ``flux[ncol, nlev, ng]`` row-major (``ng`` fastest).
Logical ``(jg, jk, c)`` indices are identical.
"""

import dace
import numpy


Ng, Nlev, Ncol = (dace.symbol(s) for s in ("Ng", "Nlev", "Ncol"))


@dace.program
def ecrad_flux(
    trans: dace.float64[Ng, Nlev],
    src: dace.float64[Ng, Nlev, Ncol],
    flux: dace.float64[Ng, Nlev, Ncol],
):
    for g, k, c in dace.map[0:Ng, 0:Nlev, 0:Ncol] @ dace.ScheduleType.Sequential:
        flux[g, k, c] = trans[g, k] * src[g, k, c]


def oracle(trans: numpy.ndarray, src: numpy.ndarray) -> dict[str, numpy.ndarray]:
    return {"flux": trans[:, :, None] * src if src.ndim == 3 else trans * src}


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


def run_closure(inputs: dict[str, numpy.ndarray], ng: int, nlev: int, ncol: int):
    """Bind a fresh zeroed flux each call."""

    def run(sdfg) -> dict[str, numpy.ndarray]:
        flux = numpy.zeros((ng, nlev, ncol), dtype=numpy.float64)
        sdfg(trans=inputs["trans"].copy(), src=inputs["src"].copy(), flux=flux, Ng=ng, Nlev=nlev, Ncol=ncol)
        return {"flux": flux}

    return run
