# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k22 halo-4D DDT isolate (K2) -- 4D stencil plus face-halo packing.

Minimal analogue of a 4D Wilson-Dirac spinor stencil: a complex scalar field
``psi[Nx, Ny, Nz, Nt]`` updated from its 8 nearest neighbours, plus explicit
x-face halo packing for GPU-aware MPI exchange.

The layout decision is the face dimension orientation and 128B alignment:
site-major AoS versus even-odd parity plus coalesced ``float4``/``double2``
face layout enabling zero-copy GPUDirect RDMA. Packing stays strided in the
wrong orientation (up to 40% of exchange time in MILC/QUDA reports).

Fortran mapping: Fortran ``psi(Nx, Ny, Nz, Nt)`` column-major (``Nx``
fastest) mirrors numpy ``psi[Nt, Nz, Ny, Nx]`` row-major (``Nx`` fastest)
when preserving contiguity. The reference below is row-major native with
logical ``(x, y, z, t)`` indices; a Fortran caller reverses extents.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


Nx, Ny, Nz, Nt = (dace.symbol(s) for s in ("Nx", "Ny", "Nz", "Nt"))


@dace.program
def halo4d_step(psi: dace.complex128[Nx, Ny, Nz, Nt], out: dace.complex128[Nx, Ny, Nz, Nt]) -> None:
    for x, y, z, t in dace.map[0:Nx, 0:Ny, 0:Nz, 0:Nt] @ dace.ScheduleType.Sequential:
        xm = psi[x - 1 if x > 0 else Nx - 1, y, z, t]
        xp = psi[x + 1 if x < Nx - 1 else 0, y, z, t]
        ym = psi[x, y - 1 if y > 0 else Ny - 1, z, t]
        yp = psi[x, y + 1 if y < Ny - 1 else 0, z, t]
        zm = psi[x, y, z - 1 if z > 0 else Nz - 1, t]
        zp = psi[x, y, z + 1 if z < Nz - 1 else 0, t]
        tm = psi[x, y, z, t - 1 if t > 0 else Nt - 1]
        tp = psi[x, y, z, t + 1 if t < Nt - 1 else 0]
        out[x, y, z, t] = psi[x, y, z, t] + 0.125 * (xm + xp + ym + yp + zm + zp + tm + tp)


def oracle(psi: numpy.ndarray) -> dict[str, numpy.ndarray]:
    rolled = sum(
        numpy.roll(psi, shift, axis)
        for shift, axis in [(1, 0), (-1, 0), (1, 1), (-1, 1), (1, 2), (-1, 2), (1, 3), (-1, 3)]
    )
    out = psi + 0.125 * rolled
    return {"out": out}


def pack_x_faces(psi: numpy.ndarray) -> dict[str, numpy.ndarray]:
    """Non-contiguous x-face halo buffers (the RDMA-hostile layout)."""
    return {"face_lo": psi[0].copy(), "face_hi": psi[-1].copy()}


def make_inputs(nx: int, ny: int, nz: int, nt: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    psi = (rng.random((nx, ny, nz, nt)) + 1j * rng.random((nx, ny, nz, nt))).astype(numpy.complex128)
    return {"psi": psi}


def run_closure(
    inputs: Arrays, nx: int, ny: int, nz: int, nt: int
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    makers = {"out": lambda: numpy.zeros((nx, ny, nz, nt), dtype=numpy.complex128)}
    return bind_run(inputs, makers, {"Nx": nx, "Ny": ny, "Nz": nz, "Nt": nt})
