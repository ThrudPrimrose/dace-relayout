# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k23 FFT3D reshape isolate (K3-dist) -- slab versus pencil redistribution.

Minimal distributed-FFT layout kernel: a complex 3D field ``A[Nx, Ny, Nz]``
is partitioned across ``Pr`` ranks, locally transposed/packed to contiguous
rank buckets, exchanged (Alltoall emulation), and consumed by a 3D FFT.

Layouts: slab (1D partition along ``z``, one Alltoall, ``P-1`` messages)
versus pencil (2D partition along ``y``/``z``, two Alltoalls). Slab wins at
low rank counts; pencil wins once per-message payload drops below the
bandwidth-delay product. cuFFT mandates unit-stride local axes, so the local
repack before exchange is compulsory.

Fortran mapping: Fortran ``A(Nx, Ny, Nz)`` column-major (``Nx`` fastest)
mirrors numpy ``A[Nz, Ny, Nx]`` row-major (``Nx`` fastest). Logical
``(x, y, z)`` indices are identical; physical contiguity is mirrored.

Numpy-only isolate: no SDFG (numpy has no FFT library node here); the slab
and pencil partition plans and payload-equal packing are the layout decision.
"""

import dace
import numpy


Nx, Ny, Nz, Pr = (dace.symbol(s, dtype=dace.int64, positive=True) for s in ("Nx", "Ny", "Nz", "Pr"))


def slab_partition(nz: int, ranks: int, rank: int) -> tuple[int, int]:
    """Contiguous z-slab owned by rank."""
    base = nz // ranks
    rem = nz % ranks
    start = rank * base + min(rank, rem)
    stop = start + base + (1 if rank < rem else 0)
    return start, stop


def pencil_partition(ny: int, nz: int, ranks: int, rank: int) -> tuple[int, int, int, int]:
    """Square-ish pencil: split y, then z (requires ranks to factor)."""
    import math

    py = int(math.isqrt(ranks))
    while ranks % py != 0:
        py -= 1
    pz = ranks // py
    ry, rz = divmod(rank, pz)[0], rank % pz
    y0, y1 = slab_partition(ny, py, ry)
    z0, z1 = slab_partition(nz, pz, rz)
    return y0, y1, z0, z1


def oracle(A: numpy.ndarray) -> dict[str, numpy.ndarray]:
    return {"F": numpy.fft.fftn(A)}


def pack_slab(A: numpy.ndarray, ranks: int) -> list[numpy.ndarray]:
    """Per-rank contiguous z-slabs (payloads equal across layouts)."""
    return [
        A[:, :, slab_partition(A.shape[2], ranks, r)[0] : slab_partition(A.shape[2], ranks, r)[1]].copy()
        for r in range(ranks)
    ]


def alltoall_emulate(blocks: list[numpy.ndarray]) -> list[numpy.ndarray]:
    """Identity payload exchange: emulates Alltoall message counts only."""
    return [b.copy() for b in blocks]


def make_inputs(nx: int, ny: int, nz: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    A = (rng.random((nx, ny, nz)) + 1j * rng.random((nx, ny, nz))).astype(numpy.complex128)
    return {"A": A}
