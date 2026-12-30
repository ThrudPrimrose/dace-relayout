# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Redistribution for a distributed 3-D FFT of ``A[Nx, Ny, Nz]``.

A slab partition needs one Alltoall. A pencil partition needs two with smaller messages.
The local repack before the exchange is the layout decision.
This kernel is numpy only. It has no SDFG.
A Fortran ``A(Nx, Ny, Nz)`` holds the numpy ``A[Nz, Ny, Nx]``.
"""

import numpy


def slab_partition(nz: int, ranks: int, rank: int) -> tuple[int, int]:
    """The contiguous z slab of one rank."""
    base = nz // ranks
    rem = nz % ranks
    start = rank * base + min(rank, rem)
    stop = start + base + (1 if rank < rem else 0)
    return start, stop


def oracle(A: numpy.ndarray) -> dict[str, numpy.ndarray]:
    return {"F": numpy.fft.fftn(A)}


def pack_slab(A: numpy.ndarray, ranks: int) -> list[numpy.ndarray]:
    """One contiguous z slab per rank."""
    return [
        A[:, :, slab_partition(A.shape[2], ranks, r)[0] : slab_partition(A.shape[2], ranks, r)[1]].copy()
        for r in range(ranks)
    ]


def make_inputs(nx: int, ny: int, nz: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    A = (rng.random((nx, ny, nz)) + 1j * rng.random((nx, ny, nz))).astype(numpy.complex128)
    return {"A": A}
