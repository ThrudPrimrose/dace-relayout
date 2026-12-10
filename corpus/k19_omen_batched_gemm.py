# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k19 OMEN batched GEMM isolate -- one SSE inner step, layout-isolated.

Computes one scattering self-energy inner product per batch element::

    out[b, i, j] = sum_k Gb[b, i, k] * Hb[b, k, j]

Each ``(i, j)`` block is ``Norb x Norb``. The layout decision is the batch
orientation of ``Gb``/``Hb``: strided-batch versus localized-transposed
contiguous batch feeding batched cuBLAS/SBSMM (Law 3 AI threshold). The
operation is fully transparent to the batch order, so every candidate
reproduces the oracle.

Fortran mapping: Fortran ``Gb(M, M, B)`` column-major (``i`` fastest) holds
the same elements as numpy ``Gb[B, M, M]`` row-major (``j`` fastest) after
reversing axes. The numpy reference below is row-major native; a Fortran
caller passes the transposed extents ``(Norb, Norb, Batch)``.

Source: A. N. Ziogas et al., SC19, doi:10.1145/3295500.3357156,
arXiv:1912.10024, SDFG Sec. 6.4 batched GEMM step.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


Batch, Norb = dace.symbol("Batch"), dace.symbol("Norb")


@dace.program
def batched_gemm(
    Gb: dace.complex128[Batch, Norb, Norb],
    Hb: dace.complex128[Batch, Norb, Norb],
    out: dace.complex128[Batch, Norb, Norb],
) -> None:
    for b, i, j in dace.map[0:Batch, 0:Norb, 0:Norb] @ dace.ScheduleType.Sequential:
        acc = dace.complex128(0)
        for k in range(Norb):
            acc = acc + Gb[b, i, k] * Hb[b, k, j]
        out[b, i, j] = acc


def oracle(Gb: numpy.ndarray, Hb: numpy.ndarray) -> dict[str, numpy.ndarray]:
    """Row-major numpy reference: per-batch matmul."""
    return {"out": numpy.matmul(Gb, Hb)}


def make_inputs(batch: int, norb: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)

    def cplx(*shape: int) -> npt.NDArray[numpy.complex128]:
        return (rng.random(shape) + 1j * rng.random(shape)).astype(numpy.complex128)

    return {"Gb": cplx(batch, norb, norb), "Hb": cplx(batch, norb, norb)}


def run_closure(inputs: Arrays, batch: int, norb: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Bind fresh outputs each call."""
    makers = {"out": lambda: numpy.zeros((batch, norb, norb), dtype=numpy.complex128)}
    return bind_run(inputs, makers, {"Batch": batch, "Norb": norb})
