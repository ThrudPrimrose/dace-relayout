# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Batched matrix product ``out[b, i, j] = sum_k Gb[b, i, k] * Hb[b, k, j]``.

The layout decision is the batch orientation of ``Gb`` and ``Hb``.
A Fortran ``Gb(M, M, B)`` holds the numpy ``Gb[B, M, M]`` with the axes reversed.

Source: Ziogas et al., SC'19, arXiv:1912.10024.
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
    """One matrix product per batch element."""
    return {"out": numpy.matmul(Gb, Hb)}


def make_inputs(batch: int, norb: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)

    def cplx(*shape: int) -> npt.NDArray[numpy.complex128]:
        return (rng.random(shape) + 1j * rng.random(shape)).astype(numpy.complex128)

    return {"Gb": cplx(batch, norb, norb), "Hb": cplx(batch, norb, norb)}


def run_closure(inputs: Arrays, batch: int, norb: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Return a runner that binds fresh outputs."""
    makers = {"out": lambda: numpy.zeros((batch, norb, norb), dtype=numpy.complex128)}
    return bind_run(inputs, makers, {"Batch": batch, "Norb": norb})
