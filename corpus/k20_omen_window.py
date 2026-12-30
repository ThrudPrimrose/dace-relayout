# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The consumer phase of ``k10`` alone.

    Sigma[a, eo, i, j] += sum_w G[a, eo + W - 1 - w, i, k] * D[w, k, j]

The sweep orders the atom and energy axes of ``G``.
A Fortran ``G(NE, NA, M, M)`` holds the numpy ``G[NA, NE, M, M]``.

Source: Ziogas et al., SC'19, arXiv:1912.10024.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


NA, NE = dace.symbol("NA"), dace.symbol("NE")
M = 4
W = 3


@dace.program
def omen_window(
    G: dace.complex128[NA, NE, M, M],
    D: dace.complex128[W, M, M],
    Sigma: dace.complex128[NA, NE - W, M, M],
) -> None:
    for a, eo, i, j, w, k in dace.map[0:NA, 0 : NE - W, 0:M, 0:M, 0:W, 0:M] @ dace.ScheduleType.Sequential:
        Sigma[a, eo, i, j] += G[a, eo + W - 1 - w, i, k] * D[w, k, j]


def oracle(G: numpy.ndarray, D: numpy.ndarray) -> dict[str, numpy.ndarray]:
    na, ne = G.shape[0], G.shape[1]
    eout = ne - W
    Sigma = numpy.zeros((na, eout, M, M), dtype=numpy.complex128)
    for a in range(na):
        for eo in range(eout):
            acc = numpy.zeros((M, M), dtype=numpy.complex128)
            for w in range(W):
                acc = acc + G[a, eo + W - 1 - w] @ D[w]
            Sigma[a, eo] = acc
    return {"Sigma": Sigma}


def make_inputs(na: int, ne: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)

    def cplx(*shape: int) -> npt.NDArray[numpy.complex128]:
        return (rng.random(shape) + 1j * rng.random(shape)).astype(numpy.complex128)

    return {"G": cplx(na, ne, M, M), "D": cplx(W, M, M)}


def run_closure(inputs: Arrays, na: int, ne: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Return a runner that binds a zeroed ``Sigma``."""
    makers = {"Sigma": lambda: numpy.zeros((na, ne - W, M, M), dtype=numpy.complex128)}
    return bind_run(inputs, makers, {"NA": na, "NE": ne})
