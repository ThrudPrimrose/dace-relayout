# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k20 OMEN window isolate -- consumer-only contraction, layout-isolated.

Computes the SSE energy-window accumulation without the producer::

    Sigma[a, eo, i, j] += sum_w G[a, eo + W - 1 - w, i, k] * D[w, k, j]

``G`` is the shared transient whose batch-axis order is the decision:
consumer-preferred ``(NA, NE, M, M)`` keeps each atom's energy window
contiguous across the ``W`` passes; producer-preferred ``(NE, NA, M, M)``
makes the window large-stride. The permute is transparent.

Fortran mapping: Fortran ``G(NE, NA, M, M)`` column-major (``NE`` fastest)
mirrors numpy ``G[NA, NE, M, M]`` row-major (last ``M`` fastest). Keep the
logical ``(a, e)`` indices identical; only the physical order differs.

Source: A. N. Ziogas et al., SC19, doi:10.1145/3295500.3357156,
arXiv:1912.10024; relayout k10 without the producer nest.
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
    """Fresh zeroed Sigma each call."""
    makers = {"Sigma": lambda: numpy.zeros((na, ne - W, M, M), dtype=numpy.complex128)}
    return bind_run(inputs, makers, {"NA": na, "NE": ne})
