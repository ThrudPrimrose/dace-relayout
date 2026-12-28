# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""PolyBench atax: ``y = A^T (A x)``.

    tmp[i] = sum_j A[i,j] * x[j]     reads rows of A
    y[j]   = sum_i A[i,j] * tmp[i]   reads columns of A

The two nests read ``A`` in both orientations. No single layout suits both.
The sweep permutes ``A``.
The nests are reductions, not BLAS calls. A BLAS call packs its operands and hides the layout.

Source: Pouchet and Yuki, PolyBench/C 4.2. Ziogas et al., NPBench, ICS'21.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


M, N = dace.symbol("M"), dace.symbol("N")


@dace.program
def atax(A: dace.float64[M, N], x: dace.float64[N], y: dace.float64[N]) -> None:
    tmp = numpy.zeros((M,), dace.float64)  # the loop accumulates into it
    for i, j in dace.map[0:M, 0:N] @ dace.ScheduleType.Sequential:
        tmp[i] += A[i, j] * x[j]
    for i, j in dace.map[0:M, 0:N] @ dace.ScheduleType.Sequential:
        y[j] += A[i, j] * tmp[i]


def oracle(A: npt.NDArray[numpy.float64], x: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.float64]]:
    tmp = A @ x
    return {"y": A.T @ tmp}


def make_inputs(m: int, n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    rng = numpy.random.default_rng(seed)
    return {"A": rng.random((m, n)), "x": rng.random(n)}


def run_closure(inputs: Arrays, m: int, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(inputs, {"y": lambda: numpy.zeros(n)}, {"M": m, "N": n})
