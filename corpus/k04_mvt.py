# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""PolyBench mvt: one matrix read in both orientations.

    x1[i] = sum_j A[i,j] * y1[j]     reads rows of A
    x2[j] = sum_i A[i,j] * y2[i]     reads columns of A

No single layout of ``A`` suits both nests. The sweep permutes ``A``.
The reductions are not BLAS calls. A BLAS call packs its operands and hides the layout.

Source: Pouchet and Yuki, PolyBench/C 4.2. Ziogas et al., NPBench, ICS'21.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N = dace.symbol("N")


@dace.program
def mvt(
    A: dace.float64[N, N], y1: dace.float64[N], y2: dace.float64[N], x1: dace.float64[N], x2: dace.float64[N]
) -> None:
    for i, j in dace.map[0:N, 0:N] @ dace.ScheduleType.Sequential:
        x1[i] += A[i, j] * y1[j]
        x2[j] += A[i, j] * y2[i]


def oracle(
    A: npt.NDArray[numpy.float64], y1: npt.NDArray[numpy.float64], y2: npt.NDArray[numpy.float64]
) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"x1": (A * y1[None, :]).sum(axis=1), "x2": (A * y2[:, None]).sum(axis=0)}


def make_inputs(n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    rng = numpy.random.default_rng(seed)
    return {"A": rng.random((n, n)), "y1": rng.random(n), "y2": rng.random(n)}


def run_closure(inputs: Arrays, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(inputs, {"x1": lambda: numpy.zeros(n), "x2": lambda: numpy.zeros(n)}, {"N": n})
