# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Elementwise matrix addition ``C = A + B`` over ``[N, N]``.

The layout decision is the storage of ``B``: row-major, column-major or row panels.
``A`` and ``C`` stay row-major.

Source: Chatterjee et al., ICS'99, on blocked layouts.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N = dace.symbol("N")


@dace.program
def matrix_add(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N] @ dace.ScheduleType.Sequential:
        C[i, j] = A[i, j] + B[i, j]


def oracle(A: npt.NDArray[numpy.float64], B: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"C": A + B}


def make_inputs(n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    rng = numpy.random.default_rng(seed)
    return {"A": rng.random((n, n)), "B": rng.random((n, n))}


def run_closure(inputs: Arrays, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(inputs, {"C": lambda: numpy.zeros((n, n))}, {"N": n})
