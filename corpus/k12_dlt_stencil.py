# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k12 Dimension-Lifted Transposition (DLT) -- a 1D 3-point stencil under a blocked layout.

    y[i] = w0*x[i-1] + w1*x[i] + w2*x[i+1]

The DLT layout cuts the flat array ``x`` into ``[N/V, V]`` (Block) and transposes it to ``[V, N/V]``
(Permute), so the V lanes of a vector read V consecutive blocks and the three shifted streams
``x[i-1] / x[i] / x[i+1]`` stay aligned. The sweep exercises that layout over ``x`` for each V
(a boundary-crossing neighbor access: the offset indices ``x[i-1]``/``x[i+1]`` cross block borders).

Source: Henretty et al., CC'11 (data-layout transformation for SIMD stencils).
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N = dace.symbol("N")
W0, W1, W2 = 0.25, 0.5, 0.25


@dace.program
def stencil(x: dace.float64[N], y: dace.float64[N]) -> None:
    for i in dace.map[1 : N - 1] @ dace.ScheduleType.Sequential:
        y[i] = W0 * x[i - 1] + W1 * x[i] + W2 * x[i + 1]


def oracle(x: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.float64]]:
    y = numpy.zeros_like(x)  # boundaries y[0], y[-1] are never written -> 0
    y[1:-1] = W0 * x[:-2] + W1 * x[1:-1] + W2 * x[2:]
    return {"y": y}


def make_inputs(n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"x": numpy.random.default_rng(seed).random(n)}


def run_closure(inputs: Arrays, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(inputs, {"y": lambda: numpy.zeros(n)}, {"N": n})
