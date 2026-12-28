# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-License-Identifier: GPL-3.0-or-later
"""Out-of-place transpose ``B[j, i] = A[i, j]``.

No loop order reads ``A`` and writes ``B`` contiguously.
The sweep blocks the rows of ``A`` or permutes ``A``.

Source: Springer et al., ARRAY at PLDI'17. Chatterjee et al., ICS'99.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays


N = dace.symbol("N")


@dace.program
def transpose(A: dace.float64[N, N], B: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N] @ dace.ScheduleType.Sequential:
        B[j, i] = A[i, j]


def oracle(A: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"B": A.T.copy()}


def make_inputs(n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"A": numpy.random.default_rng(seed).random((n, n))}


def run_closure(inputs: Arrays, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Return a runner that binds a fresh output."""

    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[numpy.generic]]:
        B = numpy.zeros((n, n))
        sdfg(A=inputs["A"].copy(), B=B, N=n)
        return {"B": B}

    return run
