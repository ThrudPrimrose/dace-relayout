# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""PolyBench BiCG: ``q = A p`` and ``s = A^T r``.

    q[i] = sum_j A[i,j] * p[j]     reads rows of A
    s[j] = sum_i A[i,j] * r[i]     reads columns of A

One nest reads ``A[N, M]`` in both orientations. No single layout suits both.
The sweep permutes ``A``.
The reductions are not BLAS calls. A BLAS call packs its operands and hides the layout.

Source: Pouchet and Yuki, PolyBench/C 4.2. Ziogas et al., NPBench, ICS'21.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def bicg(A: dace.float64[N, M], p: dace.float64[M], r: dace.float64[N], q: dace.float64[N], s: dace.float64[M]) -> None:
    for i, j in dace.map[0:N, 0:M] @ dace.ScheduleType.Sequential:
        q[i] += A[i, j] * p[j]
        s[j] += A[i, j] * r[i]


def oracle(
    A: npt.NDArray[numpy.float64], p: npt.NDArray[numpy.float64], r: npt.NDArray[numpy.float64]
) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"q": (A * p[None, :]).sum(axis=1), "s": (A * r[:, None]).sum(axis=0)}


def make_inputs(n: int, m: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    rng = numpy.random.default_rng(seed)
    return {"A": rng.random((n, m)), "p": rng.random(m), "r": rng.random(n)}


def run_closure(inputs: Arrays, n: int, m: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(inputs, {"q": lambda: numpy.zeros(n), "s": lambda: numpy.zeros(m)}, {"N": n, "M": m})
