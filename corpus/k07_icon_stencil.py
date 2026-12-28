# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON stencil on a 3-D field ``A[NI, NJ, NK]``. ``K`` is the vertical axis.

    out[i,j,k] = WV*(A[i,j,k-1] + A[i,j,k+1])
               + WH*(A[i-1,j,k] + A[i+1,j,k] + A[i,j-1,k] + A[i,j+1,k])

The sweep tries every dimension order of ``A``.
``K`` last makes each level column contiguous. This is the vertical-first order.
A horizontal axis last makes each row contiguous. ICON's Fortran order is horizontal-first.
Boundary cells stay zero.

Source: Zaengl et al., QJRMS 141, 2015. Giorgetta et al., GMD 2022.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays


NI, NJ, NK = dace.symbol("NI"), dace.symbol("NJ"), dace.symbol("NK")
WV, WH = 0.5, 0.25


@dace.program
def stencil(A: dace.float64[NI, NJ, NK], out: dace.float64[NI, NJ, NK]) -> None:
    for i, j, k in dace.map[1 : NI - 1, 1 : NJ - 1, 1 : NK - 1] @ dace.ScheduleType.Sequential:
        out[i, j, k] = WV * (A[i, j, k - 1] + A[i, j, k + 1]) + WH * (
            A[i - 1, j, k] + A[i + 1, j, k] + A[i, j - 1, k] + A[i, j + 1, k]
        )


def oracle(A: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.float64]]:
    out = numpy.zeros_like(A)  # boundary faces stay 0
    out[1:-1, 1:-1, 1:-1] = WV * (A[1:-1, 1:-1, :-2] + A[1:-1, 1:-1, 2:]) + WH * (
        A[:-2, 1:-1, 1:-1] + A[2:, 1:-1, 1:-1] + A[1:-1, :-2, 1:-1] + A[1:-1, 2:, 1:-1]
    )
    return {"out": out}


def make_inputs(ni: int, nj: int, nk: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"A": numpy.random.default_rng(seed).random((ni, nj, nk))}


def run_closure(
    inputs: Arrays, ni: int, nj: int, nk: int
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Return a runner that binds the input and a zeroed output."""

    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[numpy.generic]]:
        out = numpy.zeros((ni, nj, nk))
        sdfg(A=inputs["A"].copy(), out=out, NI=ni, NJ=nj, NK=nk)
        return {"out": out}

    return run
