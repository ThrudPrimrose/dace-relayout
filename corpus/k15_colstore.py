# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-License-Identifier: GPL-3.0-or-later
"""Column sums of a table: ``out[c] = sum_i T[i, c]``.

The sweep permutes ``T``: row store ``[N, C]`` or column store ``[C, N]``.

Source: Copeland and Khoshafian, SIGMOD'85. Stonebraker et al., VLDB'05. Ailamaki et al., VLDB'01.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays


N, C = dace.symbol("N"), dace.symbol("C")


@dace.program
def colsum(T: dace.float64[N, C], out: dace.float64[C]) -> None:
    for i, c in dace.map[0:N, 0:C] @ dace.ScheduleType.Sequential:
        out[c] += T[i, c]


def oracle(T: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"out": T.sum(axis=0)}


def make_inputs(n: int, c: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    rng = numpy.random.default_rng(seed)
    return {"T": rng.random((n, c))}


def run_closure(inputs: Arrays, n: int, c: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[numpy.generic]]:
        out = numpy.zeros(c)
        sdfg(T=inputs["T"].copy(), out=out, N=n, C=c)
        return {"out": out}

    return run
