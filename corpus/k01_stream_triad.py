# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k01 STREAM triad -- the bandwidth / fragmentation instrument (McCalpin STREAM).

    a[i] = b[i] + Q * c[i]

The reference kernel is a memory-bandwidth calibration instrument that measures the useful cache-line
fraction under strided reads. Here it is expressed as a 1D elementwise triad whose read operands ``b``
and ``c`` can be blocked into ``[N/T, T]`` tiles, sweeping tile width ``T`` across cache-line fractions.
Every block factor is transparent to numerical output, so all candidates match the oracle.

Source: J. D. McCalpin, "Memory Bandwidth and Machine Balance in Current High Performance
Computers," IEEE TCCA Newsletter, 1995 (STREAM Triad); SC26 layout paper (fragmentation parameter).
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N = dace.symbol("N")
Q = 1.5


@dace.program
def triad(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for i in dace.map[0:N] @ dace.ScheduleType.Sequential:
        a[i] = b[i] + Q * c[i]


def oracle(b: npt.NDArray[numpy.float64], c: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"a": b + Q * c}


def make_inputs(n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    rng = numpy.random.default_rng(seed)
    return {"b": rng.random(n), "c": rng.random(n)}


def run_closure(inputs: Arrays, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(inputs, {"a": lambda: numpy.zeros(n)}, {"N": n})
