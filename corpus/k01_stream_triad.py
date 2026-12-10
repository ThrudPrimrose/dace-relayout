# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k01 STREAM triad -- the bandwidth / fragmentation instrument (McCalpin STREAM).

    a[i] = b[i] + Q * c[i]

The reference kernel is a memory-bandwidth calibration instrument -- it carries no layout primitive
of its own; it measures the fraction of a cache line that is useful under a strided read. Ported here
as a 1D elementwise triad whose read operands ``b``, ``c`` can be BLOCKED: a Block cuts
the contiguous axis into ``[N/T, T]`` tiles, the tile width ``T`` being exactly the cache-line
fraction the STREAM strided variant sweeps. Every block factor is transparent (the tiled read
reproduces the contiguous one), so all candidates match the oracle -- the sweep only picks the
physical tiling.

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
