# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Conjugate and scale a complex array held as two float64 fields.

    re[i] =  SCALE * re[i]
    im[i] = -SCALE * im[i]

The sweep chooses the field layout:

* SoA: two ``[N]`` arrays
* AoS: one ``[N, 2]`` array (zip)
* AoSoA: one ``[N/V, 2, V]`` array (zip and block)

Source: Strzodka, GPU Computing Gems Jade, 2012. Sung et al., InPar 2012.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N = dace.symbol("N")
SCALE = 2.0


@dace.program
def conjugate(re: dace.float64[N], im: dace.float64[N]) -> None:
    for i in dace.map[0:N] @ dace.ScheduleType.Sequential:
        re[i] = SCALE * re[i]
        im[i] = -SCALE * im[i]


def oracle(re: npt.NDArray[numpy.float64], im: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"re": SCALE * re, "im": -SCALE * im}


def make_inputs(n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    rng = numpy.random.default_rng(seed)
    return {"re": rng.random(n), "im": rng.random(n)}


def run_closure(inputs: Arrays, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(inputs, {"re": lambda: inputs["re"].copy(), "im": lambda: inputs["im"].copy()}, {"N": n})
