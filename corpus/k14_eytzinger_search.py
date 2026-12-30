# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A pass over a sorted key array that the sweep shuffles.

The Eytzinger layout stores sorted keys in heap order, so a search touches few cache lines.
Its index has no closed form. A shuffle needs one.
This kernel uses the median-to-front shift ``sigma(i) = (i + N//2) % N`` as a stand-in,
next to a unit shift and a reversal.
The search itself depends on the layout, so the kernel only reads each key once.

Source: Khuong and Morin, ACM J. Exp. Algorithmics 22, 2017.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N = dace.symbol("N")


@dace.program
def eytzinger_search(A: dace.float64[N], out: dace.float64[N]) -> None:
    # The tasklet keeps the read point-wise. A bare copy can fold to one bulk memlet.
    for i in dace.map[0:N] @ dace.ScheduleType.Sequential:
        out[i] = A[i] * A[i]


def oracle(A: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.float64]]:
    """The same result for every shuffle."""
    return {"out": A * A}


def make_inputs(n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    """A sorted key set of length ``n``."""
    rng = numpy.random.default_rng(seed)
    return {"A": numpy.sort(rng.random(n))}


def run_closure(inputs: Arrays, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(inputs, {"out": lambda: numpy.zeros(n)}, {"N": n})
