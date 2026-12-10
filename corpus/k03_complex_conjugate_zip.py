# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k03 complex conjugate -- the Zip/Block layout witness (AoS vs SoA vs AoSoA).

Conjugate-and-scale a complex array of N numbers modeled as two real float64 fields (re, im):

    re[i] =  SCALE * re[i]
    im[i] = -SCALE * im[i]      (negate imag = conjugate; SCALE = uniform scale on both fields)

The two fields can be laid out three ways, and that layout is the decision the sweep explores:

  * SoA (unzipped): re and im are two separate [N] arrays -- each field its own contiguous stream.
  * AoS (zipped)   : one [N, 2] array (re, im interleaved) -- a Zip fuses the two fields.
  * AoSoA (V)      : one [N/V, 2, V] array -- the Zip, then a Block(V) of the element axis;
                     V-contiguous runs per field per tile.

Conjugation touches the imaginary field, so AoS pulls the untouched real value into every cache line
while SoA multiplies prefetcher streams -- the classic AoS/SoA/AoSoA layout tradeoff. Every candidate
is transparent (the fields carry the same values; only the addressing changes), so all reproduce the
oracle -- the sweep picks the layout, the Zip/Block algebra guarantees correctness.

Source: SC26 layout paper SS IV-B1 (conjugation microbenchmark); R. Strzodka, "Abstraction for AoS
and SoA Layout in C++," GPU Computing Gems Jade, 2012; Sung, Liu & Hwu, "DL: a data layout
transformation system for heterogeneous computing," InPar 2012 (ASTA = AoSoA). Primitives: Zip, Block.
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
