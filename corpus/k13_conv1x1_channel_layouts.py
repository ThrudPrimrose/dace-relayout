# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""1x1 convolution ``out[n,k,h,w] = sum_c Wt[k,c] * X[n,c,h,w]``.

The sweep lays out the channel axis of ``X``:

* NCHW: channels are strided
* NHWC: channels are contiguous (permute)
* nChw16c: panels of 16 channels are contiguous (block)

The reduction is not a BLAS call. A BLAS call packs its operands and hides the layout.

Source: Intel oneDNN memory formats. Georganas et al., SC'18.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N, C, H, W, K = (dace.symbol(s) for s in ("N", "C", "H", "W", "K"))


@dace.program
def conv1x1(X: dace.float64[N, C, H, W], Wt: dace.float64[K, C], out: dace.float64[N, K, H, W]) -> None:
    for n, k, h, w, c in dace.map[0:N, 0:K, 0:H, 0:W, 0:C] @ dace.ScheduleType.Sequential:
        out[n, k, h, w] += Wt[k, c] * X[n, c, h, w]


def oracle(X: npt.NDArray[numpy.float64], Wt: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.float64]]:
    return {"out": numpy.einsum("kc,nchw->nkhw", Wt, X)}


def make_inputs(n: int, c: int, h: int, w: int, k: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    rng = numpy.random.default_rng(seed)
    return {"X": rng.random((n, c, h, w)), "Wt": rng.random((k, c))}


def run_closure(
    inputs: Arrays, n: int, c: int, h: int, w: int, k: int
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(inputs, {"out": lambda: numpy.zeros((n, k, h, w))}, {"N": n, "C": c, "H": h, "W": w, "K": k})
