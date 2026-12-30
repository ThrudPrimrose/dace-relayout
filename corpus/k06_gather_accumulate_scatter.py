# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The charge update ``rhoc[gvec_pos[i]] += aux[i]`` of QUANTUM ESPRESSO ``addusxx_g``.

The index is injective, so the scatter is a permutation.
A shuffle expresses that permutation as a layout of ``x``. No index array is needed.
The sweep tries an XOR swizzle and a cyclic shift.
The accumulation is elementwise, not a BLAS call. A BLAS call hides the layout.

Source: Giannozzi et al., J. Phys.: Condens. Matter 21, 2009.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N = dace.symbol("N")


@dace.program
def gather_accumulate_scatter(x: dace.complex128[N], y: dace.complex128[N], out: dace.complex128[N]) -> None:
    for i in dace.map[0:N] @ dace.ScheduleType.Sequential:
        out[i] = y[i] + x[i]


def oracle(
    x: npt.NDArray[numpy.complex128], y: npt.NDArray[numpy.complex128]
) -> dict[str, npt.NDArray[numpy.complex128]]:
    """The running charge plus the gathered augmentation charge."""
    return {"out": y + x}


def make_inputs(n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.complex128]]:
    rng = numpy.random.default_rng(seed)
    x = rng.random(n) + 1j * rng.random(n)
    y = rng.random(n) + 1j * rng.random(n)
    return {"x": x.astype(numpy.complex128), "y": y.astype(numpy.complex128)}


def run_closure(inputs: Arrays, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(inputs, {"out": lambda: numpy.zeros(n, dtype=numpy.complex128)}, {"N": n})
