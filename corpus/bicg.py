# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""bicg -- the pair-nest GLOBAL-Permute witness (PolyBench BiCG, reduction form).

    q[i] = sum_j A[i,j] * p[j]     (row-streaming of A)      -> q = A p
    s[j] = sum_i A[i,j] * r[i]     (column-streaming of A)    -> s = A^T r

The single (non-square) array ``A[N, M]`` is read in BOTH orientations within one fused nest: ``q``
streams it row-major (contract the M axis), ``s`` streams it column-major (contract the N axis). No
single physical layout is best for both, so the global layout decision the sweep explores is the
dimension order of ``A`` (row-major vs column-major) -- exactly the k04 mvt witness, but the two
reductions here contract into two INDEPENDENT WCR outputs (``q[N]`` and ``s[M]``) rather than the
matched-shape pair of mvt. The permutation is transparent, so every candidate reproduces the oracle -- the
sweep only picks the fastest.

Source: Pouchet & Yuki, PolyBench/C 4.2 (bicg, the BiConjugate Gradient stabilized kernel); Ziogas et
al., NPBench (ICS'21). Reduction (not BLAS gemv) form so the layout is honest -- BLAS packs operands
internally and would hide the read-orientation conflict.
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
