# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-License-Identifier: GPL-3.0-or-later
"""k10 OMEN SSE windowed batched contraction -- the cross-phase Permute witness (complex128).

Two phases share a tensor ``G`` of small ``M x M`` complex blocks indexed by an atom axis ``NA`` and
an energy axis ``NE``:

    producer (RGF-like):     G[a, e]     = H[a, e] @ X[a, e]
    consumer (SSE window):   Sigma[a, eo] = sum_{w<W} G[a, eo + W-1-w] @ D[w]

The layout decision is the dimension ORDER of ``G``'s two batch axes -- one global Permute:

    consumer-preferred (NA, NE, M, M): a per-atom energy window ``G[a]`` is one contiguous slab
                                       (cache-resident across the W window passes).
    producer-preferred (NE, NA, M, M): a per-energy all-atom slab is contiguous for the producer,
                                       but the consumer's window becomes large-stride.

``G`` is an internal transient, so permuting it is fully transparent (every producer write and
consumer read follows it); every candidate reproduces the oracle and the sweep
only picks the physical order. ``M`` (~ Norb orbitals) and the window ``W`` are small compile-time
constants -- the ``NA``/``NE`` batch dimensions carry the bandwidth.

Source: A. N. Ziogas, T. Ben-Nun, G. Indalecio Fernandez, T. Schulthess, T. Hoefler, "A Data-Centric
Approach to Extreme-Scale Ab initio Dissipative Quantum Transport Simulations," SC 2019 (Gordon Bell
finalist; arXiv:1912.10024); NPBench 'sselfeng' (Ziogas et al., ICS'21); SC26 layout paper.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


NA, NE = dace.symbol("NA"), dace.symbol("NE")
M = 4  # ~ Norb orbitals per block (small: a block spans a few cache lines)
W = 3  # SSE energy window width


@dace.program
def omen(
    H: dace.complex128[NA, NE, M, M],
    X: dace.complex128[NA, NE, M, M],
    D: dace.complex128[W, M, M],
    Sigma: dace.complex128[NA, NE - W, M, M],
) -> None:
    G = numpy.empty((NA, NE, M, M), dace.complex128)  # single-writer (scalar-acc) so Permute(G) is legal
    for a, e, i, j in dace.map[0:NA, 0:NE, 0:M, 0:M] @ dace.ScheduleType.Sequential:
        s = dace.complex128(0)
        for k in range(M):
            s = s + H[a, e, i, k] * X[a, e, k, j]
        G[a, e, i, j] = s
    for a, eo, i, j, w, k in dace.map[0:NA, 0 : NE - W, 0:M, 0:M, 0:W, 0:M] @ dace.ScheduleType.Sequential:
        Sigma[a, eo, i, j] += G[a, eo + W - 1 - w, i, k] * D[w, k, j]


def oracle(
    H: npt.NDArray[numpy.complex128], X: npt.NDArray[numpy.complex128], D: npt.NDArray[numpy.complex128]
) -> dict[str, npt.NDArray[numpy.complex128]]:
    G = numpy.matmul(H, X)  # (NA, NE, M, M)
    na, ne = G.shape[0], G.shape[1]
    eout = ne - W
    Sigma = numpy.zeros((na, eout, M, M), dtype=numpy.complex128)
    for a in range(na):
        for eo in range(eout):
            acc = numpy.zeros((M, M), dtype=numpy.complex128)
            for w in range(W):
                acc = acc + G[a, eo + W - 1 - w] @ D[w]
            Sigma[a, eo] = acc
    return {"Sigma": Sigma}


def make_inputs(na: int, ne: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.complex128]]:
    if ne < W:
        raise ValueError(f"NE={ne} needs at least one W={W} window")
    rng = numpy.random.default_rng(seed)

    def cplx(*s: int) -> npt.NDArray[numpy.complex128]:
        return (rng.random(s) + 1j * rng.random(s)).astype(numpy.complex128)

    return {"H": cplx(na, ne, M, M), "X": cplx(na, ne, M, M), "D": cplx(W, M, M)}


def run_closure(inputs: Arrays, na: int, ne: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(
        inputs, {"Sigma": lambda: numpy.zeros((na, ne - W, M, M), dtype=numpy.complex128)}, {"NA": na, "NE": ne}
    )
