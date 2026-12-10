# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-License-Identifier: GPL-3.0-or-later
"""k17 brute-force k-nearest-neighbour (1-NN) -- the layout+tiling witness over an argmin reduction.

For each query point, scan every reference point and keep the nearest::

    out_idx[q]  = argmin_r  |query[q] - ref[r]|^2
    out_dist[q] = min_r     |query[q] - ref[r]|^2

The searched set ``ref`` is read in full for every query, so -- like k16 -- how ``ref`` is stored is
the layout decision. It differs from k16 in the reduction (a running-min argmin, not a sum) and in the
query/reference asymmetry.

    AoS   (NR, D) : point-major, a reference point's coords are contiguous   (identity)
    SoA   (D, NR) : coord-major, one contiguous vector per axis              (transparent Permute)

``ref[r, d]`` is read at the same logical index in every candidate, so the layout is transparent and
each reproduces the argmin oracle. Ties resolve to the first (lowest) index in both the kernel
(strict ``<``) and numpy ``argmin``. Source: brute-force kNN (the exhaustive-scan baseline behind
FLANN/FAISS IVF); SC26 layout paper (Permute over an all-pairs scan).
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


NR, NQ = dace.symbol("NR"), dace.symbol("NQ")
D = 3  # spatial dimension (small compile-time constant, like Norb in k10)


@dace.program
def knn(
    ref: dace.float64[NR, D], query: dace.float64[NQ, D], out_idx: dace.int64[NQ], out_dist: dace.float64[NQ]
) -> None:
    """The q-loop is data-parallel; the r-scan is a sequential running-min argmin."""
    for q in dace.map[0:NQ] @ dace.ScheduleType.Sequential:
        best = dace.float64(1e38)
        bidx = dace.int64(0)
        for r in range(NR):
            d = dace.float64(0)
            for dm in range(D):
                diff = query[q, dm] - ref[r, dm]
                d = d + diff * diff
            if d < best:
                best = d
                bidx = r
        out_idx[q] = bidx
        out_dist[q] = best


def oracle(ref: npt.NDArray[numpy.float64], query: npt.NDArray[numpy.float64]) -> dict[str, npt.NDArray[numpy.generic]]:
    d2 = numpy.square(query[:, None, :] - ref[None, :, :]).sum(-1)  # (NQ, NR)
    return {"out_idx": d2.argmin(1).astype(numpy.int64), "out_dist": d2.min(1)}


def make_inputs(nr: int, nq: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    if nr < 1:
        raise ValueError(f"NR={nr} needs at least one reference point")
    rng = numpy.random.default_rng(seed)
    return {"ref": rng.random((nr, D)), "query": rng.random((nq, D))}


def run_closure(inputs: Arrays, nr: int, nq: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(
        inputs,
        {"out_idx": lambda: numpy.zeros(nq, dtype=numpy.int64), "out_dist": lambda: numpy.zeros(nq)},
        {"NR": nr, "NQ": nq},
    )
