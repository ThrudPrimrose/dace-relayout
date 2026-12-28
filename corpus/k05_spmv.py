# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sparse matrix-vector product in the padded ELL format.

Each row is padded to the largest degree ``W``. A padded lane reads its own row with value 0::

    g[i, k] = x[ecol[i, k]]                 gather
    y[i]   += eval_[i, k] * g[i, k]         reduce

Two maps keep ``eval_`` outside the indirection subgraph.
The sweep permutes the matrices (ELL or SELL), blocks the rows and pads the width.

Source: Kreutzer et al., SIAM J. Sci. Comput. 36(5), 2014. Cuthill and McKee, ACM 1969.
"""

from collections.abc import Callable
from typing import Any

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


NR = dace.symbol("NR")
NC = dace.symbol("NC")
W = 4  # the largest vertex degree of grid5


@dace.program
def spmv_ell(ecol: dace.int64[NR, W], eval_: dace.float64[NR, W], x: dace.float64[NC], y: dace.float64[NR]) -> None:
    """Gather ``x``, then sum ``eval_[i,k] * g[i,k]`` over ``k`` into a zeroed ``y``."""
    g = numpy.empty((NR, W), dtype=numpy.float64)
    for i, k in dace.map[0:NR, 0:W]:
        g[i, k] = x[ecol[i, k]]
    for i, k in dace.map[0:NR, 0:W] @ dace.ScheduleType.Sequential:
        y[i] += eval_[i, k] * g[i, k]


# graph -> ELL (numpy spec) ---------
def grid5(side: int) -> tuple[npt.NDArray[numpy.int64], int]:
    """The 5-point Laplacian of a ``side x side`` grid as an edge list."""
    idx = numpy.arange(side * side).reshape(side, side)
    right = numpy.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], axis=1)
    down = numpy.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], axis=1)
    return numpy.concatenate([right, down]), side * side


def to_csr(
    edges: npt.NDArray[numpy.int64], n: int
) -> tuple[npt.NDArray[numpy.int64], npt.NDArray[numpy.int64], npt.NDArray[numpy.float64]]:
    """Make the edge list symmetric and return CSR ``(indptr, col, val)``."""
    src = numpy.concatenate([edges[:, 0], edges[:, 1]])
    dst = numpy.concatenate([edges[:, 1], edges[:, 0]])
    order = numpy.lexsort((dst, src))
    src, dst = src[order], dst[order]
    indptr = numpy.zeros(n + 1, dtype=numpy.int64)
    numpy.add.at(indptr, src + 1, 1)
    indptr = numpy.cumsum(indptr)
    val = numpy.ones(dst.shape[0], dtype=numpy.float64)
    return indptr, numpy.ascontiguousarray(dst), val


def make_ell(
    indptr: npt.NDArray[numpy.int64], col: npt.NDArray[numpy.int64], val: npt.NDArray[numpy.float64], n: int
) -> tuple[npt.NDArray[numpy.int64], npt.NDArray[numpy.float64], int]:
    """Pad CSR to a dense ``(n, maxdeg)`` ELL matrix."""
    deg = numpy.diff(indptr)
    w = int(deg.max())
    ecol = numpy.repeat(numpy.arange(n, dtype=numpy.int64)[:, None], w, axis=1)
    eval_ = numpy.zeros((n, w), dtype=numpy.float64)
    live = numpy.arange(w)[None, :] < deg[:, None]
    ecol[live] = col
    eval_[live] = val
    return numpy.ascontiguousarray(ecol), numpy.ascontiguousarray(eval_), w


def oracle(
    ecol: npt.NDArray[numpy.int64], eval_: npt.NDArray[numpy.float64], x: npt.NDArray[numpy.float64]
) -> dict[str, npt.NDArray[numpy.float64]]:
    """``(eval_ * x[ecol]).sum(axis=1)``."""
    return {"y": (eval_ * x[ecol]).sum(axis=1)}


def make_inputs(side: int = 8, seed: int = 0) -> dict[str, npt.NDArray[Any]]:
    """Build the grid matrix in ELL form and draw a random ``x``."""
    edges, n = grid5(side)
    indptr, col, val = to_csr(edges, n)
    ecol, eval_, w = make_ell(indptr, col, val, n)
    if w != W:
        raise ValueError(f"k05_spmv: grid5(side={side}) has max degree {w}, expected W={W}")
    x = numpy.random.default_rng(seed).random(n)
    return {"ecol": ecol, "eval_": eval_, "x": x}


def run_closure(inputs: Arrays, side: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    n = side * side
    return bind_run(inputs, {"y": lambda: numpy.zeros(n)}, {"NR": n, "NC": n})
