# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sparse-dense product ``C = A @ X`` with ``A`` in CSR.

The layout decision is the block format: CSR, or row-permuted BCSR with 16x8 dense tiles.
This kernel is numpy only. It has no SDFG.
A Fortran ``X(N, K)`` holds the numpy ``X[K, N]``.
"""

import numpy


def oracle(
    row_ptr: numpy.ndarray, col_idx: numpy.ndarray, values: numpy.ndarray, X: numpy.ndarray
) -> dict[str, numpy.ndarray]:
    rows = row_ptr.shape[0] - 1
    cols = X.shape[1]
    C = numpy.zeros((rows, cols), dtype=numpy.float64)
    for i in range(rows):
        for p in range(int(row_ptr[i]), int(row_ptr[i + 1])):
            C[i] += values[p] * X[int(col_idx[p])]
    return {"C": C}


def make_inputs(rows: int, cols: int, density: float, feat: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    mask = rng.random((rows, cols)) < density
    row_ptr = numpy.zeros(rows + 1, dtype=numpy.int64)
    col_list: list[int] = []
    val_list: list[float] = []
    for i in range(rows):
        js = numpy.flatnonzero(mask[i])
        row_ptr[i + 1] = row_ptr[i] + js.size
        col_list.extend(int(v) for v in js)
        val_list.extend(float(rng.random()) for _ in range(js.size))
    col_idx = numpy.array(col_list, dtype=numpy.int64)
    values = numpy.array(val_list, dtype=numpy.float64)
    X = rng.random((cols, feat)).astype(numpy.float64)
    return {"row_ptr": row_ptr, "col_idx": col_idx, "values": values, "X": X}
