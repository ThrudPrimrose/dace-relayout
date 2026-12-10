# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k25 sparse Tensor-Core SpMM isolate (K6) -- BCSR 16x8 plus row permute.

Minimal distributed sparse-dense kernel: ``C = A @ X`` with CSR matrix
``A`` (``row_ptr``, ``col_idx``, ``values``) times dense ``X[N, K]``.
The layout decision is the Tensor-Core block format: plain CSR versus
row-permuted BCSR with 16x8 dense tiles (Jaccard/LSH ordering cuts stored
zeros 1.8-2.5x) plus a 1D/2D nonzero-balanced feature exchange.

Fortran mapping: Fortran CSR ``values(NNZ)`` vectors match numpy 1D arrays
elementwise; the 2D dense ``X(N, K)`` Fortran column-major mirrors numpy
``X[K, N]`` transposed when preserving contiguity. Logical ``(i, j)``
indices are identical.

Numpy-only isolate: no SDFG; the CSR-to-BCSR block-format and row-permute
decision is exposed through the helper functions (the oracle pins the dense
mathematics).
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


def to_bcsr_blocks(row_ptr: numpy.ndarray, col_idx: numpy.ndarray, bh: int = 16, bw: int = 8) -> dict[str, int]:
    """Count dense bh x bw blocks covering the pattern (fill metric)."""
    rows = row_ptr.shape[0] - 1
    blocks = 0
    for i in range(0, rows, bh):
        cols = set()
        for r in range(i, min(i + bh, rows)):
            for p in range(int(row_ptr[r]), int(row_ptr[r + 1])):
                cols.add(int(col_idx[p]) // bw)
        blocks += len(cols)
    return {"blocks": blocks}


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
