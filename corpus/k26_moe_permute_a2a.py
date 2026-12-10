# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k26 MoE permute-Alltoall isolate (K7) -- token routing plus grouped GEMM.

Minimal mixture-of-experts dispatch kernel: ``T`` tokens of width ``H``
are routed by ``route[T]`` in ``[0, E)`` to experts, permuted so each
expert's tokens are contiguous, exchanged (Alltoallv emulation by expert
placement), then multiplied by per-expert weights.

Layout decisions: token-routing permutation (shuffle) enabling contiguous
per-peer RDMA messages, plus 16B/128B alignment and grouped-GEMM layout.
Padded dense ``[E, C, H]`` with capacity factor wastes 50% bytes; dropless
permutation removes it.

Fortran mapping: Fortran ``tok(T, H)`` column-major (``T`` fastest) mirrors
numpy ``tok[H, T]`` transposed; the reference below is row-major native
``tok[T, H]`` with identical logical ``(t, h)`` indices.

Numpy-only isolate: no SDFG; the token permutation plus expert-placement
Alltoallv decision is exposed through the helper functions.
"""

import dace
import numpy


T, H, E = (dace.symbol(s) for s in ("T", "H", "E"))


def oracle(tok: numpy.ndarray, route: numpy.ndarray, experts: int) -> dict[str, numpy.ndarray]:
    order = numpy.argsort(route, kind="stable")
    counts = numpy.bincount(route, minlength=experts)
    starts = numpy.zeros(experts + 1, dtype=numpy.int64)
    starts[1:] = numpy.cumsum(counts)
    return {"order": order.astype(numpy.int64), "starts": starts, "counts": counts.astype(numpy.int64)}


def dispatch_split(tok: numpy.ndarray, order: numpy.ndarray, starts: numpy.ndarray) -> list[numpy.ndarray]:
    return [tok[order[starts[e] : starts[e + 1]]].copy() for e in range(starts.shape[0] - 1)]


def make_inputs(tokens: int, width: int, experts: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    tok = rng.random((tokens, width)).astype(numpy.float64)
    route = rng.integers(0, experts, size=tokens).astype(numpy.int64)
    return {"tok": tok, "route": route}
