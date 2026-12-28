# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Token routing of a mixture of experts.

``route`` sends each of ``T`` tokens to one of ``E`` experts.
A permutation makes the tokens of each expert contiguous.
The layout decision is this permutation, against padding every expert to one capacity.
This kernel is numpy only. It has no SDFG.
The oracle returns the permutation and the range of each expert.
"""

import numpy


def oracle(tok: numpy.ndarray, route: numpy.ndarray, experts: int) -> dict[str, numpy.ndarray]:
    order = numpy.argsort(route, kind="stable")
    counts = numpy.bincount(route, minlength=experts)
    starts = numpy.zeros(experts + 1, dtype=numpy.int64)
    starts[1:] = numpy.cumsum(counts)
    return {"order": order.astype(numpy.int64), "starts": starts, "counts": counts.astype(numpy.int64)}


def make_inputs(tokens: int, width: int, experts: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    tok = rng.random((tokens, width)).astype(numpy.float64)
    route = rng.integers(0, experts, size=tokens).astype(numpy.int64)
    return {"tok": tok, "route": route}
