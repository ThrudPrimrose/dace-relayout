# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""k21 OMEN redistribute isolate -- pack-Alltoall-unpack alone, layout-isolated.

Simulates the ``sse_mpi.py`` energy to momentum redistribution without any
contraction::

    send[d, kl, el, ...] = Gl[d * Nkzl + kl, el, ...]
    recv[s, kl, el, ...] = Alltoall(send)[s, kl, el, ...] on rank r
    Gk[kl, s * NEl + el, ...] = recv[s, kl, el, ...]

Wire bytes are identical across layouts; only pack contiguity versus unpack
stride changes. The k-outer default packs contiguously and unpacks strided.

Fortran mirror: both orders pack contiguous blocks because the peer-chunk axis is
the slowest of the packed copy; what differs is the unpack granularity. The C order
writes ``P x Nkzl`` blocks into ``Gk``; the Fortran order (``k`` fastest) writes one
contiguous block per peer. The lever is therefore the unpack block size, not a
transpose. Logical indices ``(d, kl, el, s)`` are identical; compare Fortran
``Gl((s-1)*Nkzl+1:s*Nkzl, ...)`` slices with numpy
``Gl[d * Nkzl:(d+1) * Nkzl, ...]`` blocks.

The numpy entry points below emulate P ranks explicitly so single-rank tests
check global correctness without MPI. The two SDFG forms cover the local pack
and unpack paths; the exchange itself is outside the program, so this module is
a numpy-only isolate and has no combined ``run_closure``.
"""

import dace
import numpy


P, Nkzl, NEl, NA = (dace.symbol(s, dtype=dace.int64, positive=True) for s in ("P", "Nkzl", "NEl", "NA"))


@dace.program
def redist_pack(
    Gl: dace.complex128[P * Nkzl, NEl, NA],
    send: dace.complex128[P, Nkzl, NEl, NA],
) -> None:
    for d, kl, el, a in dace.map[0:P, 0:Nkzl, 0:NEl, 0:NA] @ dace.ScheduleType.Sequential:
        send[d, kl, el, a] = Gl[d * Nkzl + kl, el, a]


@dace.program
def redist_unpack(
    recv: dace.complex128[P, Nkzl, NEl, NA],
    Gk: dace.complex128[Nkzl, P * NEl, NA],
) -> None:
    for s, kl, el, a in dace.map[0:P, 0:Nkzl, 0:NEl, 0:NA] @ dace.ScheduleType.Sequential:
        Gk[kl, s * NEl + el, a] = recv[s, kl, el, a]


def alltoall_emulate(send_all: numpy.ndarray) -> numpy.ndarray:
    """Emulate MPI_Alltoall over simulated ranks.

    ``send_all[r, d, kl, el, a]`` is rank ``r`` sending chunk ``d``.
    Returns ``recv_all[r, s, kl, el, a]`` with ``recv_all[r, s] = send_all[s, r]``.
    """
    ranks = send_all.shape[0]
    recv_all = numpy.empty_like(send_all)
    for r in range(ranks):
        for s in range(ranks):
            recv_all[r, s] = send_all[s, r]
    return recv_all


def oracle(Gl_all: numpy.ndarray) -> dict[str, numpy.ndarray]:
    """Full redistribution reference over simulated ranks.

    ``Gl_all[r, kd, el, a]`` with ``kd = d * Nkzl + kl`` per rank ``r``.
    Returns ``Gk_all[r, kl, e, a]`` with ``e = s * NEl + el``.
    """
    ranks, kd_total, nel, na = Gl_all.shape
    nkzl = kd_total // ranks
    ne = ranks * nel
    send_all = numpy.zeros((ranks, ranks, nkzl, nel, na), dtype=Gl_all.dtype)
    for r in range(ranks):
        for d in range(ranks):
            for kl in range(nkzl):
                send_all[r, d, kl] = Gl_all[r, d * nkzl + kl]
    recv_all = alltoall_emulate(send_all)
    Gk_all = numpy.zeros((ranks, nkzl, ne, na), dtype=Gl_all.dtype)
    for r in range(ranks):
        for s in range(ranks):
            for kl in range(nkzl):
                Gk_all[r, kl, s * nel : (s + 1) * nel] = recv_all[r, s, kl]
    return {"Gk_all": Gk_all}


def make_inputs(ranks: int, nkzl: int, nel: int, na: int, seed: int = 0) -> dict[str, numpy.ndarray]:
    rng = numpy.random.default_rng(seed)
    Gl_all = (rng.random((ranks, ranks * nkzl, nel, na)) + 1j * rng.random((ranks, ranks * nkzl, nel, na))).astype(
        numpy.complex128
    )
    return {"Gl_all": Gl_all}
