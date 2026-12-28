# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The redistribution of ``omen_sse/sse_mpi.py`` alone: pack, Alltoall, unpack.

    send[d, kl, el, ...] = Gl[d * Nkzl + kl, el, ...]
    recv[s, kl, el, ...] = Alltoall(send)
    Gk[kl, s * NEl + el, ...] = recv[s, kl, el, ...]

All layouts send the same bytes. They differ in the size of the unpack blocks.
The numpy functions emulate ``P`` ranks, so one process checks the result.
This kernel has no ``run_closure``.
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
    """Emulate ``MPI_Alltoall``: ``recv_all[r, s] = send_all[s, r]``.

    ``send_all[r, d, kl, el, a]`` is the chunk that rank ``r`` sends to rank ``d``.
    """
    ranks = send_all.shape[0]
    recv_all = numpy.empty_like(send_all)
    for r in range(ranks):
        for s in range(ranks):
            recv_all[r, s] = send_all[s, r]
    return recv_all


def oracle(Gl_all: numpy.ndarray) -> dict[str, numpy.ndarray]:
    """The full redistribution over all ranks.

    ``Gl_all[r, kd, el, a]`` has ``kd = d * Nkzl + kl``. ``Gk_all[r, kl, e, a]`` has ``e = s * NEl + el``.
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
