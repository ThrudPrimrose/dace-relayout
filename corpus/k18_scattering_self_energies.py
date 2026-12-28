# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""OMEN scattering self-energies with a gather over neighbour atoms.

    Sigma[k, E, a] += ( G[k, E-w, neigh_idx[a,b]] @ dH[a,b,i] ) @ ( dH[a,b,j] * D[q,w,a,b,i,j] )

The sum runs over ``q``, ``w``, ``b``, ``i`` and ``j`` with ``E-w >= 0``.
The sweep orders the energy and atom axes of ``G``.
Atom-outer keeps the energy window of one neighbour contiguous.

Source: Ziogas et al., SC'19, arXiv:1912.10024. NPBench ``scattering_self_energies``.
"""

from collections.abc import Callable
from typing import Any

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


NA, NE = dace.symbol("NA"), dace.symbol("NE")
Nkz, NB, Nqz, Nw, Norb, N3D = 2, 2, 2, 2, 3, 2  # the npbench 'S' preset


@dace.program
def sselfeng(
    neigh_idx: dace.int32[NA, NB],
    dH: dace.complex128[NA, NB, N3D, Norb, Norb],
    G: dace.complex128[Nkz, NE, NA, Norb, Norb],
    D: dace.complex128[Nqz, Nw, NA, NB, N3D, N3D],
    Sigma: dace.complex128[Nkz, NE, NA, Norb, Norb],
) -> None:
    for k in range(Nkz):
        for E in range(NE):
            for q in range(Nqz):
                for w in range(Nw):
                    for i in range(N3D):
                        for j in range(N3D):
                            for a in range(NA):
                                for b in range(NB):
                                    if E - w >= 0:
                                        dHG = G[k, E - w, neigh_idx[a, b]] @ dH[a, b, i]
                                        dHD = dH[a, b, j] * D[q, w, a, b, i, j]
                                        Sigma[k, E, a] += dHG @ dHD


def oracle(
    neigh_idx: npt.NDArray[numpy.int32],
    dH: npt.NDArray[numpy.complex128],
    G: npt.NDArray[numpy.complex128],
    D: npt.NDArray[numpy.complex128],
) -> dict[str, npt.NDArray[numpy.complex128]]:
    Sigma = numpy.zeros([Nkz, G.shape[1], G.shape[2], Norb, Norb], dtype=numpy.complex128)
    for k in range(G.shape[0]):
        for E in range(G.shape[1]):
            for q in range(D.shape[0]):
                for w in range(D.shape[1]):
                    for i in range(D.shape[-2]):
                        for j in range(D.shape[-1]):
                            for a in range(neigh_idx.shape[0]):
                                for b in range(neigh_idx.shape[1]):
                                    if E - w >= 0:
                                        dHG = G[k, E - w, neigh_idx[a, b]] @ dH[a, b, i]
                                        dHD = dH[a, b, j] * D[q, w, a, b, i, j]
                                        Sigma[k, E, a] += dHG @ dHD
    return {"Sigma": Sigma}


def make_inputs(na: int, ne: int, seed: int = 0) -> dict[str, npt.NDArray[Any]]:
    rng = numpy.random.default_rng(seed)

    def cplx(*s: int) -> npt.NDArray[numpy.complex128]:
        return (rng.random(s) + 1j * rng.random(s)).astype(numpy.complex128)

    neigh_idx = numpy.zeros([na, NB], dtype=numpy.int32)
    for i in range(na):
        neigh_idx[i] = numpy.mod(numpy.arange(i - NB // 2, i - NB // 2 + NB), na)
    return {
        "neigh_idx": neigh_idx,
        "dH": cplx(na, NB, N3D, Norb, Norb),
        "G": cplx(Nkz, ne, na, Norb, Norb),
        "D": cplx(Nqz, Nw, na, NB, N3D, N3D),
    }


def run_closure(inputs: Arrays, na: int, ne: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(
        inputs,
        {"Sigma": lambda: numpy.zeros([Nkz, ne, na, Norb, Norb], dtype=numpy.complex128)},
        {"NA": na, "NE": ne},
    )
