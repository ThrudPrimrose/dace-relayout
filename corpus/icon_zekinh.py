# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON kinetic energy at cells, gathered from edges through two index tables.

    z_ekinh[jb, jk, jc] = sum_{m=0,1,2} e_bln[jb, m, jc]
                          * z_kin_hor_e[edge_blk[jb, jc, m], jk, edge_idx[jb, jc, m]]

Edge data is blocked, so one gather needs a block index and an in-block index.
The three terms are written out. There is no reduction.
The sweep permutes the gathered field ``z_kin_hor_e`` and the tables ``edge_idx`` and ``edge_blk``.

Source: Zaengl et al., QJRMS 141, 2015. Giorgetta et al., GMD 2022.
"""

from collections.abc import Callable
from typing import Any

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays


NB, NLEV, NPROMA = dace.symbol("NB"), dace.symbol("NLEV"), dace.symbol("NPROMA")


@dace.program
def zekinh(
    e_bln: dace.float64[NB, 3, NPROMA],
    edge_idx: dace.int64[NB, NPROMA, 3],
    edge_blk: dace.int64[NB, NPROMA, 3],
    z_kin_hor_e: dace.float64[NB, NLEV, NPROMA],
    z_ekinh: dace.float64[NB, NLEV, NPROMA],
) -> None:
    """Gather the three edge columns of each cell and weight them with ``e_bln``."""
    for jb, jk, jc in dace.map[0:NB, 0:NLEV, 0:NPROMA] @ dace.ScheduleType.Sequential:
        z_ekinh[jb, jk, jc] = (
            e_bln[jb, 0, jc] * z_kin_hor_e[edge_blk[jb, jc, 0], jk, edge_idx[jb, jc, 0]]
            + e_bln[jb, 1, jc] * z_kin_hor_e[edge_blk[jb, jc, 1], jk, edge_idx[jb, jc, 1]]
            + e_bln[jb, 2, jc] * z_kin_hor_e[edge_blk[jb, jc, 2], jk, edge_idx[jb, jc, 2]]
        )


def oracle(
    e_bln: npt.NDArray[numpy.float64],
    edge_idx: npt.NDArray[numpy.int64],
    edge_blk: npt.NDArray[numpy.int64],
    z_kin_hor_e: npt.NDArray[numpy.float64],
) -> dict[str, npt.NDArray[numpy.float64]]:
    """The same interpolation in numpy."""
    nb, nlev, nproma = z_kin_hor_e.shape
    lev = numpy.arange(nlev)[None, :, None]
    out = numpy.zeros((nb, nlev, nproma))
    for m in range(3):
        blk = edge_blk[:, :, m][:, None, :]
        idx = edge_idx[:, :, m][:, None, :]
        gathered = z_kin_hor_e[blk, lev, idx]
        out += e_bln[:, m, :][:, None, :] * gathered
    return {"z_ekinh": out}


def make_inputs(nb: int, nlev: int, nproma: int, seed: int = 0) -> dict[str, npt.NDArray[Any]]:
    """Random weights and fields, and random valid connectivity."""
    rng = numpy.random.default_rng(seed)
    return {
        "e_bln": rng.random((nb, 3, nproma)),
        "edge_idx": rng.integers(0, nproma, size=(nb, nproma, 3)).astype(numpy.int64),
        "edge_blk": rng.integers(0, nb, size=(nb, nproma, 3)).astype(numpy.int64),
        "z_kin_hor_e": rng.random((nb, nlev, nproma)),
    }


def run_closure(
    inputs: Arrays, nb: int, nlev: int, nproma: int
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Return a runner that binds input copies and fresh outputs."""

    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[numpy.generic]]:
        args = {name: arr.copy() for name, arr in inputs.items()}
        out = numpy.zeros((nb, nlev, nproma))
        sdfg(NB=nb, NLEV=nlev, NPROMA=nproma, z_ekinh=out, **args)
        return {"z_ekinh": out}

    return run
