# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON indirect stencil: an edge tendency gathered through connectivity tables.

Each edge and level reads two cell columns of ``w`` and two vertex columns of ``z_w_v``::

    w0 = w[cell_idx[je,0], jk]      ; w1 = w[cell_idx[je,1], jk]
    zw0 = z_w_v[vert_idx[je,0], jk] ; zw1 = z_w_v[vert_idx[je,1], jk]
    out[je,jk] = vn_ie[je,jk]*inv_dual[je]*(w0 - w1)
               + z_vt_ie[je,jk]*inv_primal[je]*tangent[je]*(zw0 - zw1)

There is no reduction. The gathers are indirection subgraphs.
The sweep permutes two groups:

* the gathered fields ``w`` and ``z_w_v``: ``[N, NL]`` or ``[NL, N]``
* the tables ``cell_idx`` and ``vert_idx``: ``[NE, 2]`` (AoS) or ``[2, NE]`` (SoA)

Source: Zaengl et al., QJRMS 141, 2015. Giorgetta et al., GMD 2022.
"""

from collections.abc import Callable
from typing import Any

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays


NC, NV, NE, NL = dace.symbol("NC"), dace.symbol("NV"), dace.symbol("NE"), dace.symbol("NL")


@dace.program
def indirect_stencil(
    w: dace.float64[NC, NL],
    z_w_v: dace.float64[NV, NL],
    cell_idx: dace.int64[NE, 2],
    vert_idx: dace.int64[NE, 2],
    vn_ie: dace.float64[NE, NL],
    z_vt_ie: dace.float64[NE, NL],
    inv_dual: dace.float64[NE],
    inv_primal: dace.float64[NE],
    tangent: dace.float64[NE],
    out: dace.float64[NE, NL],
) -> None:
    """Gather two cell columns and two vertex columns, then combine them per edge and level."""
    for je, jk in dace.map[0:NE, 0:NL] @ dace.ScheduleType.Sequential:
        out[je, jk] = vn_ie[je, jk] * inv_dual[je] * (w[cell_idx[je, 0], jk] - w[cell_idx[je, 1], jk]) + z_vt_ie[
            je, jk
        ] * inv_primal[je] * tangent[je] * (z_w_v[vert_idx[je, 0], jk] - z_w_v[vert_idx[je, 1], jk])


def oracle(
    w: npt.NDArray[numpy.float64],
    z_w_v: npt.NDArray[numpy.float64],
    cell_idx: npt.NDArray[numpy.int64],
    vert_idx: npt.NDArray[numpy.int64],
    vn_ie: npt.NDArray[numpy.float64],
    z_vt_ie: npt.NDArray[numpy.float64],
    inv_dual: npt.NDArray[numpy.float64],
    inv_primal: npt.NDArray[numpy.float64],
    tangent: npt.NDArray[numpy.float64],
) -> dict[str, npt.NDArray[numpy.float64]]:
    """The same stencil in numpy."""
    w0, w1 = w[cell_idx[:, 0], :], w[cell_idx[:, 1], :]
    zw0, zw1 = z_w_v[vert_idx[:, 0], :], z_w_v[vert_idx[:, 1], :]
    out = vn_ie * inv_dual[:, None] * (w0 - w1) + z_vt_ie * inv_primal[:, None] * tangent[:, None] * (zw0 - zw1)
    return {"out": out}


def make_inputs(nc: int, nv: int, ne: int, nl: int, seed: int = 0) -> dict[str, npt.NDArray[Any]]:
    """Random fields and random valid connectivity tables."""
    rng = numpy.random.default_rng(seed)
    return {
        "w": rng.random((nc, nl)),
        "z_w_v": rng.random((nv, nl)),
        "cell_idx": rng.integers(0, nc, size=(ne, 2)).astype(numpy.int64),
        "vert_idx": rng.integers(0, nv, size=(ne, 2)).astype(numpy.int64),
        "vn_ie": rng.random((ne, nl)),
        "z_vt_ie": rng.random((ne, nl)),
        "inv_dual": rng.random(ne),
        "inv_primal": rng.random(ne),
        "tangent": rng.random(ne),
    }


def run_closure(
    inputs: Arrays, nc: int, nv: int, ne: int, nl: int
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Return a runner that binds input copies and fresh outputs."""

    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[numpy.generic]]:
        args = {name: arr.copy() for name, arr in inputs.items()}
        out = numpy.zeros((ne, nl))
        sdfg(NC=nc, NV=nv, NE=ne, NL=nl, out=out, **args)
        return {"out": out}

    return run
