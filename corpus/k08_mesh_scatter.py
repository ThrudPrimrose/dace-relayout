# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Edge residual on an unstructured mesh (OP2 airfoil ``res_calc``).

    f[e] = (x[c0[e]] - x[c1[e]]) * 0.5
    y[c0[e]] += f[e] ;  y[c1[e]] -= f[e]

The scatter has write conflicts. This form gathers instead::

    y[c] = sum_v  f[tab[c, v]] * tsg[c, v]

``tab`` lists the edges of each cell, padded to width ``V``. A padded slot has sign 0.
The sweep lays out the sign table ``tsg``: ``[NC, V]``, ``[V, NC]`` or padded.
It also shuffles the cell field ``x``, which renumbers the mesh.

Limit: the index table is flat (``tabf[NC*V]``).
A 2-D index array does not compile after the layout passes.

Source: Giles et al., JPDC 2013. Sulyok et al., JPDC 2019.
"""

from collections.abc import Callable
from typing import Any

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


NC, NE, V = dace.symbol("NC"), dace.symbol("NE"), dace.symbol("V")


@dace.program
def mesh_edge_residual(
    x: dace.float64[NC],
    e0: dace.int64[NE],
    e1: dace.int64[NE],
    tabf: dace.int64[NC * V],
    tsg: dace.float64[NC, V],
    y: dace.float64[NC],
) -> None:
    """Compute the edge fluxes, then reduce them per cell over ``V``."""
    f = dace.define_local([NE], dace.float64)
    for e in dace.map[0:NE] @ dace.ScheduleType.Sequential:
        f[e] = (x[e0[e]] - x[e1[e]]) * 0.5
    for c, v in dace.map[0:NC, 0:V] @ dace.ScheduleType.Sequential:
        y[c] += f[tabf[c * V + v]] * tsg[c, v]


def grid_edges(n: int) -> tuple[npt.NDArray[numpy.int64], int]:
    """An ``n x n`` quad mesh as an edge list. Return ``(edges[NE, 2], NC)``."""
    idx = numpy.arange(n * n, dtype=numpy.int64).reshape(n, n)
    right = numpy.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1)
    down = numpy.stack([idx[:-1].ravel(), idx[1:].ravel()], 1)
    return numpy.concatenate([right, down]), n * n


def make_padded_gather(
    e0: npt.NDArray[numpy.int64], e1: npt.NDArray[numpy.int64], ncells: int
) -> tuple[npt.NDArray[numpy.int64], npt.NDArray[numpy.float64]]:
    """Return the padded tables ``(tab[NC, V], tsg[NC, V])``.

    An unused slot holds edge 0 with sign 0, so it adds nothing.
    """
    inc = numpy.concatenate([e0, e1])
    sgn = numpy.concatenate([numpy.ones(e0.size), -numpy.ones(e1.size)])
    eid = numpy.concatenate([numpy.arange(e0.size), numpy.arange(e1.size)])
    order = numpy.argsort(inc, kind="stable")
    inc, sgn, eid = inc[order], sgn[order], eid[order]
    deg = numpy.bincount(inc, minlength=ncells)
    v = int(deg.max())
    tab = numpy.zeros((ncells, v), dtype=numpy.int64)
    tsg = numpy.zeros((ncells, v))
    slot = numpy.arange(inc.size) - numpy.repeat(numpy.cumsum(deg) - deg, deg)
    tab[inc, slot] = eid
    tsg[inc, slot] = sgn
    return numpy.ascontiguousarray(tab), numpy.ascontiguousarray(tsg)


def oracle(
    x: npt.NDArray[numpy.float64],
    e0: npt.NDArray[numpy.int64],
    e1: npt.NDArray[numpy.int64],
    tab: npt.NDArray[numpy.int64],
    tsg: npt.NDArray[numpy.float64],
) -> dict[str, npt.NDArray[numpy.float64]]:
    """The same residual in numpy."""
    f = (x[e0] - x[e1]) * 0.5
    return {"y": (f[tab] * tsg).sum(axis=1)}


def make_inputs(n: int = 8, seed: int = 0) -> dict[str, npt.NDArray[Any]]:
    """Return ``x``, the edge ends ``e0`` and ``e1``, and the tables ``tab`` and ``tsg``."""
    edges, ncells = grid_edges(n)
    rng = numpy.random.default_rng(seed)
    e0 = numpy.ascontiguousarray(edges[:, 0])
    e1 = numpy.ascontiguousarray(edges[:, 1])
    x = numpy.ascontiguousarray(rng.random(ncells))
    tab, tsg = make_padded_gather(e0, e1, ncells)
    return {"x": x, "e0": e0, "e1": e1, "tab": tab, "tsg": tsg}


def run_closure(inputs: Arrays, n: int = 8) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    nc = int(inputs["x"].shape[0])
    ne = int(inputs["e0"].shape[0])
    v = int(inputs["tab"].shape[1])
    tabf = numpy.ascontiguousarray(inputs["tab"].reshape(-1))
    flat = {"x": inputs["x"], "e0": inputs["e0"], "e1": inputs["e1"], "tabf": tabf, "tsg": inputs["tsg"]}
    return bind_run(flat, {"y": lambda: numpy.zeros(nc)}, {"NC": nc, "NE": ne, "V": v})
