# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON velocity loop on ``[NB, NLEV, NPROMA]`` fields with two outputs.

    vn_ie[jb, jk, je] = vn[jb, jk, je] - vn[jb, jk - 1, je]
    zkh[jb, jk, je]   = vt[jb, jk, je] - wgtfac_e[jb, jk, je]

``jk`` runs from 1, so level 0 stays zero.
The sweep permutes each field.
``NPROMA`` last is horizontal-first, as in ICON's Fortran order.
``NLEV`` last makes each level column contiguous, which suits the ``jk - 1`` read of ``vn``.

Source: Zaengl et al., QJRMS 141, 2015. Giorgetta et al., GMD 2022.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays


NB, NLEV, NPROMA = dace.symbol("NB"), dace.symbol("NLEV"), dace.symbol("NPROMA")


@dace.program
def one_loop(
    vn: dace.float64[NB, NLEV, NPROMA],
    wgtfac_e: dace.float64[NB, NLEV, NPROMA],
    vt: dace.float64[NB, NLEV, NPROMA],
    vn_ie: dace.float64[NB, NLEV, NPROMA],
    zkh: dace.float64[NB, NLEV, NPROMA],
) -> None:
    """Write ``vn_ie`` and ``zkh`` for the levels ``1`` to ``NLEV - 1``."""
    for jb, jk, je in dace.map[0:NB, 1:NLEV, 0:NPROMA] @ dace.ScheduleType.Sequential:
        vn_ie[jb, jk, je] = vn[jb, jk, je] - vn[jb, jk - 1, je]
        zkh[jb, jk, je] = vt[jb, jk, je] - wgtfac_e[jb, jk, je]


def oracle(
    vn: npt.NDArray[numpy.float64], wgtfac_e: npt.NDArray[numpy.float64], vt: npt.NDArray[numpy.float64]
) -> dict[str, npt.NDArray[numpy.float64]]:
    """The same loop in numpy."""
    vn_ie = numpy.zeros_like(vn)
    zkh = numpy.zeros_like(vt)
    vn_ie[:, 1:, :] = vn[:, 1:, :] - vn[:, :-1, :]
    zkh[:, 1:, :] = vt[:, 1:, :] - wgtfac_e[:, 1:, :]
    return {"vn_ie": vn_ie, "zkh": zkh}


def make_inputs(nb: int = 2, nlev: int = 16, nproma: int = 8, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    """Random ``vn``, ``wgtfac_e`` and ``vt``."""
    rng = numpy.random.default_rng(seed)
    return {
        "vn": rng.random((nb, nlev, nproma)),
        "wgtfac_e": rng.random((nb, nlev, nproma)),
        "vt": rng.random((nb, nlev, nproma)),
    }


def run_closure(
    inputs: Arrays, nb: int = 2, nlev: int = 16, nproma: int = 8
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Return a runner that binds input copies and fresh outputs."""

    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[numpy.generic]]:
        args = {name: arr.copy() for name, arr in inputs.items()}
        vn_ie = numpy.zeros((nb, nlev, nproma))
        zkh = numpy.zeros((nb, nlev, nproma))
        sdfg(NB=nb, NLEV=nlev, NPROMA=nproma, vn_ie=vn_ie, zkh=zkh, **args)
        return {"vn_ie": vn_ie, "zkh": zkh}

    return run
