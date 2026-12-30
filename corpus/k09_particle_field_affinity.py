# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-License-Identifier: GPL-3.0-or-later
"""One particle step over eight fields (position, velocity, charge, mass).

Every field is read at the same index, so the sweep is free to pack them:

* SoA: one ``[N]`` array per field
* AoS: one ``[N, F]`` array (zip)
* AoSoA: one ``[N/V, F, V]`` array (block and zip)

Source: Slattery et al., Cabana, JOSS 2022. Zhong et al., PLDI'04. Sung et al., InPar 2012.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays


N = dace.symbol("N")

FIELDS = ["x", "y", "z", "vx", "vy", "vz", "q", "m"]
DT = 1e-3


@dace.program
def particle_step(
    x: dace.float64[N],
    y: dace.float64[N],
    z: dace.float64[N],
    vx: dace.float64[N],
    vy: dace.float64[N],
    vz: dace.float64[N],
    q: dace.float64[N],
    m: dace.float64[N],
) -> None:
    """Update every particle in place. All reads use the old values."""
    for i in dace.map[0:N] @ dace.ScheduleType.Sequential:
        x[i] = x[i] + DT * vx[i]
        y[i] = y[i] + DT * vy[i]
        z[i] = z[i] + DT * vz[i]
        vx[i] = vx[i] + DT * 0.1 * q[i]
        vy[i] = vy[i] + DT * 0.2 * q[i]
        vz[i] = vz[i] + DT * 0.3 * q[i]
        m[i] = m[i] + DT * q[i]
        q[i] = q[i] * 0.999


def oracle(
    x: npt.NDArray[numpy.float64],
    y: npt.NDArray[numpy.float64],
    z: npt.NDArray[numpy.float64],
    vx: npt.NDArray[numpy.float64],
    vy: npt.NDArray[numpy.float64],
    vz: npt.NDArray[numpy.float64],
    q: npt.NDArray[numpy.float64],
    m: npt.NDArray[numpy.float64],
) -> dict[str, npt.NDArray[numpy.float64]]:
    """The same step in numpy, computed from the original inputs."""
    return {
        "x": x + DT * vx,
        "y": y + DT * vy,
        "z": z + DT * vz,
        "vx": vx + DT * 0.1 * q,
        "vy": vy + DT * 0.2 * q,
        "vz": vz + DT * 0.3 * q,
        "m": m + DT * q,
        "q": q * 0.999,
    }


def make_inputs(n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    rng = numpy.random.default_rng(seed)
    return {f: rng.random(n) for f in FIELDS}


def run_closure(inputs: Arrays, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """Return a runner that binds fresh copies of the fields."""

    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[numpy.generic]]:
        fields = {f: inputs[f].copy() for f in FIELDS}
        sdfg(N=n, **fields)
        return fields

    return run
