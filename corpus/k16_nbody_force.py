# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""All-pairs gravity, one step.

    acc[i]  = sum_j  m[j] * (pos[j] - pos[i]) / (|pos[j]-pos[i]|^2 + soft)^(3/2)
    vel'[i] = vel[i] + DT * acc[i]
    pos'[i] = pos[i] + DT * vel'[i]

Every ``i`` reads all of ``pos``. The sweep permutes ``pos``: ``(N, 3)`` or ``(3, N)``.

Source: NPBench ``nbody``. Slattery et al., Cabana, JOSS 2022.
"""

from collections.abc import Callable

import dace
import numpy
import numpy.typing as npt

from relayout.corpus import Arrays, bind_run


N = dace.symbol("N")

DT = 1e-2
SOFT = 1e-3  # keeps the i == j term finite


@dace.program
def nbody_force(
    pos: dace.float64[N, 3],
    vel: dace.float64[N, 3],
    mass: dace.float64[N],
    out_vel: dace.float64[N, 3],
    out_pos: dace.float64[N, 3],
) -> None:
    """Sum the pair forces over ``j``, then update velocity and position per body."""
    acc = numpy.zeros((N, 3), dace.float64)
    for i, j in dace.map[0:N, 0:N] @ dace.ScheduleType.Sequential:
        dx = pos[j, 0] - pos[i, 0]
        dy = pos[j, 1] - pos[i, 1]
        dz = pos[j, 2] - pos[i, 2]
        inv = 1.0 / (dx * dx + dy * dy + dz * dz + SOFT) ** 1.5
        acc[i, 0] += mass[j] * dx * inv
        acc[i, 1] += mass[j] * dy * inv
        acc[i, 2] += mass[j] * dz * inv
    for i in dace.map[0:N] @ dace.ScheduleType.Sequential:
        out_vel[i, 0] = vel[i, 0] + DT * acc[i, 0]
        out_vel[i, 1] = vel[i, 1] + DT * acc[i, 1]
        out_vel[i, 2] = vel[i, 2] + DT * acc[i, 2]
        out_pos[i, 0] = pos[i, 0] + DT * out_vel[i, 0]
        out_pos[i, 1] = pos[i, 1] + DT * out_vel[i, 1]
        out_pos[i, 2] = pos[i, 2] + DT * out_vel[i, 2]


def oracle(
    pos: npt.NDArray[numpy.float64], vel: npt.NDArray[numpy.float64], mass: npt.NDArray[numpy.float64]
) -> dict[str, npt.NDArray[numpy.float64]]:
    diff = pos[None, :, :] - pos[:, None, :]
    inv = (numpy.square(diff).sum(-1) + SOFT) ** -1.5
    acc = (mass[None, :, None] * diff * inv[:, :, None]).sum(1)
    out_vel = vel + DT * acc
    out_pos = pos + DT * out_vel
    return {"out_vel": out_vel, "out_pos": out_pos}


def make_inputs(n: int, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    rng = numpy.random.default_rng(seed)
    return {"pos": rng.random((n, 3)), "vel": rng.random((n, 3)), "mass": rng.random(n) + 0.5}


def run_closure(inputs: Arrays, n: int) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    return bind_run(
        inputs,
        {"out_vel": lambda: numpy.zeros((n, 3)), "out_pos": lambda: numpy.zeros((n, 3))},
        {"N": n},
    )
