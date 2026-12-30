# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The programs that layout transformations are tested and measured on.

Each module holds a DaCe program, a numpy ``oracle``, ``make_inputs`` and ``run_closure``.
``omen_sse`` holds the OMEN SSE kernel in Python, Fortran and MPI form.
``fortran/`` holds Fortran inputs. No test reads them.
The candidate layouts live in ``tests/layout_candidates.py``.
"""

from collections.abc import Callable, Mapping

import dace
import numpy as np
import numpy.typing as npt

type Arrays = Mapping[str, npt.NDArray[np.generic]]


def bind_run(
    inputs: Arrays,
    makers: Mapping[str, Callable[[], npt.NDArray[np.generic]]],
    symbols: Mapping[str, int],
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[np.generic]]]:
    """Return a runner that copies the inputs, builds fresh outputs and calls the SDFG."""

    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[np.generic]]:
        args: dict[str, object] = {name: value.copy() for name, value in inputs.items() if name not in makers}
        made = {name: make() for name, make in makers.items()}
        args.update(made)
        args.update(symbols)
        sdfg(**args)
        return made

    return run
