# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The relayout corpus: the input programs layout transformations are tested and benchmarked on, shipped as
:mod:`relayout.corpus`. Each module holds a dace-numpy program, its numpy ``oracle``, ``make_inputs`` and a
``run_closure`` binding fresh outputs; :mod:`omen_sse` is the OMEN SSE kernel (Python, Fortran, MPI), and
``fortran/`` holds Fortran inputs no test reads. A module imports relayout only for the shared ``bind_run``
sweep helper; the layouts tried on it live with the tests (``tests/layout_candidates.py``).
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
    """Copy inputs, build fresh outputs, call the SDFG, return the outputs."""

    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[np.generic]]:
        args: dict[str, object] = {name: value.copy() for name, value in inputs.items() if name not in makers}
        made = {name: make() for name, make in makers.items()}
        args.update(made)
        args.update(symbols)
        sdfg(**args)
        return made

    return run
