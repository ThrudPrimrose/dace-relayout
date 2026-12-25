# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""prepare refuses an argument whose strides are not packed before it rewrites anything: the caller's SDFG is
left as it was."""

import json

import dace
import pytest

from relayout.passes.sdfg.common import LayoutError
from relayout.passes.sdfg.prepare import prepare

pytestmark = pytest.mark.extended

N = dace.symbol("N")


@dace.program
def double(A: dace.float64[N], B: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        B[i] = 2.0 * A[i]


def test_a_strided_argument_is_refused_before_the_sdfg_changes() -> None:
    sdfg = double.to_sdfg(simplify=True)
    desc = sdfg.arrays["A"]
    assert isinstance(desc, dace.data.Array)
    desc.set_shape(desc.shape, strides=(2,), total_size=2 * N)
    before = json.dumps(sdfg.to_json(), sort_keys=True)
    with pytest.raises(LayoutError, match="lay out packed arrays only"):
        prepare(sdfg)
    assert json.dumps(sdfg.to_json(), sort_keys=True) == before
