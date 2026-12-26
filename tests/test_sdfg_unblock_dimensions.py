# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""UnblockDimensions rewrites every use of a blocked array."""

import dace
import numpy as np
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion

from relayout.passes.sdfg.unblock_dimensions import UnblockDimensions


def test_a_condition_reads_the_unblocked_array() -> None:
    """Reproducer (never remove): a condition kept its blocked subscript, which no longer compiled."""
    sdfg = dace.SDFG("unblock_condition")
    sdfg.add_array("A", [2, 4], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    branch = ConditionalBlock("branch")
    sdfg.add_node(branch, is_start_block=True)
    body = ControlFlowRegion("body")
    state = body.add_state(is_start_block=True)
    write = state.add_tasklet("write", {}, {"o"}, "o = 5.0")
    state.add_edge(write, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    branch.add_branch(CodeBlock("A[1, 2] > 5"), body)

    UnblockDimensions({"A": ([True], [4])}).apply_pass(sdfg, {})

    b = np.zeros(1)
    sdfg(A=np.arange(8.0), B=b)
    assert b[0] == 5.0
