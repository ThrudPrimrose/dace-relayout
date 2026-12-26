# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An argument skips the conversion into its layout only when the program provably writes every cell on every path:
otherwise the conversion back overwrites the caller's cells with uninitialized memory."""

import copy
from typing import Any

import dace
import numpy as np
import pytest
from dace import nodes
from dace.libraries.comm.nodes import BlockGather, Gather, Gatherv, Recv
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, ReturnBlock

from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.sdfg.common import fully_written, is_written
from relayout.requests import parse_requests
from tests.conftest import variant

N, K = (dace.symbol(s) for s in "NK")

PAD_A = {"action": "pad", "array": "A", "digit": "i0", "amount": 3}


def padded(sdfg: dace.SDFG, keep: tuple[str, ...] = (), **arguments: Any) -> np.ndarray:  # noqa: ANN401
    """``A = 1..8`` after ``sdfg`` with ``A`` padded, checked against the original program."""
    laid = copy.deepcopy(sdfg)
    variant(sdfg, "ref")
    apply_requests(laid, parse_requests({"operations": [PAD_A], "keep_layout": list(keep)}))
    variant(laid, "laid")
    expected, got = np.arange(1.0, 9.0), np.arange(1.0, 9.0)
    sdfg(A=expected, N=8, **arguments)
    laid(A=got, N=8, **arguments)
    np.testing.assert_array_equal(got, expected)
    return got


def fill(state: dace.SDFGState, array: str) -> None:
    state.add_mapped_tasklet(
        "fill", {"i": "0:N"}, {}, "o = 2.0", {"o": dace.Memlet(f"{array}[i]")}, external_edges=True
    )


def returning(name: str, array: str) -> dace.SDFG:
    """``if c > 0: return``, then every cell of ``array`` written."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("c", dace.int64)
    sdfg.add_array(array, [N], dace.float64)
    branch = ConditionalBlock("early")
    sdfg.add_node(branch, is_start_block=True)
    body = ControlFlowRegion("body")
    body.add_node(ReturnBlock("return"), is_start_block=True)  # pyright: ignore[reportAbstractUsage]
    branch.add_branch(CodeBlock("c > 0"), body)
    fill(sdfg.add_state_after(branch), array)
    return sdfg


@pytest.mark.parametrize("nested", [False, True])
def test_a_return_before_the_full_write(nested: bool) -> None:
    """Reproducer (never remove): an early return left ``A`` unwritten, and the caller got garbage."""
    sdfg = returning(f"early_return_{nested}", "A")
    if nested:
        inner, sdfg = returning("early_return_inner", "X"), dace.SDFG("early_return_outer")
        sdfg.add_symbol("c", dace.int64)
        sdfg.add_array("A", [N], dace.float64)
        state = sdfg.add_state()
        node = state.add_nested_sdfg(inner, {}, {"X"}, {"N": "N", "c": "c"})
        state.add_edge(node, "X", state.add_write("A"), None, dace.Memlet("A[0:N]"))
    assert padded(sdfg, c=1)[0] == 1.0


@dace.program
def under_empty_map(A: dace.float64[N], B: dace.float64[K, N]) -> None:
    for k in dace.map[0:K]:
        for i in dace.map[0:N]:
            A[i] = B[k, i]


def test_a_full_write_under_a_map_without_iterations() -> None:
    """Reproducer (never remove): ``K = 0`` runs no write, and the caller got garbage."""
    assert padded(under_empty_map.to_sdfg(simplify=True), B=np.ones((0, 8)), K=0)[0] == 1.0


def one_cell(source: str) -> dace.SDFG:
    """``A[2] = 7`` through a memlet of the whole array."""
    sdfg = dace.SDFG(f"one_cell_{source}")
    sdfg.add_array("A", [N], dace.float64)
    state = sdfg.add_state()
    whole = dace.Memlet("A[0:N]")
    if source == "tasklet":
        writer = state.add_tasklet("write", {}, {"o"}, "o[2] = 7.0")
        state.add_edge(writer, "o", state.add_write("A"), None, whole)
        return sdfg
    writer = state.add_tasklet("write", {}, {"o"}, "o = 7.0")
    if source == "kept":
        inner = dace.SDFG("one_cell_inner")
        inner.add_symbol("N", dace.int64)
        inner.add_array("X", [N], dace.float64)
        state.remove_node(writer)
        inside = inner.add_state()
        writer = inside.add_tasklet("write", {}, {"o"}, "o = 7.0")
        inside.add_edge(writer, "o", inside.add_write("X"), None, dace.Memlet("X[2]"))
        node = state.add_nested_sdfg(inner, {}, {"X"}, {"N": "N"})
        state.add_edge(node, "X", state.add_write("A"), None, whole)
        return sdfg
    sdfg.add_view("V", [N], dace.float64)
    view = state.add_access("V")
    state.add_edge(writer, "o", view, None, dace.Memlet("V[2]"))
    if source == "view":
        state.add_edge(view, "views", state.add_write("A"), None, whole)
        view.add_out_connector("views")
    else:  # bound by its incoming edge
        state.add_edge(state.add_read("A"), None, view, "views", whole)
        view.add_in_connector("views")
    return sdfg


@pytest.mark.parametrize("source", ["tasklet", "view", pytest.param("bound_view", marks=pytest.mark.extended), "kept"])
def test_one_cell_written_through_a_whole_memlet(source: str) -> None:
    """Reproducer (never remove): the memlet's subset passed for the cells written, so the caller got garbage in the
    others. The write into a view its incoming edge binds was lost."""
    keep = ("one_cell_inner",) if source == "kept" else ()
    assert padded(one_cell(source), keep).tolist() == [1.0, 2.0, 7.0, 4.0, 5.0, 6.0, 7.0, 8.0]


@pytest.mark.parametrize(
    ("node", "connector"),
    [
        (Gather("gather"), "_outbuffer"),
        (Gatherv("gatherv"), "_outbuffer"),
        (BlockGather("block_gather"), "_out_buffer"),
        (Recv("recv"), "_buffer"),
    ],
)
def test_a_receive_that_may_leave_its_buffer_is_no_full_write(node: nodes.LibraryNode, connector: str) -> None:
    """Reproducer (never remove): ``Gatherv`` and ``BlockGather`` fill their buffer on the root alone, and a ``Recv``
    from ``MPI_PROC_NULL`` fills nothing, yet all passed for full writes."""
    sdfg = dace.SDFG("receive")
    sdfg.add_array("A", [N], dace.float64)
    state = sdfg.add_state()
    state.add_node(node)
    state.add_edge(node, connector, state.add_write("A"), None, dace.Memlet("A[0:N]"))
    assert is_written(sdfg, "A") and not fully_written(sdfg, "A")


def test_a_provably_full_write_needs_no_conversion_in() -> None:
    sdfg = dace.SDFG("full_write")
    sdfg.add_array("A", [N], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "fill", {"t": "0:3", "i": "0:N"}, {}, "o = 2.0", {"o": dace.Memlet("A[i]")}, external_edges=True
    )
    assert fully_written(sdfg, "A")
