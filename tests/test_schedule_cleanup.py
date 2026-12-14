# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The schedule cleanup after a layout: a sequential loop over a blocked array is tiled like a map, the worklist
visits each map a bounded number of times, and ``schedule_cleanup`` runs it at the end of ``apply_requests``."""

import pytest
from unittest import mock

import numpy as np

import dace

from dace.sdfg.state import LoopRegion
from relayout.layout import IndexMap
from relayout.ops import ArraySpec, Block, Requests, run
from relayout.ordered import OrderedSet
from relayout.passes.sdfg import canonicalize_schedule as module
from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.sdfg.canonicalize_schedule import canonicalize_schedule
from relayout.passes.sdfg.prepare import prepare
from relayout.passes.sdfg.relayout_array import relayout_array
from tests.conftest import variant

pytestmark = pytest.mark.extended

K, N, M = (dace.symbol(s) for s in "KNM")


def blocked(name: str, shape: list[str]) -> IndexMap:
    return run([Block(name, "i0", "4", ("o", "f"))], [ArraySpec(name, len(shape))], (), "operations").layout(
        name, shape
    )


@dace.program
def sequential(A: dace.float64[4 * K], B: dace.float64[4 * K]) -> None:
    for i in range(4 * K):  # pyright: ignore[reportArgumentType]
        B[i] = A[i] * 2.0


@dace.program
def scale(A: dace.float64[N, M], B: dace.float64[N, M]) -> None:
    for i, j in dace.map[0:N, 0:M]:
        B[i, j] = A[i, j] * 2.0


def loops(sdfg: dace.SDFG) -> list[LoopRegion]:
    return [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]


def point_accesses(sdfg: dace.SDFG, array: str) -> list[str]:
    return [
        str(e.data.subset)
        for state in sdfg.states()
        for e in state.edges()
        if e.data.data == array and e.data.subset is not None and e.data.subset.num_elements() == 1
    ]


def test_a_loop_over_a_blocked_array_is_tiled() -> None:
    sdfg = sequential.to_sdfg(simplify=False)
    variant(sdfg, "loop_tiled")
    relayout_array(sdfg, "A", blocked("A", ["4*K"]), convert=False)
    assert [r.loop_variable for r in loops(sdfg)] == ["i"]
    assert canonicalize_schedule(sdfg) == 1
    sdfg.validate()
    assert [r.loop_variable for r in loops(sdfg)] == ["i_o", "i"]
    accesses = point_accesses(sdfg, "A")
    assert "i_o, i" in accesses
    assert not any("Mod" in a or "floor" in a for a in accesses)
    a, b = np.arange(12.0), np.zeros(12)
    sdfg(A=a.reshape(3, 4).copy(), B=b, K=3)
    np.testing.assert_allclose(b, 2 * a)


def test_a_loop_reading_its_blocks_through_an_interstate_edge_is_tiled() -> None:
    sdfg = dace.SDFG("interstate_loop")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("A", [K, 4], dace.float64)
    sdfg.add_array("B", [4 * K], dace.float64)
    loop = LoopRegion("loop", "i < 4 * K", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    read = loop.add_state("read", is_start_block=True)
    write = loop.add_state("write")
    loop.add_edge(read, write, dace.InterstateEdge(assignments={"x": "A[i // 4, i % 4]"}))
    tasklet = write.add_tasklet("copy", {}, {"b"}, "b = x")
    write.add_edge(tasklet, "b", write.add_write("B"), None, dace.Memlet("B[i]"))
    variant(sdfg, "interstate")
    assert canonicalize_schedule(sdfg) == 1
    sdfg.validate()
    (inner,) = [r for r in loops(sdfg) if r.loop_variable == "i"]
    (edge,) = inner.edges()
    assert edge.data.assignments["x"].replace(" ", "") == "(A[i_o,i])"
    a = np.arange(12.0).reshape(3, 4).copy()
    b = np.zeros(12)
    sdfg(A=a, B=b, K=3)
    np.testing.assert_allclose(b, a.reshape(-1))


def test_a_loop_reading_its_variable_at_two_widths_stays() -> None:
    sdfg = dace.SDFG("two_widths")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("A", [4 * K], dace.float64)
    sdfg.add_array("B", [4 * K], dace.float64)
    loop = LoopRegion("loop", "i < 4 * K", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("copy", OrderedSet(["a", "c"]), {"b"}, "b = a + c")
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet("A[(i // 4) * 4]"))
    state.add_edge(state.add_read("A"), None, tasklet, "c", dace.Memlet("A[(i // 2) * 2]"))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[i]"))
    assert canonicalize_schedule(sdfg) == 0
    assert [r.loop_variable for r in loops(sdfg)] == ["i"]


def many_maps(count: int) -> dace.SDFG:
    sdfg = dace.SDFG(f"many_maps_{count}")
    sdfg.add_symbol("K", dace.int64)
    for n in range(count + 1):
        sdfg.add_array(f"A{n}", [4 * K], dace.float64)
    state = sdfg.add_state()
    for n in range(count):
        state.add_mapped_tasklet(
            f"m{n}",
            {"i": "0:4*K"},
            {"x": dace.Memlet(f"A{n}[i]")},
            "y = x + 1",
            {"y": dace.Memlet(f"A{n + 1}[i]")},
            external_edges=True,
        )
    return sdfg


def test_the_worklist_visits_each_map_a_bounded_number_of_times() -> None:
    count = 12
    sdfg = many_maps(count)
    for n in range(count + 1):
        relayout_array(sdfg, f"A{n}", blocked("A", ["4*K"]), convert=False)
    with mock.patch.object(module, "block_widths", autospec=True, side_effect=module.block_widths) as widths:
        tiled = canonicalize_schedule(sdfg)
    assert tiled == count
    # each map once, then the outer and the inner map of each tiling once more
    assert widths.call_count == count + 2 * tiled
    sdfg.validate()


def test_the_schedule_cleanup_option_tiles_after_the_layout() -> None:
    a = np.random.default_rng(0).random((5, 10))
    results = {}
    for cleanup in (False, True):
        sdfg = prepare(scale.to_sdfg(simplify=True))
        variant(sdfg, f"cleanup_{cleanup}")
        requests = Requests(operations=(Block("A", "i1", "4", ("o", "f")),), schedule_cleanup=cleanup)
        apply_requests(sdfg, requests, convert=False)
        sdfg.validate()
        results[cleanup] = point_accesses(sdfg, "A")
        b = np.zeros((5, 10))
        a_laid = np.zeros((5, 3, 4))
        a_laid.reshape(5, 12)[:, :10] = a
        sdfg(A=a_laid, B=b, N=5, M=10)
        np.testing.assert_allclose(b, 2 * a)
    assert any("floor" in access for access in results[False])
    assert not any("floor" in access or "Mod" in access for access in results[True])
    assert "i, j_o, j" in results[True]


if __name__ == "__main__":
    test_a_loop_over_a_blocked_array_is_tiled()
    test_a_loop_reading_its_blocks_through_an_interstate_edge_is_tiled()
    test_a_loop_reading_its_variable_at_two_widths_stays()
    test_the_worklist_visits_each_map_a_bounded_number_of_times()
    test_the_schedule_cleanup_option_tiles_after_the_layout()
