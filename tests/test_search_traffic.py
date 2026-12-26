# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The traffic walk against a brute-force count: every access of a small program is enumerated, and each stream's
changes of block are counted."""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")

from collections.abc import Callable

import dace
import numpy as np
import pytest
from dace.libraries.comm.nodes import Allreduce
from dace.libraries.standard import Reduce
from dace.sdfg.state import LoopRegion

from relayout.search.ledger import sdfg_ledger

n = 24
N = dace.symbol("N")
SYMBOLS = {"N": n}
ROW, COL = np.indices((n, n)).reshape(2, -1)
LINE = np.arange(n)

#: Per array, the element offsets of each stream in the order the program visits them.
type Traces = dict[str, list[np.ndarray]]


def mapped(
    ranges: dict[str, str], reads: dict[str, str], writes: dict[str, str], arrays: dict[str, tuple[object, ...]]
) -> dace.SDFG:
    sdfg = dace.SDFG("mapped")
    for name, shape in arrays.items():
        sdfg.add_array(name, shape, dace.float64)
    inputs = {f"in{k}": dace.Memlet(f"{name}[{index}]") for k, (name, index) in enumerate(reads.items())}
    outputs = {f"out{k}": dace.Memlet(f"{name}[{index}]") for k, (name, index) in enumerate(writes.items())}
    code = "\n".join(f"{connector} = 1.0" for connector in outputs)
    sdfg.add_state("s").add_mapped_tasklet("m", ranges, inputs, code, outputs, external_edges=True)
    return sdfg


def swept_row() -> tuple[dace.SDFG, Traces]:
    sdfg = mapped({"i": "0:N"}, {"a": "i, 0:N"}, {"b": "i"}, {"a": (N, N), "b": (N,)})
    return sdfg, {"a": [ROW * n + COL], "b": [LINE]}


def nested_in_a_map() -> tuple[dace.SDFG, Traces]:
    """The nested map reuses the outer parameter's name, and its size symbol ``M`` is the caller's ``N - 1``."""
    inner = dace.SDFG("inner")
    M = dace.symbol("M")
    inner.add_symbol("M", dace.int64)
    inner.add_symbol("row", dace.int64)
    inner.add_array("x", [M + 1, M + 1], dace.float64)
    inner.add_array("y", [M + 1, M + 1], dace.float64)
    reads, writes = {"p": dace.Memlet("x[row, i]")}, {"q": dace.Memlet("y[row, i]")}
    inner.add_state("copy").add_mapped_tasklet("c", {"i": "0:M"}, reads, "q = p", writes, external_edges=True)
    sdfg = dace.SDFG("outer")
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_array("b", [N, N], dace.float64)
    state = sdfg.add_state("s")
    entry, leave = state.add_map("rows", {"i": "0:N"})
    node = state.add_nested_sdfg(inner, {"x"}, {"y"}, {"M": N - 1, "row": "i"})
    state.add_memlet_path(state.add_read("a"), entry, node, dst_conn="x", memlet=dace.Memlet("a[i, 0:N]"))
    state.add_memlet_path(node, leave, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[i, 0:N]"))
    keep = n - 1 > COL
    return sdfg, {"a": [(ROW * n + COL)[keep]], "b": [(ROW * n + COL)[keep]]}


def sibling_maps() -> tuple[dace.SDFG, Traces]:
    sdfg = dace.SDFG("siblings")
    for name in "abd":
        sdfg.add_array(name, [N, N], dace.float64)
    state = sdfg.add_state("s")
    outer, outer_exit = state.add_map("rows", {"i": "0:N"})
    read = state.add_read("a")
    for param, target in (("j", "b"), ("k", "d")):
        entry, leave = state.add_map(param, {param: "0:N"})
        tasklet = state.add_tasklet(param, {"p"}, {"q"}, "q = p")
        state.add_memlet_path(read, outer, entry, tasklet, dst_conn="p", memlet=dace.Memlet(f"a[i, {param}]"))
        write = state.add_write(target)
        memlet = dace.Memlet(f"{target}[i, {param}]")
        state.add_memlet_path(tasklet, leave, outer_exit, write, src_conn="q", memlet=memlet)
    row = ROW * n + COL
    return sdfg, {"a": [row, row], "b": [row], "d": [row]}


@dace.program
def repeated(a: dace.float64[N], b: dace.float64[N]) -> None:
    for _ in range(10):
        for i in dace.map[0:N]:
            b[i] = a[i]


def loop() -> tuple[dace.SDFG, Traces]:
    return repeated.to_sdfg(simplify=True), {"a": [np.tile(LINE, 10)], "b": [np.tile(LINE, 10)]}


@dace.program
def row_by_row(a: dace.float64[N, N], b: dace.float64[N, N]) -> None:
    for i in range(1, N):  # pyright: ignore[reportArgumentType]  # a dace symbol
        for j in dace.map[0:N]:
            b[i, j] = a[i - 1, j]


def loop_iterator_in_the_index() -> tuple[dace.SDFG, Traces]:
    row = (ROW * n + COL)[ROW < n - 1]
    return row_by_row.to_sdfg(simplify=True), {"a": [row], "b": [row + n]}


def triangle() -> tuple[dace.SDFG, Traces]:
    sdfg = mapped({"i": "0:N", "j": "0:i"}, {"a": "i, j"}, {"b": "i, j"}, {"a": (N, N), "b": (N, N)})
    row = (ROW * n + COL)[ROW > COL]
    return sdfg, {"a": [row], "b": [row]}


def ragged_tiles() -> tuple[dace.SDFG, Traces]:
    ranges = {"t": "0:N:7", "i": "0:N", "j": "t:min(N, t + 7)"}
    sdfg = mapped(ranges, {"a": "i, j"}, {"b": "j, i"}, {"a": (N, N), "b": (N, N)})
    points = [(i, j) for t in range(0, n, 7) for i in range(n) for j in range(t, min(n, t + 7))]
    i, j = np.array(points).T
    return sdfg, {"a": [i * n + j], "b": [j * n + i]}


@dace.program
def halves(a: dace.float64[2 * N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = a[i] + a[i + N]


def two_halves() -> tuple[dace.SDFG, Traces]:
    return halves.to_sdfg(simplify=True), {"a": [LINE, LINE + n], "b": [LINE]}


@dace.program
def symmetrized(a: dace.float64[N, N], b: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        b[i, j] = a[i, j] + a[j, i]


def both_orders() -> tuple[dace.SDFG, Traces]:
    return symmetrized.to_sdfg(simplify=True), {"a": [ROW * n + COL, COL * n + ROW], "b": [ROW * n + COL]}


@dace.program
def two_fields(a: dace.float64[2, N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = a[0, i] + a[1, i]


def struct_of_arrays() -> tuple[dace.SDFG, Traces]:
    return two_fields.to_sdfg(simplify=True), {"a": [LINE, LINE + n], "b": [LINE]}


@dace.program
def five_points(a: dace.float64[N, N], b: dace.float64[N, N]) -> None:
    for i, j in dace.map[1 : N - 1, 1 : N - 1]:
        b[i, j] = a[i - 1, j] + a[i, j - 1] + a[i, j] + a[i, j + 1] + a[i + 1, j]


def stencil() -> tuple[dace.SDFG, Traces]:
    """The rows a stencil reads again are still cached: one stream."""
    inside = (ROW * n + COL)[(ROW > 0) & (ROW < n - 1) & (COL > 0) & (COL < n - 1)]
    return five_points.to_sdfg(simplify=True), {"a": [inside], "b": [inside]}


def copy_edges() -> tuple[dace.SDFG, Traces]:
    """A copy between access nodes, one of a part, and one inside a map through a row buffer."""
    sdfg = dace.SDFG("copies")
    for name in "abcd":
        sdfg.add_array(name, [N, N], dace.float64)
    sdfg.add_transient("row", [N], dace.float64)
    state = sdfg.add_state("s")
    state.add_nedge(state.add_read("a"), state.add_write("b"), dace.Memlet("a[0:N, 0:N]"))
    state.add_nedge(state.add_read("c"), state.add_write("b"), dace.Memlet("c[2:6, 0:N] -> [1:5, 0:N]"))
    entry, leave = state.add_map("rows", {"i": "0:N"})
    row = state.add_access("row")
    state.add_memlet_path(state.add_read("a"), entry, row, memlet=dace.Memlet("a[i, 0:N] -> [0:N]"))
    state.add_memlet_path(
        row, leave, state.add_write("d"), memlet=dace.Memlet(data="d", subset="i, 0:N", other_subset="0:N")
    )
    every, part = ROW * n + COL, (ROW * n + COL)[(ROW >= 1) & (ROW < 5)]
    return sdfg, {"a": [every, every], "b": [every, part], "c": [part + n], "d": [every], "row": [COL, COL]}


def view_of_a_row() -> tuple[dace.SDFG, Traces]:
    sdfg = dace.SDFG("viewed")
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_view("v", [N], dace.float64, strides=[N])
    state = sdfg.add_state("s")
    view = state.add_access("v")
    state.add_edge(state.add_read("a"), None, view, "views", dace.Memlet("a[0:N, 3]"))
    nodes = {"input_nodes": {"v": view}, "external_edges": True}
    reads, writes = {"p": dace.Memlet("v[i]")}, {"q": dace.Memlet("b[i]")}
    state.add_mapped_tasklet("m", {"i": "0:N"}, reads, "q = p", writes, **nodes)
    return sdfg, {"a": [LINE * n + 3], "b": [LINE]}


@dace.program
def running_minimum(a: dace.float64[N, N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        best = dace.float64(1e38)
        for j in range(N):  # pyright: ignore[reportArgumentType]  # a dace symbol
            d = a[i, j]
            if d < best:
                best = d
        b[i] = best


def branch_on_registers() -> tuple[dace.SDFG, Traces]:
    return running_minimum.to_sdfg(simplify=True), {"a": [ROW * n + COL], "b": [LINE]}


CASES = [
    branch_on_registers,
    swept_row,
    nested_in_a_map,
    sibling_maps,
    loop,
    loop_iterator_in_the_index,
    triangle,
    ragged_tiles,
    two_halves,
    both_orders,
    struct_of_arrays,
    stencil,
    copy_edges,
    view_of_a_row,
]


def block_changes(traces: Traces, elements: int) -> dict[str, int]:
    blocks = {name: [trace // elements for trace in streams] for name, streams in traces.items()}
    return {name: sum(1 + int(np.count_nonzero(np.diff(b))) for b in streams) for name, streams in blocks.items()}


@pytest.mark.parametrize("case", CASES)
def test_the_count_is_the_brute_force_count(case: Callable[[], tuple[dace.SDFG, Traces]]) -> None:
    """Reproducer (never remove): ranges counted as one element, nested SDFGs and loop bodies once, sibling maps
    multiplied, copies not at all, and separate streams of one array as one stream."""
    sdfg, traces = case()
    sdfg.validate()
    kernels = sdfg_ledger(sdfg, SYMBOLS, line_bytes=8, sector_bytes=8).kernels
    counted = {name: counts for kernel in kernels for name, counts in kernel.arrays.items()}
    assert {name: messages for name, (messages, _) in counted.items()} == block_changes(traces, 1)
    lines = sdfg_ledger(sdfg, SYMBOLS, line_bytes=64, sector_bytes=64).kernels
    exact = block_changes(traces, 8)
    for kernel in lines:
        for name, (messages, _) in kernel.arrays.items():
            # a row starts a new line in the model, where the last one may still hold its first elements
            assert exact[name] * 0.8 <= messages <= exact[name] * 1.3, (name, messages, exact[name])


def test_a_written_block_moves_twice_and_its_neighbour_once() -> None:
    sdfg = mapped({"i": "0:N"}, {"a": "i + N"}, {"a": "i"}, {"a": (2 * N,)})
    assert sdfg_ledger(sdfg, SYMBOLS, line_bytes=8, sector_bytes=8).totals() == (2 * n, 3 * 8 * n)


def test_an_allreduce_in_a_nested_sdfg_under_a_loop_is_communication() -> None:
    """Reproducer (never remove): communication in a nested SDFG was priced at one rank, or as memory traffic."""
    inner = dace.SDFG("inner")
    inner.add_array("x", [N], dace.float64)
    inner.add_array("y", [N], dace.float64)
    state = inner.add_state("reduce")
    node = Allreduce("sum")
    state.add_edge(state.add_read("x"), None, node, "_inbuffer", dace.Memlet("x[0:N]"))
    state.add_edge(node, "_outbuffer", state.add_write("y"), None, dace.Memlet("y[0:N]"))
    sdfg = dace.SDFG("outer")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    body = LoopRegion("steps", "t < 5", "t", "t = 0", "t = t + 1")
    sdfg.add_node(body, is_start_block=True)
    outer = body.add_state("s", is_start_block=True)
    nested = outer.add_nested_sdfg(inner, {"x"}, {"y"}, {"N": N})
    outer.add_edge(outer.add_read("a"), None, nested, "x", dace.Memlet("a[0:N]"))
    outer.add_edge(nested, "y", outer.add_write("b"), None, dace.Memlet("b[0:N]"))
    with pytest.raises(ValueError, match="no rank count"):
        sdfg_ledger(sdfg, SYMBOLS)
    (kernel,) = sdfg_ledger(sdfg, SYMBOLS, ranks=8).kernels
    (call,) = kernel.comm
    assert (kernel.messages, kernel.bytes_moved) == (0, 0)
    assert (call.messages, call.bytes_moved, call.buffer_bytes) == (5 * 6, 5 * 3 * 8 * n, 8 * n)


def library_beside_a_map() -> dace.SDFG:
    sdfg = mapped({"i": "0:N"}, {"a": "i"}, {"b": "i"}, {"a": (N,), "b": (N,), "s": (1,)})
    (state,) = sdfg.states()
    node = Reduce("r", "lambda x, y: x + y")
    state.add_nedge(state.add_read("a"), node, dace.Memlet("a[0:N]"))
    state.add_nedge(node, state.add_write("s"), dace.Memlet("s[0]"))
    return sdfg


@dace.program
def while_loop(a: dace.float64[N]) -> None:
    while a[0] < 10:
        a[:] = a + 1


@dace.program
def branch(a: dace.float64[N], c: dace.int64) -> None:
    if c > 0:
        a[:] = 1.0


@pytest.mark.parametrize(
    ("build", "reason"),
    [
        (library_beside_a_map, "Reduce has no price rule"),
        (lambda: while_loop.to_sdfg(simplify=True), "no static trip count"),
        (lambda: branch.to_sdfg(simplify=True), "may not run|not known"),
    ],
)
def test_what_has_no_count_is_refused_by_name(build: Callable[[], dace.SDFG], reason: str) -> None:
    """Reproducer (never remove): a library node beside a map, a while loop and a branch went by without a word."""
    with pytest.raises(ValueError, match=reason):
        sdfg_ledger(build(), SYMBOLS)


def test_a_replay_of_an_array_the_program_does_not_have_is_an_error() -> None:
    """Reproducer (never remove): a misspelled name left the static count in place."""
    sdfg, _ = two_halves()
    with pytest.raises(ValueError, match="typo"):
        sdfg_ledger(sdfg, SYMBOLS, replay={"typo": (1.0, 1.0)})
