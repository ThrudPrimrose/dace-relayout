# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The loops of a Python function after a layout; the counterpart of tests/test_sdfg_canonicalize_schedule.py: a
loop over a blocked array is tiled so its accesses lose their ``//`` and ``%``, a tiled nest over a flat array
is merged back, and an independent loop nest is ordered by stride; every result computes what the function
computed."""

import ast
from typing import Any

import numpy as np
import pytest

from relayout.layout import IndexMap
from relayout.ops import ArraySpec, Block, Operation, Permute, run
from relayout.passes.py.canonicalize_schedule import canonicalize_schedule
from relayout.passes.py.relayout_array import relayout_array
from tests.conftest import rewritten


def layout(ops: list[Operation], shape: list[str]) -> IndexMap:
    return run(ops, [ArraySpec("A", len(shape))], (), "operations").layout("A", shape)


def scale(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    for i in range(N):
        for j in range(M):
            B[i, j] = A[i, j] * 2.0


def tiled(A: np.ndarray, B: np.ndarray, K: int) -> None:  # noqa: N803
    for jo in range(K):
        for ji in range(4):
            B[4 * jo + ji] = 2.0 * A[4 * jo + ji]


def interior(A: np.ndarray, B: np.ndarray, N: int) -> None:  # noqa: N803
    for i in range(1, N - 1):
        B[i] = A[i] * 2.0


def accumulate(A: np.ndarray, s: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    for i in range(N):
        for j in range(M):
            s[0] = s[0] + A[i, j]


def nesting(source: str) -> list[list[str]]:
    """The variables of every perfect loop nest, outermost first."""
    out, inner = [], set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.For) or id(node) in inner:
            continue
        chain = [node]
        while len(chain[-1].body) == 1 and isinstance(chain[-1].body[0], ast.For):
            chain.append(chain[-1].body[0])
            inner.add(id(chain[-1]))
        out.append([ast.unparse(loop.target) for loop in chain])
    return out


def test_a_blocked_array_tiles_its_loop() -> None:
    blocked = layout([Block("A", "i1", "4", ("o", "f"))], ["N", "M"])
    count: list[int] = []

    def transform(tree: ast.Module) -> None:
        for array in ("A", "B"):
            relayout_array(tree, array, blocked)
        count.append(canonicalize_schedule(tree))

    function = rewritten(scale, transform)
    assert count == [3]  # the function's loop and the two conversions
    assert "laid_A[i, j_o, j]" in function.source and "%" not in function.source
    a = np.random.default_rng(0).random((5, 10))
    b = np.zeros((5, 10))
    function.function(a, b, N=5, M=10)
    np.testing.assert_allclose(b, 2 * a)


def test_a_permuted_array_puts_its_unit_stride_loop_innermost() -> None:
    def transform(tree: ast.Module) -> None:
        for array in ("A", "B"):
            relayout_array(tree, array, layout([Permute("A", ("i1", "i0"))], ["N", "M"]))
        canonicalize_schedule(tree)

    function = rewritten(scale, transform)
    assert ["j", "i"] in nesting(function.source)
    a = np.random.default_rng(1).random((5, 10))
    b = np.zeros((5, 10))
    function.function(a, b, N=5, M=10)
    np.testing.assert_allclose(b, 2 * a)


def test_a_tiled_loop_merges_over_flat_arrays_and_keeps_its_tiles_over_blocked_ones() -> None:
    a = np.random.default_rng(2).random(12)
    flat = rewritten(tiled, canonicalize_schedule)
    assert nesting(flat.source) == [["ji"]] and "B[ji] = 2.0 * A[ji]" in flat.source

    def transform(tree: ast.Module) -> None:
        relayout_array(tree, "A", layout([Block("A", "i0", "4", ("o", "f"))], ["4*K"]))
        canonicalize_schedule(tree)

    blocked = rewritten(tiled, transform)
    assert "laid_A[jo, ji]" in blocked.source
    for function in (flat, blocked):
        b = np.zeros(12)
        function.function(a, b, K=3)
        np.testing.assert_allclose(b, 2 * a)


def test_a_loop_not_starting_at_zero_keeps_its_blocked_accesses() -> None:
    """Only a loop from 0 by 1 tiles into whole blocks; one from 1 is left as it is (and does not stall the pass)."""

    def transform(tree: ast.Module) -> None:
        relayout_array(tree, "A", layout([Block("A", "i0", "4", ("o", "f"))], ["N"]))
        canonicalize_schedule(tree)

    function = rewritten(interior, transform)
    assert "laid_A[i // 4, i % 4]" in function.source
    a = np.random.default_rng(3).random(12)
    b = np.zeros(12)
    function.function(a, b, N=12)
    np.testing.assert_allclose(b[1:-1], 2 * a[1:-1])


def test_a_nest_carrying_a_reduction_keeps_its_order() -> None:
    """Summing into one cell orders the floating-point additions: the nest is not reordered."""

    def transform(tree: ast.Module) -> None:
        relayout_array(tree, "A", layout([Permute("A", ("i1", "i0"))], ["N", "M"]))
        canonicalize_schedule(tree)

    function = rewritten(accumulate, transform)
    assert ["i", "j"] in nesting(function.source)
    a = np.random.default_rng(4).random((3, 5))
    s = np.zeros(1)
    function.function(a, s, N=3, M=5)
    np.testing.assert_allclose(s[0], a.sum())


def tiled_until(A: np.ndarray, B: np.ndarray, K: int) -> None:  # noqa: N803
    for jo in range(K):
        for ji in range(4):
            if A[4 * jo + ji] < 0.0:
                break
            B[4 * jo + ji] = A[4 * jo + ji]


def test_a_tile_that_breaks_is_not_merged() -> None:
    """A ``break`` leaves its tile only; merged into one loop it would leave every tile after it."""
    function = rewritten(tiled_until, canonicalize_schedule)
    assert nesting(function.source) == [["jo", "ji"]]
    a = np.array([1.0, -1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    b = np.zeros(8)
    function.function(a, b, K=2)
    np.testing.assert_allclose(b, [1.0, 0.0, 0.0, 0.0, 4.0, 5.0, 6.0, 7.0])


def skewed(A: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    for i in range(1, N):
        for j in range(M - 1):
            A[i][j] = A[i - 1][j + 1] + 1.0


def test_a_nest_storing_through_chained_subscripts_keeps_its_order() -> None:
    """``A[i][j] = A[i - 1][j + 1]`` carries a (1, -1) dependence: interchanging the loops reads cells the
    original order had not written yet."""
    function = rewritten(skewed, canonicalize_schedule)
    assert ["i", "j"] in nesting(function.source)
    a = np.arange(30.0).reshape(5, 6)
    want = a.copy()
    skewed(want, 5, 6)
    function.function(a, N=5, M=6)
    np.testing.assert_allclose(a, want)


def blocked_until(A: np.ndarray, out: np.ndarray, N: int) -> None:  # noqa: N803
    for j in range(N):
        if A[j // 4, j % 4] < 0:
            break
        out[0] += A[j // 4, j % 4]


def test_a_blocked_loop_that_breaks_is_not_tiled() -> None:
    """Tiled, the ``break`` would leave one block only and the sum would go on with the next block."""
    function = rewritten(blocked_until, canonicalize_schedule)
    assert "j_o" not in function.source
    a = np.array([[1.0, 2.0, -1.0, 3.0], [4.0, 5.0, 6.0, 7.0]])
    out = np.zeros(1)
    function.function(a, out, N=8)
    np.testing.assert_allclose(out, [3.0])


def shrinking(A: np.ndarray, out: np.ndarray, N: int) -> None:  # noqa: N803
    n = N
    for j in range(n):
        out[0] += A[j // 4, j % 4]
        n = 0


def test_a_blocked_loop_that_rebinds_its_bound_is_not_tiled() -> None:
    """``range(n)`` reads ``n`` once; a tile would read it again per block and stop after the first."""
    function = rewritten(shrinking, canonicalize_schedule)
    assert "j_o" not in function.source
    a = np.arange(8.0).reshape(2, 4)
    out = np.zeros(1)
    function.function(a, out, N=8)
    np.testing.assert_allclose(out, [28.0])


def last_index(A: np.ndarray, B: np.ndarray, N: int) -> None:  # noqa: N803
    for i in range(N):
        B[i // 4] += A[i]
    B[0] = i  # pyright: ignore[reportPossiblyUnboundVariable]  # loop variable outlives the loop


def test_a_loop_whose_variable_is_read_after_it_is_not_tiled() -> None:
    """Tiled, ``i`` would end as the offset in the last block, not as ``N - 1``."""
    function = rewritten(last_index, canonicalize_schedule)
    a = np.ones(7)
    b = np.zeros(2)
    function.function(a, b, N=7)
    np.testing.assert_allclose(b, [6.0, 3.0])


def first_half(A: np.ndarray, out: np.ndarray, N: int) -> None:  # noqa: N803
    for j in range(N >> 1):
        out[0] += A[j // 4, j % 4]


def beside_its_block_name(A: np.ndarray, out: np.ndarray, N: int, j_o: int = 100) -> None:  # noqa: N803
    for j in range(N):
        out[0] += A[j // 4, j % 4] + j_o


def reusing_its_variable(A: np.ndarray, out: np.ndarray, N: int) -> None:  # noqa: N803
    for j in range(N):
        out[0] += A[j // 4, j % 4] * sum(j for j in range(3))


@pytest.mark.parametrize("function", [first_half, reusing_its_variable, beside_its_block_name])
def test_a_tiled_loop_runs_the_iterations_of_the_original(function: Any) -> None:
    """Reproducer (never remove): ``N >> 1`` was pasted without parentheses, which left no block to run, and the
    variable of a comprehension was read as the tiled loop's, and a parameter ``j_o`` was overwritten."""
    a, want, out = np.arange(16.0).reshape(4, 4), np.zeros(1), np.zeros(1)
    function(a, want, 16)
    rewritten(function, canonicalize_schedule).function(a, out, 16)
    np.testing.assert_array_equal(out, want)


if __name__ == "__main__":
    test_a_blocked_array_tiles_its_loop()
    test_a_permuted_array_puts_its_unit_stride_loop_innermost()
    test_a_tiled_loop_merges_over_flat_arrays_and_keeps_its_tiles_over_blocked_ones()
    test_a_loop_not_starting_at_zero_keeps_its_blocked_accesses()
    test_a_nest_carrying_a_reduction_keeps_its_order()
    test_a_tile_that_breaks_is_not_merged()
    test_a_nest_storing_through_chained_subscripts_keeps_its_order()
    test_a_blocked_loop_that_breaks_is_not_tiled()
    test_a_blocked_loop_that_rebinds_its_bound_is_not_tiled()
    test_a_loop_whose_variable_is_read_after_it_is_not_tiled()
