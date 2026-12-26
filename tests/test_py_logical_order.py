# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a function sees of a laid-out array beyond its cells: the memory order of results computed from it, and
writes through a flattened array."""

import ast
from typing import Any

import numpy as np
import pytest

from relayout.layout import IndexMap
from relayout.ops import ArraySpec, Operation, Pad, Permute, run
from relayout.passes.py.common import LayoutError
from relayout.passes.py.relayout_array import relayout_array
from tests.conftest import rewritten

LAYOUTS: dict[str, list[Operation]] = {
    "permute": [Permute("A", ("i2", "i0", "i1"))],
    "pad": [Pad("A", "i2", "3")],
}


def laid(ops: list[Operation]) -> IndexMap:
    return run(ops, [ArraySpec("A", 3)], (), "ops").layout("A", ["L", "N", "M"])


def lay_out(function: Any, case: str) -> Any:
    def transform(tree: ast.Module) -> None:
        for name in "AB":
            relayout_array(tree, name, laid(LAYOUTS[case]))

    return rewritten(function, transform)


def sent(array: np.ndarray) -> list[float]:
    """The cells as mpi4py sends them: as they lie in memory."""
    return [float(cell) for cell in array.ravel("K")]


def results(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    doubled = A * 2.0
    like = np.zeros_like(A)
    like[:] = B
    flipped = -A.T
    return sent(doubled), sent(like), sent(np.sqrt(A[1:])), sent(flipped), sent(A[:, 1] + 1.0), sent(np.array(A))


def views(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    X = A[1:]
    X[0, 1, 2] = 5.0
    out = B[0]
    for plane in B:
        plane[0, 1] = 3.0
        out = plane * 2.0
    return sent(X + 1.0), sent(out)


def flattened(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    B.reshape(-1)[7] = A[1, 2, 3]
    np.ravel(B)[9] = B[0, 0, 1]
    A.reshape(L, -1)[1] += B[2, 1, 0]
    (lambda x: x.fill(4.0))(A[2].reshape(-1))
    flat = B.ravel()
    return flat @ flat, [float(cell) for cell in A.flat]


@pytest.mark.parametrize("case", LAYOUTS)
@pytest.mark.parametrize("function", [results, views, flattened])
def test_a_function_sees_the_order_and_the_writes_of_the_original(function: Any, case: str) -> None:
    """Reproducer (never remove): a result of a permuted array was Fortran-ordered, which mpi4py sends transposed, and
    a write through ``reshape`` or ``ravel`` went to a copy."""
    outcomes = []
    for run_it in (function, lay_out(function, case).function):
        a, b = np.arange(1.0, 61.0).reshape(3, 4, 5), np.arange(101.0, 161.0).reshape(3, 4, 5)
        outcomes.append((run_it(a, b, 3, 4, 5), a, b))
    assert outcomes[1][0] == outcomes[0][0]
    np.testing.assert_array_equal(outcomes[1][1:], outcomes[0][1:])


def stored(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> None:  # noqa: N803
    B[1:-1] = 0.5 * (A[2:] + A[:-2])
    if np.sum(A * B) > 0:
        B[0] = A[0]


def test_a_result_that_shows_no_order_reads_the_view() -> None:
    assert "ascontiguousarray" not in lay_out(stored, "permute").source


def written_later(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> None:  # noqa: N803
    flat = A.reshape(-1)
    flat[2] = 1.0


def stale(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    flat = A.ravel()
    A[0, 0, 1] = 1.0
    return flat[1]


def strided(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    return A.strides


@pytest.mark.parametrize(
    ("function", "match"),
    [(written_later, "flattened 'A'"), (stale, "flattened 'A'"), (strided, "A.strides shows how the cells of 'A' lie")],
)
def test_what_a_layout_cannot_give_back_is_refused(function: Any, match: str) -> None:
    """Reproducer (never remove): the write to the flattened name was lost, and the name missed the array's."""
    with pytest.raises(LayoutError, match=match):
        lay_out(function, "permute")
