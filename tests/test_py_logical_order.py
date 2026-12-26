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
from relayout.passes.py.apply_requests import apply_requests
from relayout.passes.py.common import Array, LayoutError
from relayout.passes.py.relayout_array import relayout_array
from relayout.requests import parse_requests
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


def address(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    return A.ctypes.data


@pytest.mark.parametrize(
    ("function", "match"),
    [
        (written_later, "flattened 'A'"),
        (stale, "flattened 'A'"),
        (address, "A.ctypes is the address of the cells of 'A'"),
    ],
)
def test_what_a_layout_cannot_give_back_is_refused(function: Any, match: str) -> None:
    """Reproducer (never remove): the write to the flattened name was lost, and the name missed the array's."""
    with pytest.raises(LayoutError, match=match):
        lay_out(function, "permute")


def strides(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    return A.strides, A[0].flags.c_contiguous


def aliases(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    T = A
    T += 10
    np.add(T, 1, T)
    T.ravel()[1] = 99.0
    for row in B:
        row *= 2
    B *= 3


def rows(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    for _, row in enumerate(A):
        row.reshape(-1)[1] = 77.0
    for row, k in zip(B, range(2), strict=False):
        row.reshape(-1)[k] = 78.0


def other_views(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    top, _ = np.split(A, [1])
    top[0, 0] = 50.0
    part = np.real(B)
    part[0, 1] = 50.0


def containers(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    held = {"a": A}
    made: dict[str, np.ndarray] = {}
    made["b"] = B * 2.0
    chosen = None or A
    return held["a"].ravel("K").tolist(), sent(made["b"]), chosen.ravel("K").tolist()


def one_cell(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    x = A.ravel()[1]
    A[0, 0] = x + 1.0


def swapped(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    for t in range(3):
        old, new = (A, B) if t % 2 == 0 else (B, A)
        new[1:-1] = 0.5 * (old[2:] + old[:-2])


def shift(X: np.ndarray) -> float:  # noqa: N803
    """Writes its argument through a flattened view of it."""
    flat = X.reshape(-1)
    flat[1:] = flat[:-1].copy()
    return float(flat[-1])


def called(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    shift(A)
    last = shift(B[1])
    A[0, 0, 0] = last
    rounds = 0
    while shift(B) > 110.0 and rounds < 99:
        rounds += 1
        if shift(A) > 0.0:
            B[0, 0] = shift(A)
    return shift(A)


def copied(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    C = np.copy(A)
    C.reshape(-1)[1] = 100.0
    return sent(C)


def sorted_rows(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    for row in sorted(B[1], key=lambda r: -r[0]):
        row[0] = 0.0


def unpacked(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    for i in range(L):
        v, w, x, y, z = A[i, 1]
        r = v * w + x * y + z
        A[i, 1, 0] = r


@pytest.mark.parametrize("case", LAYOUTS)
@pytest.mark.parametrize(
    "function",
    [
        strides, aliases, rows, other_views, containers, one_cell, swapped, called, copied, sorted_rows, unpacked,
    ],
    ids=lambda f: f.__name__,
)  # fmt: skip
def test_a_use_the_pass_does_not_know_works_on_a_row_major_copy(function: Any, case: str) -> None:
    """Reproducer (never remove): each use not listed as one that shows the order kept the Fortran-ordered view, or
    lost its writes to a copy."""
    test_a_function_sees_the_order_and_the_writes_of_the_original(function, case)


def itself(X: np.ndarray) -> np.ndarray:  # noqa: N803
    return X


def returned_view(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    T = itself(A)
    T[0, 0, 0] = 5.0


def test_a_function_that_hands_the_array_on_raises() -> None:
    """Reproducer (never remove): the write to the returned array was lost. What a function returns shows at run time
    only, and refusing every one that is written later would refuse ``x = norm(A)``."""
    a, b = np.zeros((3, 4, 5)), np.zeros((3, 4, 5))
    with pytest.raises(ValueError, match="keeps a reference to 'A'"):
        lay_out(returned_view, "permute").function(a, b, 3, 4, 5)


def in_place(A: np.ndarray, B: np.ndarray, L: int, N: int, M: int) -> Any:  # noqa: N803
    total = np.zeros((L, N, M))
    total += A
    A *= 2.0
    B += total


@pytest.mark.parametrize(
    "action", [{"action": "permute", "order": ["i2", "i0", "i1"]}, {"action": "cast", "to": "fp32"}]
)
def test_an_augmented_assignment_of_a_requested_array_is_no_rebinding(action: dict[str, Any]) -> None:
    """Reproducer (never remove): it was refused."""
    names = {"A": ("L", "N", "M"), "B": ("L", "N", "M"), "total": ("L", "N", "M")}
    request = parse_requests({"operations": [{**action, "array": name} for name in names]})
    arrays = {name: Array(shape, "float64") for name, shape in names.items()}
    function = rewritten(in_place, lambda tree: apply_requests(tree, request, arrays)).function
    a, b = np.arange(60.0).reshape(3, 4, 5), np.ones((3, 4, 5))
    function(a, b, 3, 4, 5)
    np.testing.assert_array_equal(a, 2 * np.arange(60.0).reshape(3, 4, 5))
    np.testing.assert_array_equal(b, 1 + np.arange(60.0).reshape(3, 4, 5))
