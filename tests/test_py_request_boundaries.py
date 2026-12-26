# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A request's boundary fields on a Python function, the counterpart of tests/test_keep_layout.py and the
``schedule_cleanup`` test of tests/test_schedule_cleanup.py: a ``resident`` argument arrives laid out (and cast)
and is not converted, a ``keep_layout`` function is called with the original array, and ``schedule_cleanup``
tiles the loops after the layout."""

from typing import Any

import numpy as np
import pytest

from relayout.passes.py.apply_requests import apply_requests
from relayout.passes.py.common import Array, LayoutError
from relayout.requests import parse_requests
from tests.conftest import Rewritten, rewritten

SHAPE = ("N", "M")
ARRAYS = {"A": Array(SHAPE, "float64"), "B": Array(SHAPE, "float64")}
TRANSPOSE_A = {"action": "permute", "array": "A", "order": ["i1", "i0"]}
BLOCK_A = {"action": "block", "array": "A", "digit": "i1", "factor": 4, "into": ["o", "f"]}


def scale(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    for i in range(N):
        for j in range(M):
            B[i, j] = A[i, j] * 2.0


def double(X: np.ndarray) -> None:  # noqa: N803
    """Reads and writes its argument as a row-major numpy array."""
    X[:, 1:] += X[:, :-1]


def with_helper(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    for i in range(N):
        for j in range(M):
            A[i, j] = A[i, j] + 1.0
    double(A)
    for i in range(N):
        for j in range(M):
            B[i, j] = A[i, j]


def total(X: np.ndarray) -> float:  # noqa: N803
    return float(X.sum())


def helper_in_a_test(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    if total(A) > 0.0:
        B[0, 0] = A[0, 0]


def rewrite(function: Any, request: dict[str, Any]) -> Rewritten:
    return rewritten(function, lambda tree: apply_requests(tree, parse_requests(request), ARRAYS))


def test_a_resident_argument_is_passed_laid_out_and_not_converted() -> None:
    function = rewrite(scale, {"operations": [TRANSPOSE_A], "resident": ["A"]})
    assert "laid_A" not in function.source and "A[j, i]" in function.source
    a = np.random.default_rng(0).random((3, 5))
    b = np.zeros((3, 5))
    function.function(np.ascontiguousarray(a.T), b, N=3, M=5)
    np.testing.assert_allclose(b, 2 * a)


def test_a_resident_argument_is_passed_cast_too() -> None:
    cast = {"action": "cast", "array": "A", "to": "fp32"}
    function = rewrite(scale, {"operations": [cast, TRANSPOSE_A], "resident": ["A"]})
    assert "float32" not in function.source
    a = np.random.default_rng(1).random((3, 5)).astype(np.float32)
    b = np.zeros((3, 5))
    function.function(np.ascontiguousarray(a.T), b, N=3, M=5)
    np.testing.assert_allclose(b, 2 * a.astype(np.float64))


@pytest.mark.parametrize(
    "request_json",
    [
        {"operations": [{"action": "cast", "array": "A", "to": "fp32"}], "resident": ["A"]},
        {"operations": [TRANSPOSE_A], "resident": ["B"]},
    ],
    ids=["not-laid-out", "not-requested"],
)
def test_a_resident_name_must_be_a_laid_out_argument(request_json: dict[str, Any]) -> None:
    with pytest.raises(LayoutError, match="resident"):
        rewrite(scale, request_json)


def test_a_keep_layout_call_takes_the_original_array_and_its_writes_come_back() -> None:
    a = np.random.default_rng(2).random((3, 10))
    expected_a = a + 1.0
    double(expected_a)
    with pytest.raises(LayoutError):  # a blocked ragged dimension has no numpy view to pass
        rewrite(with_helper, {"operations": [BLOCK_A]})
    function = rewrite(with_helper, {"operations": [BLOCK_A], "keep_layout": ["double"]})
    assert "double(kept_A0)" in function.source
    b = np.zeros((3, 10))
    function.function(a, b, N=3, M=10)
    np.testing.assert_allclose(b, expected_a)
    np.testing.assert_allclose(a, expected_a)


def test_a_keep_layout_call_keeps_the_original_element_type() -> None:
    cast = {"action": "cast", "array": "A", "to": "fp32"}
    function = rewrite(with_helper, {"operations": [cast, BLOCK_A], "keep_layout": ["double"]})
    assert "kept_A0 = np.empty((N, M), dtype=np.float64)" in function.source


@pytest.mark.parametrize(
    ("function", "keep", "match"),
    [(scale, "double", "called nowhere"), (helper_in_a_test, "total", "sits in a if")],
    ids=["absent", "in-a-test"],
)
def test_a_keep_layout_name_must_be_called_in_a_statement_of_its_own(function: Any, keep: str, match: str) -> None:
    with pytest.raises(LayoutError, match=match):
        rewrite(function, {"operations": [BLOCK_A], "keep_layout": [keep]})


def test_the_schedule_cleanup_option_tiles_after_the_layout() -> None:
    plain = rewrite(scale, {"operations": [BLOCK_A]})
    cleaned = rewrite(scale, {"operations": [BLOCK_A], "schedule_cleanup": True})
    assert "%" in plain.source and "%" not in cleaned.source
    a = np.random.default_rng(3).random((3, 10))
    b = np.zeros((3, 10))
    cleaned.function(a, b, N=3, M=10)
    np.testing.assert_allclose(b, 2 * a)


def first_then_last(X: np.ndarray, Y: np.ndarray) -> float:  # noqa: N803
    X[0, 0] = 100.0
    return float(Y[0, 0])


def twice(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    B[0, 0] = first_then_last(A, A)


def two_calls(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    B[0, 0] = first_then_last(A, A) + total(A)


def beside_a_use(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    B[0, 0] = first_then_last(A, A) + A[0, 0]


# Reproducer: each argument of a keep_layout call got a copy of its own, so f(A, A) no longer aliased (0.6.0 review)
@pytest.mark.parametrize("function", [twice, two_calls])
def test_the_keep_layout_calls_of_a_statement_share_one_copy_of_an_array(function: Any) -> None:
    keep = ["first_then_last", "total"] if function is two_calls else ["first_then_last"]
    changed = rewrite(function, {"operations": [TRANSPOSE_A], "keep_layout": keep})
    wanted, given = (np.arange(12.0).reshape(3, 4) for _ in range(2))
    reference, result = np.zeros((3, 4)), np.zeros((3, 4))

    function(wanted, reference, 3, 4)
    changed.function(given, result, 3, 4)

    np.testing.assert_array_equal(result, reference)
    np.testing.assert_array_equal(given, wanted)


# Reproducer: the use beside the call read the array before the callee's writes came back (0.6.0 review)
def test_an_array_used_beside_its_keep_layout_call_is_refused() -> None:
    with pytest.raises(LayoutError, match="also occur beside the keep_layout call first_then_last"):
        rewrite(beside_a_use, {"operations": [TRANSPOSE_A], "keep_layout": ["first_then_last"]})


if __name__ == "__main__":
    test_a_resident_argument_is_passed_laid_out_and_not_converted()
    test_a_resident_argument_is_passed_cast_too()
    test_a_keep_layout_call_takes_the_original_array_and_its_writes_come_back()
    test_a_keep_layout_call_keeps_the_original_element_type()
    test_the_schedule_cleanup_option_tiles_after_the_layout()


def takes_a_row(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    double(A[1:2])


def takes_a_reshape(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    double(A.reshape(N, M))


@pytest.mark.parametrize("function", [takes_a_row, takes_a_reshape])
def test_a_keep_layout_call_on_a_part_of_an_array_is_refused(function: Any) -> None:  # noqa: ANN401
    # Reproducer (never remove): the call got the laid-out view, and writes through a reshape of it were lost.
    with pytest.raises(LayoutError, match="pass the whole array"):
        rewrite(function, {"operations": [TRANSPOSE_A], "keep_layout": ["double"]})


def stored_in_a_dict(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    held = {"a": A}
    held["a"][0, 1] = 100.0


def test_a_write_through_an_array_held_in_a_dict_comes_back() -> None:
    # Reproducer (never remove): the argument was not converted back.
    function = rewrite(stored_in_a_dict, {"operations": [TRANSPOSE_A]})
    a = np.zeros((3, 5))
    function.function(a, np.zeros((3, 5)), N=3, M=5)
    assert a[0, 1] == 100.0


def local_view(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:  # noqa: N803
    T = A.T
    A[0, 1] = 100.0
    B[:] = T.T


@pytest.mark.parametrize(
    "operation",
    [
        {"action": "permute", "array": "T", "order": ["i1", "i0"]},
        {"action": "cast", "array": "T", "to": "fp32"},
        {"action": "unzip", "array": "T", "into": ["U", "V", "W"], "dim": 1},
    ],
)
def test_a_local_that_views_another_array_keeps_its_storage(operation: dict[str, Any]) -> None:
    # Reproducer (never remove): the view became a copy, which missed the later write to the array.
    arrays = {**ARRAYS, "T": Array(("5", "3"), "float64")}
    with pytest.raises(LayoutError, match="may share its cells"):
        rewritten(local_view, lambda tree: apply_requests(tree, parse_requests({"operations": [operation]}), arrays))
