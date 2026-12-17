# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""fp16 end to end: laid-out fp16 arrays compute what the untouched fp16 program computes (SDFG path), and a
``cast`` to fp16 composes with a layout (Python path). Both compare against numpy's float16 arithmetic."""

from typing import Any

import dace
import numpy as np
import pytest

from relayout.passes.py.apply_requests import apply_requests as apply_py
from relayout.passes.py.common import Array
from relayout.passes.sdfg.apply_requests import apply_requests as apply_sdfg
from relayout.requests import parse_requests
from tests.conftest import rewritten, variant

N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def axpy16(A: dace.float16[N, M], B: dace.float16[N, M]) -> None:
    for i, j in dace.map[0:N, 0:M]:
        B[i, j] = A[i, j] * dace.float16(2.0) + A[i, (j + 1) % M]


def axpy16_reference(a: np.ndarray) -> np.ndarray:
    result: np.ndarray = a * np.float16(2.0) + np.roll(a, -1, axis=1)
    return result


@pytest.mark.parametrize(
    "operations",
    [
        [{"action": "permute", "array": "A", "order": ["i1", "i0"]}],
        [
            {"action": "permute", "array": "A", "order": ["i1", "i0"]},
            {"action": "permute", "array": "B", "order": ["i1", "i0"]},
        ],
        [{"action": "block", "array": "A", "digit": "i1", "factor": "4", "into": ["o", "f"]}],
        # 12 columns in blocks of 5: a ragged last block
        [{"action": "block", "array": "A", "digit": "i1", "factor": "5", "into": ["o", "f"]}],
    ],
    ids=["permute_a", "permute_both", "block_exact", "block_ragged"],
)
def test_laid_out_fp16_arrays_compute_what_the_fp16_program_computes(operations: list[dict[str, Any]]) -> None:
    sdfg = axpy16.to_sdfg(simplify=True)
    variant(sdfg, "fp16_" + "_".join(op["action"] + op["array"] for op in operations))
    apply_sdfg(sdfg, parse_requests({"operations": operations}))
    rng = np.random.default_rng(3)
    a = rng.standard_normal((6, 12)).astype(np.float16)
    b = np.zeros((6, 12), np.float16)
    expected = axpy16_reference(a)
    sdfg(A=a, B=b, N=6, M=12)
    assert b.dtype == np.float16
    np.testing.assert_allclose(b, expected, rtol=2e-3, atol=2e-3)


def scale_shift(A: np.ndarray, B: np.ndarray, N: int, M: int) -> None:
    for i in range(N):
        for j in range(M):
            B[i, j] = A[i, j] * 2.0 + A[i, (j + 1) % M]


def test_a_cast_to_fp16_composes_with_a_layout_on_the_python_path() -> None:
    """A is cast to fp16 (the interface stays fp64) and its fp16 copy is permuted."""
    request = parse_requests(
        {
            "operations": [
                {"action": "cast", "array": "A", "to": "fp16"},
                {"action": "permute", "array": "A", "order": ["i1", "i0"]},
            ]
        }
    )
    arrays = {"A": Array(("N", "M"), "float64"), "B": Array(("N", "M"), "float64")}
    working: dict[str, str] = {}
    function = rewritten(scale_shift, lambda tree: working.update(apply_py(tree, request, arrays)))
    assert working == {"A": "A_float16"}
    assert "A_float16 = np.zeros((M, N), dtype=np.float16)" in function.source
    a = np.random.default_rng(4).standard_normal((3, 8))
    b = np.zeros((3, 8))
    function.function(a, b, N=3, M=8)
    a16 = a.astype(np.float16)  # numpy keeps float16 * float in float16: the kernel computes in fp16
    np.testing.assert_array_equal(b, (a16 * 2.0 + np.roll(a16, -1, axis=1)).astype(np.float64))
