# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unblocking a blocked local of a Python function: its allocation gets back the original extent, whether the
shape is passed by position or by keyword, and whether the blocked extent is written ``(N + 3) // 4`` or
``(N + 4 - 1) // 4`` (the form canonicalize_schedule emits)."""

import ast

import pytest

from relayout.passes.py.unblock_dimensions import recover_extent, unblock_dimensions

KERNEL = """
def f(out, N):
    A = np.zeros({shape})
    for i in range(N):
        A[i // 4, i % 4] = 1.0
    out[0] = A[0, 0]
"""


@pytest.mark.parametrize(
    "shape", ["((N + 3) // 4, 4)", "shape=((N + 3) // 4, 4)", "shape=((N + 4 - 1) // 4, 4)", "(N // 4, 4)"]
)
def test_a_blocked_local_gets_its_original_extent_back(shape: str) -> None:
    tree = ast.parse(KERNEL.format(shape=shape))
    assert unblock_dimensions(tree, {"A": ([True], [4])}) == 2
    allocation = ast.unparse(tree).splitlines()[1].strip()
    assert allocation in ("A = np.zeros((N,))", "A = np.zeros(shape=(N,))")


def test_an_extent_that_is_no_ceiling_division_is_scaled_back() -> None:
    assert recover_extent(ast.parse("M", mode="eval").body, 4) == "(M) * 4"
    assert recover_extent(ast.parse("(N + 2) // 4", mode="eval").body, 4) == "N + 2"
