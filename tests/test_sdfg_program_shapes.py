# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Layouts on the program shapes DaCe's frontend makes: memlet copies, strided slices, views, nested SDFGs,
conditions and early returns. The rewritten program computes what the original computes, bit for bit."""

import copy
from typing import Any

import dace
import numpy as np
import pytest

from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.requests import parse_requests
from tests.conftest import variant


def permute(name: str) -> dict[str, object]:
    return {"action": "permute", "array": name, "order": ["i1", "i0"]}


def data() -> dict[str, np.ndarray]:
    a = np.arange(36.0).reshape(6, 6) + 1.0
    return {"A": a, "B": -a}


def same(
    sdfg: dace.SDFG,
    operations: list[dict[str, object]],
    arrays: dict[str, np.ndarray],
    **symbols: Any,  # noqa: ANN401  # the program's symbols
) -> None:
    """``sdfg`` and ``sdfg`` under ``operations`` leave the same bits in ``arrays``."""
    changed = copy.deepcopy(sdfg)
    variant(sdfg, "ref")
    variant(changed, "laid")
    apply_requests(changed, parse_requests({"operations": operations}))
    expected = {name: value.copy() for name, value in arrays.items()}
    got = {name: value.copy() for name, value in arrays.items()}
    sdfg(**expected, **symbols)
    changed(**got, **symbols)
    for name, value in expected.items():
        np.testing.assert_array_equal(got[name], value, err_msg=name)


@pytest.mark.parametrize("named", ["A", "B"])
@pytest.mark.parametrize("part", ["0:6, 0:6", "1:4, 2:5"])
@pytest.mark.parametrize("laid", ["A", "B"])
def test_memlet_copy_between_two_layouts(laid: str, part: str, named: str) -> None:
    # Reproducer (never remove): a copy memlet between access nodes kept its positional other side, so B got
    # the laid-out cells of A.
    sdfg = dace.SDFG(f"memlet_copy_{laid}_{named}_{part[0]}")
    for name in "AB":
        sdfg.add_array(name, [6, 6], dace.float64)
    state = sdfg.add_state()
    state.add_nedge(state.add_read("A"), state.add_write("B"), dace.Memlet(f"{named}[{part}]"))
    same(sdfg, [permute(laid)], data())


@dace.program
def strided_slice(A: dace.float64[6, 6], B: dace.float64[6, 6]) -> None:
    B[0:3, :] = A[0:6:2, :]


@pytest.mark.parametrize("simplify", [True, False])
def test_view_of_a_strided_slice(simplify: bool) -> None:
    # Reproducer (never remove): the view of A[0:6:2] lost the step and read rows 0, 1, 2.
    sdfg = strided_slice.to_sdfg(simplify=simplify)
    variant(sdfg, f"{simplify}")
    same(sdfg, [permute("A")], data())


@dace.program
def two_views(A: dace.float64[6, 6], B: dace.float64[6, 6]) -> None:
    v = A[2]
    w = A[:, 3]
    for i in dace.map[0:6]:
        B[0, i] = v[i] + w[i]


@pytest.mark.parametrize("simplify", [True, False])
def test_views_of_views_in_a_map(simplify: bool) -> None:
    # Reproducer (never remove): a view of a view kept the old strides, and simplified views of one map entry
    # could not be copied apart.
    sdfg = two_views.to_sdfg(simplify=simplify)
    variant(sdfg, f"{simplify}")
    same(sdfg, [permute("A")], data())


@dace.program
def mirrored_rows(A: dace.float64[6, 6], B: dace.float64[6, 6]) -> None:
    for i in dace.map[0:6:2]:
        for j in dace.map[0:6]:
            B[i, j] = A[5 - i, j]


@pytest.mark.parametrize("operations", [[permute("A")], [permute("B")]])
def test_nested_sdfg_in_a_nested_sdfg(operations: list[dict[str, object]]) -> None:
    # Reproducer (never remove): only the first level of nested SDFGs was rewritten.
    sdfg = mirrored_rows.to_sdfg(simplify=False)
    variant(sdfg, f"{operations[0]['array']}")
    same(sdfg, operations, data())


@dace.program
def branch_on_element(A: dace.float64[6, 6], B: dace.float64[6, 6]) -> None:
    if A[1, 2] > 8:
        B[0, 0] = 1


def test_argument_read_only_by_a_condition() -> None:
    # Reproducer (never remove): the laid-out copy of A was never filled.
    sdfg = branch_on_element.to_sdfg(simplify=True)
    same(sdfg, [permute("A")], data())


@dace.program
def leave_early(A: dace.float64[6, 6], B: dace.float64[6, 6], k: dace.int64) -> None:
    for i in range(6):
        if i == k:
            return
        for j in range(6):
            A[i, j] = 2 * A[i, j]
            B[i, j] = B[i, j] + A[i, j]


@pytest.mark.parametrize("operations", [[permute("A")], [{"action": "zip", "arrays": ["A", "B"], "into": "W"}]])
def test_early_return_converts_back(operations: list[dict[str, object]]) -> None:
    # Reproducer (never remove): a return left the arguments as they came in.
    sdfg = leave_early.to_sdfg(simplify=True)
    variant(sdfg, f"{operations[0]['action']}")
    same(sdfg, operations, data(), k=2)


@dace.program
def copy_slices(A: dace.float64[6, 6], B: dace.float64[6, 6]) -> None:
    B[1:4, :] = A[2:5, :]
    A[0, :] = B[:, 1]


@pytest.mark.parametrize("simplify", [True, False])
def test_slices_of_zipped_arrays(simplify: bool) -> None:
    # Reproducer (never remove): zipping the second field moved the view side of the first field's view edge.
    sdfg = copy_slices.to_sdfg(simplify=simplify)
    variant(sdfg, f"{simplify}")
    same(sdfg, [{"action": "zip", "arrays": ["A", "B"], "into": "W"}], data())


@dace.program
def copy_lanes(W: dace.float64[6, 6, 2], B: dace.float64[6, 6]) -> None:
    B[:, :] = W[:, :, 1]
    W[2:4, :, 0] = B[0:2, :]


@pytest.mark.parametrize("simplify", [True, False])
def test_slices_of_an_unzipped_array(simplify: bool) -> None:
    # Reproducer (never remove): a view of one part kept the strides of the whole array, and a memlet copy lost
    # its other side.
    sdfg = copy_lanes.to_sdfg(simplify=simplify)
    variant(sdfg, f"{simplify}")
    arrays = {"W": np.arange(72.0).reshape(6, 6, 2), "B": np.zeros((6, 6))}
    same(sdfg, [{"action": "unzip", "array": "W", "into": ["W0", "W1"], "dim": 2}], arrays)


@dace.program
def split_slices(Z: dace.complex128[6, 6], Y: dace.complex128[6, 6]) -> None:
    for i in dace.map[0:6:2]:
        for j in dace.map[0:6]:
            Y[i, j] = Z[5 - i, j]


def test_layout_of_a_part_read_into_a_scalar_in_nested_maps() -> None:
    # The copy of a part out of two map scopes is rewritten while both scopes stay whole.
    sdfg = split_slices.to_sdfg(simplify=True)
    z = np.arange(36.0).reshape(6, 6) * (1 + 2j)
    same(sdfg, [{"action": "unzip_complex"}, permute("Z_re")], {"Z": z, "Y": np.zeros_like(z)})


@pytest.mark.parametrize("chained", [False, True])
def test_a_view_edge_named_after_the_view(chained: bool) -> None:
    """Reproducer (never remove): the view kept the strides of the original layout."""
    sdfg = dace.SDFG(f"named_after_view_{chained}")
    sdfg.add_array("A", [6, 6], dace.float64)
    sdfg.add_array("B", [6], dace.float64)
    sdfg.add_view("W", [6], dace.float64)
    state = sdfg.add_state()
    source = state.add_read("A")
    if chained:
        sdfg.add_view("V", [6, 6], dace.float64)
        whole = state.add_access("V")
        whole.add_in_connector("views")
        state.add_edge(source, None, whole, "views", dace.Memlet("A[0:6, 0:6]"))
        source = whole
    row = state.add_access("W")
    row.add_in_connector("views")
    state.add_edge(source, None, row, "views", dace.Memlet(data="W", subset="0:6", other_subset="1, 0:6"))
    state.add_mapped_tasklet(
        "copy",
        {"j": "0:6"},
        {"x": dace.Memlet("W[j]")},
        "y = x",
        {"y": dace.Memlet("B[j]")},
        input_nodes={"W": row},
        external_edges=True,
    )
    same(sdfg, [permute("A")], {"A": data()["A"], "B": np.zeros(6)})


N, M = (dace.symbol(s) for s in "NM")


@dace.program
def twice_plus_one(X: dace.float64[2, M]) -> None:
    for i in dace.map[0:2]:
        for j in dace.map[0:M]:
            X[i, j] = X[i, j] * 2 + 1


@dace.program
def passes_a_slice(A: dace.float64[N, M]) -> None:
    twice_plus_one(A[2:4, :])


def test_a_slice_passed_to_a_nested_sdfg_without_the_outer_symbols() -> None:
    """Reproducer (never remove): the nested array's strides named ``N``, no symbol of the nested SDFG."""
    same(passes_a_slice.to_sdfg(simplify=False), [permute("A")], {"A": np.arange(24.0).reshape(4, 6)}, N=4, M=6)


def test_a_transient_copied_by_a_memlet_named_after_the_other_side() -> None:
    """Reproducer (never remove): the copy placed its missing side on the laid-out shape and was refused."""
    sdfg = dace.SDFG("copied_transient")
    for name in "AB":
        sdfg.add_array(name, [N, M], dace.float64)
    sdfg.add_transient("T", [N, M], dace.float64)
    state = sdfg.add_state()
    middle = state.add_access("T")
    state.add_nedge(state.add_read("A"), middle, dace.Memlet("A[0:N, 0:M]"))
    state.add_nedge(middle, state.add_write("B"), dace.Memlet("B[0:N, 0:M]"))
    same(sdfg, [permute("T")], {"A": np.arange(24.0).reshape(4, 6), "B": np.zeros((4, 6))}, N=4, M=6)


def test_an_accumulating_copy_out_of_a_zipped_part() -> None:
    """Reproducer (never remove): the reduction moved to the read, and the copy overwrote ``C[2]``."""
    sdfg = dace.SDFG("accumulating_copy")
    for name in "BC":
        sdfg.add_array(name, [8], dace.float64)
    for name in ("x_re", "x_im"):
        sdfg.add_transient(name, [8], dace.float64)
    first = sdfg.add_state()
    first.add_mapped_tasklet(
        "parts",
        {"i": "0:8"},
        {"b": dace.Memlet("B[i]")},
        "r = b * 2\nq = b + 1",
        {"r": dace.Memlet("x_re[i]"), "q": dace.Memlet("x_im[i]")},
        external_edges=True,
    )
    last = sdfg.add_state_after(first)
    memlet = dace.Memlet("x_re[2]", wcr="lambda a, b: a + b", other_subset="2")
    last.add_nedge(last.add_read("x_re"), last.add_write("C"), memlet)
    same(sdfg, [{"action": "zip_complex"}], {"B": np.arange(8.0) + 1, "C": np.arange(8.0) + 1})
