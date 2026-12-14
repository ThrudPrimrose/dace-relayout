# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``keep_layout`` (a nested SDFG or library node keeps the original layout inside) and ``resident`` (an
argument the caller holds laid out) of a request on an SDFG."""

import dace
import numpy as np
import pytest
from dace.libraries.linalg.nodes.transpose import Transpose

from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.sdfg.common import LayoutError
from relayout.requests import parse_requests
from tests.test_sdfg_relayout_array import library_sdfg

N, M = (dace.symbol(s) for s in "NM")

PERMUTE_A = {"action": "permute", "array": "A", "order": ["i1", "i0"]}


@dace.program
def inner(A: dace.float64[N, M]) -> None:
    for i, j in dace.map[0:N, 0:M]:
        A[i, j] = A[i, j] * 3.0 + i


def outer(name: str) -> dace.SDFG:
    """``A += j``, then ``inner(A)`` as a nested SDFG on the whole array, then ``B = A - 1``."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_symbol("M", dace.int32)
    for array in "AB":
        sdfg.add_array(array, [N, M], dace.float64)
    first = sdfg.add_state()
    first.add_mapped_tasklet(
        "plus_j",
        {"i": "0:N", "j": "0:M"},
        {"x": dace.Memlet("A[i, j]")},
        "y = x + j",
        {"y": dace.Memlet("A[i, j]")},
        external_edges=True,
    )
    call = sdfg.add_state_after(first)
    body = inner.to_sdfg(simplify=True)
    node = call.add_nested_sdfg(body, {"A"}, {"A"}, symbol_mapping={"N": "N", "M": "M"})
    call.add_edge(call.add_read("A"), None, node, "A", dace.Memlet("A[0:N, 0:M]"))
    call.add_edge(node, "A", call.add_write("A"), None, dace.Memlet("A[0:N, 0:M]"))
    last = sdfg.add_state_after(call)
    last.add_mapped_tasklet(
        "minus_one",
        {"i": "0:N", "j": "0:M"},
        {"x": dace.Memlet("A[i, j]")},
        "y = x - 1.0",
        {"y": dace.Memlet("B[i, j]")},
        external_edges=True,
    )
    return sdfg


def run_outer(request: dict[str, object], name: str) -> tuple[dace.SDFG, np.ndarray, np.ndarray]:
    sdfg = outer(name)
    apply_requests(sdfg, parse_requests(request))
    sdfg.validate()
    a = np.random.default_rng(0).standard_normal((6, 12))
    b = np.zeros((6, 12))
    sdfg(A=a, B=b, N=6, M=12)
    return sdfg, a, b


def test_nested_sdfg_in_keep_layout_keeps_its_descriptor() -> None:
    expected = np.random.default_rng(0).standard_normal((6, 12))
    expected = (expected + np.arange(12)) * 3.0 + np.arange(6)[:, None]
    sdfg, a, b = run_outer({"operations": [PERMUTE_A], "keep_layout": [inner.name]}, "keep_nested")
    np.testing.assert_allclose(a, expected)
    np.testing.assert_allclose(b, expected - 1.0)
    (nested,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    assert [str(s) for s in nested.sdfg.arrays["A"].shape] == ["N", "M"]
    assert [str(s) for s in sdfg.arrays["laid_A"].shape] == ["M", "N"]


def test_nested_sdfg_without_keep_layout_is_laid_out() -> None:
    sdfg, _, _ = run_outer({"operations": [PERMUTE_A]}, "keep_nested_off")
    (nested,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    assert [str(s) for s in nested.sdfg.arrays["A"].shape] == ["M", "N"]


def opaque() -> dace.SDFG:
    node = Transpose("opaque_call", dace.float64)
    return library_sdfg("keep_opaque", node, {"_inp": ("A", (4, 3)), "_out": ("C", (3, 4))})


def test_library_node_in_keep_layout_works_on_the_original_layout() -> None:
    sdfg = opaque()
    apply_requests(sdfg, parse_requests({"operations": [PERMUTE_A], "keep_layout": ["opaque_call"]}))
    sdfg.validate()
    a = np.random.default_rng(1).standard_normal((4, 3))
    c = np.zeros((3, 4))
    sdfg(A=a.copy(), C=c)
    np.testing.assert_allclose(c, a.T)


def test_library_node_without_rule_refuses_the_layout_by_name() -> None:
    with pytest.raises(LayoutError, match="opaque_call"):
        apply_requests(opaque(), parse_requests({"operations": [PERMUTE_A]}))


def test_resident_argument_is_laid_out_in_place() -> None:
    request = {
        "operations": [PERMUTE_A, {**PERMUTE_A, "array": "B"}],
        "resident": ["B"],
    }
    sdfg = outer("resident_b")
    apply_requests(sdfg, parse_requests(request))
    sdfg.validate()
    assert [str(s) for s in sdfg.arrays["B"].shape] == ["M", "N"] and not sdfg.arrays["B"].transient
    assert "laid_B" not in sdfg.arrays
    assert "laid_A" in sdfg.arrays


def test_unknown_resident_is_refused() -> None:
    with pytest.raises(LayoutError, match="Z"):
        apply_requests(outer("refused"), parse_requests({"operations": [PERMUTE_A], "resident": ["Z"]}))


def test_unlaid_resident_is_refused() -> None:
    with pytest.raises(LayoutError, match="B"):
        apply_requests(outer("refused"), parse_requests({"operations": [PERMUTE_A], "resident": ["B"]}))


def test_unknown_keep_layout_is_refused() -> None:
    with pytest.raises(LayoutError, match="nope"):
        apply_requests(outer("refused"), parse_requests({"operations": [PERMUTE_A], "keep_layout": ["nope"]}))


def test_cast_with_keep_layout_is_refused() -> None:
    """The cast callback rewrites every access, the kept node's included, so the pair is refused."""
    cast = {"action": "cast", "array": "A", "to": "fp32"}
    request = parse_requests({"operations": [cast, PERMUTE_A], "keep_layout": [inner.name]})
    with pytest.raises(LayoutError, match="cast"):
        apply_requests(outer("refused"), request, cast=lambda sdfg, name, to, convert: name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
