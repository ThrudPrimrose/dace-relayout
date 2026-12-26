# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``keep_layout`` (a nested SDFG or library node keeps the original layout inside) and ``resident`` (an
argument the caller holds laid out) of a request on an SDFG."""

import dace
import numpy as np
import pytest
from dace.libraries.linalg.nodes.transpose import Transpose

from relayout.layout import IndexMap
from relayout.ops import Precision
from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.sdfg.common import LayoutError
from relayout.passes.sdfg.placement import Laid
from relayout.passes.sdfg.rewrite_accesses import move_array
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


def fp32_cast(sdfg: dace.SDFG, name: str, to: Precision, convert: bool) -> str:
    """A stand-in for the FP-Arena callback: ``name``'s accesses move to an fp32 transient, converted in and out."""
    shape = [str(extent) for extent in sdfg.arrays[name].shape]
    working = f"{name}_{to.value}"
    sdfg.add_array(working, shape, dace.float32, transient=True)
    move_array(sdfg, name, working, Laid(IndexMap.identity(shape)))
    return working


CAST_A = {"action": "cast", "array": "A", "to": "fp32"}


def test_a_kept_nested_sdfg_keeps_its_precision_and_layout_under_a_cast() -> None:
    """``A`` is cast to fp32 and permuted; the kept nested SDFG still works on fp64 ``A[N, M]``, bridged by an
    element conversion before and after its state."""
    sdfg = outer("keep_cast")
    request = parse_requests({"operations": [CAST_A, PERMUTE_A], "keep_layout": [inner.name]})
    apply_requests(sdfg, request, cast=fp32_cast)
    sdfg.validate()
    (nested,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    assert nested.sdfg.arrays["A"].dtype == dace.float64
    assert [str(s) for s in nested.sdfg.arrays["A"].shape] == ["N", "M"]
    assert sdfg.arrays["A_fp32"].dtype == dace.float32
    assert [str(s) for s in sdfg.arrays["A_fp32"].shape] == ["M", "N"]
    a = np.random.default_rng(0).standard_normal((6, 12))
    expected = (a.astype(np.float32) + np.arange(12)) * 3.0 + np.arange(6)[:, None]
    b = np.zeros((6, 12))
    sdfg(A=a, B=b, N=6, M=12)
    np.testing.assert_allclose(a, expected, rtol=1e-6)
    np.testing.assert_allclose(b, expected - 1.0, rtol=1e-6)


def test_a_cast_that_reaches_a_kept_node_is_refused() -> None:
    """A callback that retypes every fp64 transient (FP-Arena's propagation could) reaches the kept node's own
    transient: refused by name instead of handing the kept node another element type."""

    def everywhere(sdfg: dace.SDFG, name: str, to: Precision, convert: bool) -> str:
        working = fp32_cast(sdfg, name, to, convert)
        for desc in sdfg.arrays.values():
            if desc.transient and desc.dtype == dace.float64:
                desc.dtype = dace.float32
        return working

    request = parse_requests({"operations": [CAST_A, PERMUTE_A], "keep_layout": [inner.name]})
    with pytest.raises(LayoutError, match="reached .* in keep_layout"):
        apply_requests(outer("keep_cast_refused"), request, cast=everywhere)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


def test_zip_honours_keep_layout() -> None:
    # Reproducer (never remove): the kept nested SDFG got the zipped array, its interior rewritten.
    sdfg = outer("keep_zipped")
    zipped = {"action": "zip", "arrays": ["A", "B"], "into": "W"}
    apply_requests(sdfg, parse_requests({"operations": [zipped], "keep_layout": [inner.name]}))
    (nested,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    assert len(nested.sdfg.arrays["A"].shape) == 2
    a = np.random.default_rng(0).standard_normal((6, 12))
    b = np.zeros((6, 12))
    expected = (a + np.arange(12)) * 3.0 + np.arange(6)[:, None]
    sdfg(A=a, B=b, N=6, M=12)
    np.testing.assert_allclose(b, expected - 1.0)


@pytest.mark.parametrize(
    "operation", [{"action": "unzip_complex", "arrays": ["Z"]}, {"action": "unzip", "array": "Z", "into": ["r", "i"]}]
)
def test_a_split_of_an_array_a_kept_node_takes_is_refused(operation: dict[str, object]) -> None:
    # Reproducer (never remove): the split reached into the kept nested SDFG.
    body = dace.SDFG("keep_split_body")
    body.add_array("x", [4], dace.complex128)
    state = body.add_state()
    state.add_mapped_tasklet(
        "twice",
        {"i": "0:4"},
        {"a": dace.Memlet("x[i]")},
        "b = a * 2",
        {"b": dace.Memlet("x[i]")},
        external_edges=True,
    )
    sdfg = dace.SDFG("keep_split")
    sdfg.add_array("Z", [4], dace.complex128)
    call = sdfg.add_state()
    node = call.add_nested_sdfg(body, {"x"}, {"x"})
    call.add_edge(call.add_read("Z"), None, node, "x", dace.Memlet("Z[0:4]"))
    call.add_edge(node, "x", call.add_write("Z"), None, dace.Memlet("Z[0:4]"))
    with pytest.raises(LayoutError, match="keep_layout"):
        apply_requests(sdfg, parse_requests({"operations": [operation], "keep_layout": [body.name]}))


def regrouping() -> dace.SDFG:
    sdfg = dace.SDFG("regrouping")
    for name in "AB":
        sdfg.add_array(name, [4], dace.float64)
    sdfg.add_array("W", [4, 2], dace.float64)
    sdfg.add_transient("T", [4, 2], dace.float64)
    sdfg.add_state()
    return sdfg


@pytest.mark.parametrize("name", ["Z", "T"])
def test_a_resident_name_that_is_no_argument_is_refused(name: str) -> None:
    """Reproducer (never remove): ``resident`` on a zipped or a program's own array was accepted and ignored."""
    operations: list[dict[str, object]] = [{"action": "zip", "arrays": ["A", "B"], "into": "Z"}]
    operations.append({"action": "permute", "array": name, "order": ["i1", "i0"]})
    with pytest.raises(LayoutError, match=f"resident .*{name}"):
        apply_requests(regrouping(), parse_requests({"operations": operations, "resident": [name]}))


@pytest.mark.parametrize(
    "operation",
    [
        {"action": "zip", "arrays": ["A", "B"], "into": "Z"},
        {"action": "unzip", "array": "W", "into": ["W0", "W1"], "dim": 1},
    ],
)
def test_regrouped_arguments_without_conversion_are_refused(operation: dict[str, object]) -> None:
    """Reproducer (never remove): ``convert=False`` was ignored, and the program still took the original arguments."""
    with pytest.raises(LayoutError, match="convert=False"):
        apply_requests(regrouping(), parse_requests({"operations": [operation]}), convert=False)


def test_the_program_s_own_array_regroups_without_conversion() -> None:
    sdfg = regrouping()
    split = {"action": "unzip", "array": "T", "into": ["T0", "T1"], "dim": 1}
    apply_requests(sdfg, parse_requests({"operations": [split]}), convert=False)
    assert {"T0", "T1"} <= set(sdfg.arrays) and "T" not in sdfg.arrays


def test_a_cast_that_reaches_a_kept_node_inside_another_nested_sdfg_is_refused() -> None:
    """Reproducer (never remove): the kept nested SDFG was retyped without a word."""
    kept = dace.SDFG("deep_body")
    kept.add_array("x", [4], dace.float64)
    kept.add_state().add_mapped_tasklet(
        "twice", {"i": "0:4"}, {"a": dace.Memlet("x[i]")}, "b = a * 2", {"b": dace.Memlet("x[i]")}, external_edges=True
    )
    middle, sdfg = dace.SDFG("deep_middle"), dace.SDFG("deep_outer")
    for around, name, body, inner_name in ((middle, "y", kept, "x"), (sdfg, "A", middle, "y")):
        around.add_array(name, [4], dace.float64)
        state = around.add_state()
        node = state.add_nested_sdfg(body, {inner_name}, {inner_name})
        state.add_edge(state.add_read(name), None, node, inner_name, dace.Memlet(f"{name}[0:4]"))
        state.add_edge(node, inner_name, state.add_write(name), None, dace.Memlet(f"{name}[0:4]"))
    before = sdfg.to_json()
    request = parse_requests({"operations": [CAST_A], "keep_layout": ["deep_body"]})
    with pytest.raises(LayoutError, match="deep_body.*inside another nested SDFG"):
        apply_requests(sdfg, request, cast=fp32_cast)
    assert sdfg.to_json() == before
