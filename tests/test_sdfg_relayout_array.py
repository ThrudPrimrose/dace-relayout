# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The SDFG passes: a program whose arrays are laid out (arguments converted in and out, transients
in place) computes what it computed before."""

import copy
from collections.abc import Callable, Sequence
from typing import Any

import dace
import numpy as np
import pytest
from tests.conftest import LAYOUT_CASES, variant
from dace import nodes
from dace.frontend.python.parser import DaceProgram
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.linalg import TensorTranspose
from dace.libraries.standard.nodes.fill import FillLibraryNode

from relayout.passes.sdfg.common import LayoutError

from relayout.passes.sdfg.apply_requests import apply_requests

from relayout.passes.sdfg.relayout_array import relayout_array
from relayout.layout import IndexMap
from relayout.ops import ArraySpec, Block, Operation, Pad, Permute, Precision, Shuffle, run
from relayout.requests import parse_requests

N, M = (dace.symbol(s) for s in "NM")


@dace.program
def stencil(A: dace.float64[N, M], B: dace.float64[N, M]) -> None:
    tmp = dace.define_local([N, M], dace.float64)
    for i, j in dace.map[0:N, 0:M]:
        tmp[i, j] = A[i, j] * 2.0
    for i, j in dace.map[0:N, 0:M]:
        B[i, j] = tmp[i, j] + A[i, (j + 1) % M]


def layout(ops: Sequence[Operation], shape: list[str]) -> IndexMap:
    return run(ops, [ArraySpec("A", len(shape))], (), "operations").layout("A", shape)


def reference(a: np.ndarray) -> np.ndarray:
    result: np.ndarray = a * 2.0 + np.roll(a, -1, axis=1)
    return result


@pytest.mark.parametrize(
    ("a_ops", "b_ops", "tmp_ops"),
    [
        ([Permute("A", ("i1", "i0"))], [Pad("A", "i0", "2")], [Permute("A", ("i1", "i0"))]),
        (
            [Block("A", "i1", "4", ("o", "f")), Shuffle("A", ("f",), ("3 - f",), ("3 - f",))],
            [Pad("A", "i1", "1"), Permute("A", ("i1", "i0"))],
            [Block("A", "i0", "2", ("o", "f")), Permute("A", ("f", "i1", "o"))],
        ),
    ],
)
def test_laid_out_arguments_and_transients_compute_the_same(
    a_ops: list[Operation], b_ops: list[Operation], tmp_ops: list[Operation]
) -> None:
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, f"{len(a_ops)}_{len(b_ops)}_{len(tmp_ops)}")
    shape = ["N", "M"]
    relayout_array(sdfg, "A", layout(a_ops, shape))
    relayout_array(sdfg, "B", layout(b_ops, shape))
    relayout_array(sdfg, "tmp", layout(tmp_ops, shape))
    sdfg.validate()
    a = np.random.default_rng(0).standard_normal((6, 12))
    b = np.zeros((6, 12))
    sdfg(A=a, B=b, N=6, M=12)
    np.testing.assert_allclose(b, reference(a))


def test_unconverted_arguments_are_passed_laid_out() -> None:
    """``convert=False``: the program takes its arguments in their layout (here transposed) and converts
    nothing itself; the caller lays the input out and reads the output back through the same layout."""
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "unconverted")
    transposed = layout([Permute("A", ("i1", "i0"))], ["N", "M"])
    assert relayout_array(sdfg, "A", transposed, convert=False) == "A"
    assert relayout_array(sdfg, "B", transposed, convert=False) == "B"
    sdfg.validate()
    assert [str(e) for e in sdfg.arrays["A"].shape] == ["M", "N"] and not sdfg.arrays["A"].transient
    assert not any(block.label.startswith(("relayout_in_", "relayout_out_")) for block in sdfg.nodes())
    a = np.random.default_rng(2).standard_normal((6, 12))
    b_t = np.zeros((12, 6))
    sdfg(A=np.ascontiguousarray(a.T), B=b_t, N=6, M=12)
    np.testing.assert_allclose(b_t.T, reference(a))


@pytest.mark.parametrize("case", LAYOUT_CASES)
def test_every_layout_case_computes_the_same_on_arguments_and_transients(case: str) -> None:
    """End to end: one layout case on the input, the output and the transient of a compiled program."""
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, f"case_{case}")
    for name in ("A", "B", "tmp"):
        relayout_array(sdfg, name, layout(LAYOUT_CASES[case], ["N", "M"]))
    sdfg.validate()
    a = np.random.default_rng(1).standard_normal((6, 12))
    b = np.zeros((6, 12))
    sdfg(A=a, B=b, N=6, M=12)
    np.testing.assert_allclose(b, reference(a))


K = dace.symbol("K")


@dace.program
def matmul(A: dace.float64[N, K], B: dace.float64[K, M], C: dace.float64[N, M]) -> None:
    C[:] = A @ B


@dace.program
def contraction(A: dace.float64[N, K, M], B: dace.float64[K, M], C: dace.float64[N]) -> None:
    C[:] = np.tensordot(A, B, axes=([1, 2], [0, 1]))


@dace.program
def einsum(A: dace.float64[N, K], B: dace.float64[K, M], C: dace.float64[N, M]) -> None:
    C[:] = np.einsum("ij,jk->ik", A, B)


@dace.program
def transpose(A: dace.float64[N, K, M], C: dace.float64[M, N, K]) -> None:
    C[:] = np.transpose(A, (2, 0, 1))


def symbol_values(sdfg: dace.SDFG, shapes: dict[str, tuple[int, ...]]) -> dict[str, int]:
    """The size symbols an argument's declared shape names, bound by the array passed for it."""
    values = {}
    for name, shape in shapes.items():
        for declared, extent in zip(sdfg.arrays[name].shape, shape, strict=True):
            if isinstance(declared, dace.symbol):
                values[str(declared)] = extent
    return values


TRANSPOSED: list[Operation] = [Permute("A", ("i1", "i0"))]
ROTATED: list[Operation] = [Permute("A", ("i2", "i0", "i1"))]


@pytest.mark.parametrize(
    ("program", "shapes", "layouts", "reference"),
    [
        (matmul, {"A": (4, 5), "B": (5, 3), "C": (4, 3)}, {"A": TRANSPOSED, "B": TRANSPOSED}, lambda a, b: a @ b),
        (einsum, {"A": (4, 5), "B": (5, 3), "C": (4, 3)}, {"A": TRANSPOSED, "C": TRANSPOSED}, lambda a, b: a @ b),
        pytest.param(
            contraction,
            {"A": (4, 5, 3), "B": (5, 3), "C": (4,)},
            {"A": ROTATED},
            lambda a, b: np.tensordot(a, b, axes=([1, 2], [0, 1])),
            marks=pytest.mark.extended,  # TensorDot's default implementation is OpenBLAS, absent in spcl's dace
        ),
        (
            transpose,
            {"A": (4, 5, 3), "C": (3, 4, 5)},
            {"A": ROTATED, "C": ROTATED},
            lambda a: np.transpose(a, (2, 0, 1)),
        ),
    ],
)
def test_library_nodes_absorb_a_permutation(
    program: DaceProgram,
    shapes: dict[str, tuple[int, ...]],
    layouts: dict[str, list[Operation]],
    reference: Callable[..., np.ndarray],
) -> None:
    sdfg = program.to_sdfg(simplify=True)
    variant(sdfg, "laid")
    for name, ops in layouts.items():
        names = [str(s) for s in sdfg.arrays[name].shape]
        relayout_array(sdfg, name, layout(ops, names))
    rng = np.random.default_rng(3)
    args = {name: rng.standard_normal(shape) for name, shape in shapes.items()}
    inputs = [args[name] for name in shapes if name != "C"]
    expected = reference(*inputs)
    sdfg(**args, **symbol_values(sdfg, shapes))
    np.testing.assert_allclose(args["C"], expected, rtol=1e-12)


def test_a_json_request_lays_out_the_program() -> None:
    """The request an agent sends is the SDFG's layout: one JSON, the same operations."""
    request = parse_requests(
        {
            "operations": [
                {"action": "block", "array": "A", "digit": "i1", "factor": 4, "into": ["o", "f"]},
                {"action": "permute", "array": "A", "order": ["o", "i0", "f"]},
                {"action": "pad", "array": "B", "digit": "i1", "amount": 3},
            ]
        }
    )
    sdfg = stencil.to_sdfg(simplify=True)
    assert apply_requests(sdfg, request) == {"A": "laid_A", "B": "laid_B"}
    a = np.random.default_rng(5).standard_normal((3, 8))
    b = np.zeros((3, 8))
    sdfg(A=a, B=b, N=3, M=8)
    np.testing.assert_allclose(b, reference(a))


@pytest.mark.parametrize(
    "request_json",
    [
        {"operations": [{"action": "replicate", "array": "A"}]},
        {"operations": [{"action": "place", "array": "A", "on": "device"}]},
        {
            "startup": {"grid": ["P"]},
            "operations": [{"action": "distribute", "array": "A", "grid_dim": 0, "dim": 0, "scheme": "block"}],
        },
        {"startup": {"load": ["blas"]}, "operations": []},
        {"operations": [{"action": "format", "array": "A", "to": "csr"}]},
    ],
    ids=["replicate", "place", "distribute", "load", "format"],
)
def test_what_the_caller_carries_out_is_refused_by_name(request_json: dict[str, Any]) -> None:
    """A rewrite of one node's program refuses what only the caller of the program can carry out."""
    sdfg = stencil.to_sdfg(simplify=True)
    with pytest.raises(LayoutError, match="belong to the caller"):
        apply_requests(sdfg, parse_requests(request_json))


def test_a_cast_request_without_a_callback_is_refused_before_any_mutation() -> None:
    """``cast`` needs its callback: the request is refused by name before any operation runs, so the
    permutation in the same request is left unapplied (the failure is atomic)."""
    request = parse_requests(
        {
            "operations": [
                {"action": "cast", "array": "A", "to": "fp32"},
                {"action": "permute", "array": "A", "order": ["i1", "i0"]},
            ]
        }
    )
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "no_callback")
    before = sdfg.to_json()
    with pytest.raises(LayoutError, match="needs a cast callback"):
        apply_requests(sdfg, request)
    assert sdfg.to_json() == before  # the permutation is not applied


def test_the_injected_cast_callback_runs_first_and_its_working_name_is_consumed_by_the_layout() -> None:
    """A small fake callback records its arguments and returns a declared working name; the layout that
    follows consumes that name (the cast-before-layout composition, without FP-Arena)."""
    log: list[tuple[str, Precision, bool]] = []

    def cast(sdfg: dace.SDFG, name: str, to: Precision, convert: bool) -> str:
        log.append((name, to, convert))
        working = f"{name}_{to.value}"
        desc = sdfg.arrays[name]
        sdfg.add_array(working, [str(e) for e in desc.shape], dace.float32, transient=True)
        return working

    request = parse_requests(
        {
            "operations": [
                {"action": "cast", "array": "A", "to": "fp32"},
                {"action": "permute", "array": "A", "order": ["i1", "i0"]},
            ]
        }
    )
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "fake_cast")
    assert apply_requests(sdfg, request, cast=cast) == {"A": "A_fp32"}
    assert log == [("A", Precision.FP32, True)]  # called once, in program order, with the working name
    assert [str(s) for s in sdfg.arrays["A_fp32"].shape] == ["M", "N"]  # the layout consumed the working name
    a = np.random.default_rng(6).standard_normal((6, 12))
    b = np.zeros((6, 12))
    sdfg(A=a, B=b, N=6, M=12)
    np.testing.assert_allclose(b, reference(a))  # the program still computes


def library_sdfg(name: str, node: nodes.LibraryNode, operands: dict[str, tuple[str, tuple[int, ...]]]) -> dace.SDFG:
    """One library node wired to arrays: ``{connector: (array, shape)}``, an output connector last."""
    sdfg = dace.SDFG(name)
    state = sdfg.add_state()
    state.add_node(node)
    for connector, (array, shape) in operands.items():
        if array not in sdfg.arrays:
            sdfg.add_array(array, shape, dace.float64)
        memlet = dace.Memlet.from_array(array, sdfg.arrays[array])
        if connector in node.in_connectors:
            state.add_edge(state.add_read(array), None, node, connector, memlet)
        if connector in node.out_connectors:
            state.add_edge(node, connector, state.add_write(array), None, copy.deepcopy(memlet))
    return sdfg


def transposed(array: str, shape: tuple[int, ...]) -> IndexMap:
    return run([Permute("A", ("i1", "i0"))], [ArraySpec("A", 2)], (), "ops").layout("A", [str(n) for n in shape])


def test_reduce_absorbs_a_transposed_operand() -> None:
    """Reduce over a transposed input (its axes follow)."""
    a = np.random.default_rng(8).standard_normal((4, 3))
    sdfg = dace.SDFG("laid_reduce")
    sdfg.add_array("A", (4, 3), dace.float64)
    sdfg.add_array("R", (3,), dace.float64)
    state = sdfg.add_state()
    reduce = state.add_reduce("lambda x, y: x + y", axes=[0], identity=0)
    # The node declares its connectors from dace-extended 1.2.0 on
    source, target = (next(iter(names), None) for names in (reduce.in_connectors, reduce.out_connectors))
    state.add_edge(state.add_read("A"), None, reduce, source, dace.Memlet("A[0:4, 0:3]"))
    state.add_edge(reduce, target, state.add_write("R"), None, dace.Memlet("R[0:3]"))
    relayout_array(sdfg, "A", transposed("A", (4, 3)))
    assert reduce.axes == [1]
    r = np.zeros(3)
    sdfg(A=a.copy(), R=r)
    np.testing.assert_allclose(r, a.sum(axis=0))


@dace.program
def columns(A: dace.float64[4, 3, 1], out: dace.float64[4, 1]) -> None:
    out[:] = np.sum(A, axis=1)


def test_a_reduction_that_keeps_an_axis_of_extent_one_keeps_its_place() -> None:
    """Reproducer (never remove): the kept axes came out as (1, 4) for an output of (4, 1), which read past it."""
    layout_of_a = run([Permute("A", ("i2", "i0", "i1"))], [ArraySpec("A", 3)], (), "ops").layout("A", ["4", "3", "1"])
    with pytest.raises(LayoutError, match="cannot keep its output order"):
        relayout_array(columns.to_sdfg(simplify=True), "A", layout_of_a)


@pytest.mark.extended  # spcl's node takes no ordering edge
def test_a_reduction_may_wait_for_another_node() -> None:
    """Reproducer (never remove): an ordering edge ahead of the input edge was taken for the input."""
    sdfg = dace.SDFG("ordered_reduce")
    for name, shape in (("x", (4, 3)), ("y", (4, 3)), ("A", (4, 3)), ("R", (3,))):
        sdfg.add_array(name, shape, dace.float64)
    state = sdfg.add_state()
    y = state.add_access("y")
    state.add_nedge(state.add_read("x"), y, dace.Memlet("x[0:4, 0:3]"))
    reduce = state.add_reduce("lambda x, y: x + y", axes=[0], identity=0)
    source, target = (next(iter(names), None) for names in (reduce.in_connectors, reduce.out_connectors))
    state.add_nedge(y, reduce, dace.Memlet())
    state.add_edge(state.add_read("A"), None, reduce, source, dace.Memlet("A[0:4, 0:3]"))
    state.add_edge(reduce, target, state.add_write("R"), None, dace.Memlet("R[0:3]"))
    relayout_array(sdfg, "A", transposed("A", (4, 3)))
    a, r = np.random.default_rng(8).standard_normal((4, 3)), np.zeros(3)
    sdfg(A=a.copy(), R=r, x=a.copy(), y=np.zeros((4, 3)))
    np.testing.assert_allclose(r, a.sum(axis=0))


def test_a_library_node_without_a_rule_is_refused() -> None:
    @dace.program
    def product(A: dace.float64[N, N], x: dace.float64[N], y: dace.float64[N]) -> None:
        y[:] = A @ x

    sdfg = product.to_sdfg(simplify=True)
    with pytest.raises(LayoutError, match="has no rule"):
        relayout_array(sdfg, "A", layout([Block("A", "i0", "2", ("o", "f"))], ["N", "N"]))


@dace.program
def half(A: dace.float64[N, M], B: dace.float64[N, M]) -> None:
    for i, j in dace.map[0 : N // 2, 0:M]:
        B[i, j] = A[i, j] + 1.0


def test_an_argument_written_in_part_keeps_the_cells_the_program_leaves() -> None:
    sdfg = half.to_sdfg(simplify=True)
    variant(sdfg, "partial")
    relayout_array(sdfg, "B", layout([Permute("A", ("i1", "i0"))], ["N", "M"]))
    a = np.random.default_rng(3).random((6, 4))
    b = np.random.default_rng(4).random((6, 4))
    want = b.copy()
    want[:3] = a[:3] + 1.0
    sdfg(A=a, B=b, N=6, M=4)
    np.testing.assert_array_equal(b, want)


def sliced_matmul() -> tuple[dace.SDFG, MatMul]:
    """``C = A[1] @ B``: the MatMul reads a 2-D slice of the 3-D ``A`` straight from it, no view between."""
    sdfg = dace.SDFG("laid_sliced_matmul")
    for name, shape in (("A", (2, 4, 3)), ("B", (3, 2)), ("C", (4, 2))):
        sdfg.add_array(name, shape, dace.float64)
    state = sdfg.add_state()
    node = MatMul("matmul")
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_a", dace.Memlet("A[1, 0:4, 0:3]"))
    state.add_edge(state.add_read("B"), None, node, "_b", dace.Memlet("B[0:3, 0:2]"))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet("C[0:4, 0:2]"))
    return sdfg, node


@pytest.mark.parametrize(("order", "flipped"), [(("i1", "i0", "i2"), False), (("i0", "i2", "i1"), True)])
def test_a_sliced_operand_flips_its_flag_only_when_the_layout_swaps_the_dimensions_it_spans(
    order: tuple[str, ...], flipped: bool
) -> None:
    sdfg, node = sliced_matmul()
    a, b = np.random.default_rng(9).random((2, 4, 3)), np.random.default_rng(10).random((3, 2))
    laid = run([Permute("A", order)], [ArraySpec("A", 3)], (), "ops").layout("A", ["2", "4", "3"])

    relayout_array(sdfg, "A", laid)

    assert node.transA is flipped
    sdfg.expand_library_nodes()
    c = np.zeros((4, 2))
    sdfg(A=a.copy(), B=b, C=c)
    np.testing.assert_allclose(c, a[1] @ b)


if __name__ == "__main__":
    for refused in (
        {"operations": [{"action": "replicate", "array": "A"}]},
        {"operations": [{"action": "place", "array": "A", "on": "device"}]},
        {"startup": {"load": ["blas"]}, "operations": []},
        {"operations": [{"action": "format", "array": "A", "to": "csr"}]},
    ):
        test_what_the_caller_carries_out_is_refused_by_name(refused)
    test_reduce_absorbs_a_transposed_operand()
    test_an_argument_written_in_part_keeps_the_cells_the_program_leaves()
    test_laid_out_arguments_and_transients_compute_the_same(
        [Permute("A", ("i1", "i0"))], [Pad("A", "i0", "2")], [Permute("A", ("i1", "i0"))]
    )
    for name in LAYOUT_CASES:
        test_every_layout_case_computes_the_same_on_arguments_and_transients(name)
    test_a_json_request_lays_out_the_program()
    test_a_library_node_without_a_rule_is_refused()
    for order, flipped in ((("i1", "i0", "i2"), False), (("i0", "i2", "i1"), True)):
        test_a_sliced_operand_flips_its_flag_only_when_the_layout_swaps_the_dimensions_it_spans(order, flipped)


def test_an_opaque_array_beside_the_laid_out_one_is_left_alone() -> None:
    """A program holding an array of an opaque C type (``MPI_Request`` in ICON's solve_nh) still lays out its
    numeric arrays: the opaque array has no element type and no request names it."""
    sdfg = stencil.to_sdfg(simplify=True)
    sdfg.add_array("requests", [4], dace.dtypes.opaque("MPI_Request"), transient=True)
    request = parse_requests({"operations": [{"action": "permute", "array": "A", "order": ["i1", "i0"]}]})
    assert apply_requests(sdfg, request) == {"A": "laid_A"}
    assert "requests" in sdfg.arrays
    sdfg.remove_data("requests")
    a = np.random.default_rng(6).standard_normal((3, 8))
    b = np.zeros((3, 8))
    sdfg(A=a, B=b, N=3, M=8)
    np.testing.assert_allclose(b, reference(a))


def fill_then_add(name: str, part: str) -> dace.SDFG:
    """``A[part] = 0`` by a fill library node, then ``B = A + 1``; ``A`` is a ``[4, 6]`` transient."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4, 6], dace.float64, transient=True)
    sdfg.add_array("B", [4, 6], dace.float64)
    state = sdfg.add_state()
    fill = FillLibraryNode("fill_A", value=0)
    state.add_node(fill)
    a = state.add_access("A")
    state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, a, None, dace.Memlet(f"A[{part}]"))
    state.add_mapped_tasklet(
        "add", {"i": "0:4", "j": "0:6"}, {"x": dace.Memlet("A[i, j]")}, "y = x + 1", {"y": dace.Memlet("B[i, j]")},
        input_nodes={"A": a}, external_edges=True,
    )  # fmt: skip
    return sdfg


def test_a_fill_of_the_whole_array_follows_its_permutation() -> None:
    sdfg = fill_then_add("fill_whole", "0:4, 0:6")
    apply_requests(sdfg, parse_requests({"operations": [{"action": "permute", "array": "A", "order": ["i1", "i0"]}]}))
    b = np.full((4, 6), 7.0)
    sdfg(B=b)
    np.testing.assert_array_equal(b, np.ones((4, 6)))


def test_a_fill_of_part_of_a_permuted_array_is_refused() -> None:
    sdfg = fill_then_add("fill_part", "0:2, 0:6")
    with pytest.raises(LayoutError, match="writes part of a permuted array"):
        apply_requests(
            sdfg, parse_requests({"operations": [{"action": "permute", "array": "A", "order": ["i1", "i0"]}]})
        )


@pytest.mark.extended  # spcl's Gemm reads its prior value in place
@pytest.mark.parametrize(
    ("prior", "laid", "refused"), [("C", "C", False), ("D", "D", True), ("D", "C", True), ("D", "AB", False)]
)
def test_a_product_takes_a_layout_of_its_result_only_with_its_prior_value(prior: str, laid: str, refused: bool) -> None:
    """Reproducer (never remove): the prior value a Gemm adds to counted as a second output, so the operands were
    swapped twice, or for a layout of the prior value alone."""
    shape = (3, 3)
    node = Gemm("gemm", alpha=1, beta=1, cin=True)
    sdfg = dace.SDFG(f"prior_{prior}_{laid}")
    for name in sorted({"A", "B", "C", prior}):
        sdfg.add_array(name, shape, dace.float64)
    state = sdfg.add_state()
    state.add_node(node)
    for conn, name in (("_a", "A"), ("_b", "B"), ("_c", prior)):
        state.add_edge(state.add_read(name), None, node, conn, dace.Memlet(f"{name}[0:3, 0:3]"))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet("C[0:3, 0:3]"))
    if refused:
        with pytest.raises(LayoutError, match="adds to one array and writes another"):
            relayout_array(sdfg, laid, transposed(laid, shape))
        return
    for name in laid:
        relayout_array(sdfg, name, transposed(name, shape))
    values = {name: np.random.default_rng(k).random(shape) for k, name in enumerate(sorted(sdfg.arglist()))}
    want = values["A"] @ values["B"] + values[prior]
    sdfg.expand_library_nodes()
    sdfg(**values)
    np.testing.assert_allclose(values["C"], want)


@pytest.mark.parametrize("axes", [[1], None])
def test_a_reduction_counts_the_dimensions_its_slice_fixes(axes: list[int] | None) -> None:
    """Reproducer (never remove): a permuted slice reduced another axis, and a reduction of every axis was refused."""
    a = np.arange(60.0).reshape(3, 4, 5)
    sdfg = dace.SDFG(f"reduce_slice_{'all' if axes is None else 'one'}")
    sdfg.add_array("A", a.shape, dace.float64)
    sdfg.add_array("R", (3,), dace.float64)
    state = sdfg.add_state()
    reduce = state.add_reduce("lambda x, y: x + y", axes=axes, identity=0)
    source, target = (next(iter(names), None) for names in (reduce.in_connectors, reduce.out_connectors))
    state.add_edge(state.add_read("A"), None, reduce, source, dace.Memlet("A[0:3, 0:4, 2]"))
    state.add_edge(reduce, target, state.add_write("R"), None, dace.Memlet("R[0:3]" if axes else "R[0]"))
    relayout_array(sdfg, "A", layout(ROTATED, ["3", "4", "5"]))
    r = np.zeros(3)
    sdfg(A=a.copy(), R=r)
    np.testing.assert_allclose(r, a[:, :, 2].sum(axis=1) if axes else [a[:, :, 2].sum(), 0.0, 0.0])


@pytest.mark.extended  # spcl's node takes whole arrays only
def test_a_tensor_transpose_counts_the_dimensions_its_slice_fixes() -> None:
    """Reproducer (never remove): the layout of a sliced operand renamed axes as if the slice had no fixed ones."""
    sdfg = dace.SDFG("transpose_slice")
    sdfg.add_array("A", (3, 4, 5), dace.float64)
    sdfg.add_array("C", (1, 4, 3), dace.float64)
    state, node = sdfg.add_state(), TensorTranspose("transpose", [2, 1, 0])
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_inp_tensor", dace.Memlet("A[0:3, 0:4, 2]"))
    state.add_edge(node, "_out_tensor", state.add_write("C"), None, dace.Memlet("C[0:1, 0:4, 0:3]"))
    relayout_array(sdfg, "A", layout(ROTATED, ["3", "4", "5"]))
    a, c = np.random.default_rng(11).random((3, 4, 5)), np.zeros((1, 4, 3))
    sdfg(A=a.copy(), C=c)
    np.testing.assert_allclose(c[0], a[:, :, 2].T)


def test_a_fill_of_a_row_is_refused_when_the_layout_spreads_it() -> None:
    """Reproducer (never remove): a row stored as a column was filled as one contiguous run, into other cells."""
    with pytest.raises(LayoutError, match="writes part of a permuted array"):
        relayout_array(fill_then_add("fill_row", "2, 0:6"), "A", layout(TRANSPOSED, ["4", "6"]))


def indexes_its_range(language: dace.Language, memlet: str) -> dace.SDFG:
    """``b = a[0, 1]`` (or ``a[1]``) in the tasklet's own code, ``a`` being ``memlet``."""
    sdfg = dace.SDFG(f"own_index_{language.name}_{memlet.count(':')}")
    sdfg.add_array("A", [3, 3], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    two = memlet.count(":") == 2
    index = "a[1]" if not two or language is dace.Language.CPP else "a[0, 1]"
    code = f"b = {index}" if language is dace.Language.Python else f"b = {index};"
    tasklet = state.add_tasklet("pick", {"a"}, {"b"}, code, language)
    state.add_edge(state.add_read("A"), None, tasklet, "a", dace.Memlet(memlet))
    state.add_edge(tasklet, "b", state.add_write("B"), None, dace.Memlet("B[0]"))
    return sdfg


@pytest.mark.parametrize(
    ("language", "memlet", "ops", "refused"),
    [
        (dace.Language.Python, "A[0:3, 0:3]", TRANSPOSED, True),
        (dace.Language.CPP, "A[0:3, 0:3]", TRANSPOSED, True),
        (dace.Language.CPP, "A[1, 0:3]", TRANSPOSED, True),
        (dace.Language.Python, "A[0:3, 0:3]", [Block("A", "i1", "2", ("o", "f"))], True),
        (dace.Language.Python, "A[0:3, 0:3]", [Pad("A", "i1", "2")], False),
        (dace.Language.Python, "A[1, 0:3]", TRANSPOSED, False),
        (dace.Language.CPP, "A[1, 0:3]", [Pad("A", "i0", "2")], False),
        (dace.Language.Python, "A[1, 0:3]", [Block("A", "i0", "2", ("o", "f"))], False),
    ],
)
def test_a_tasklet_that_indexes_its_range_follows_the_layout_or_refuses_it(
    language: dace.Language, memlet: str, ops: list[Operation], refused: bool
) -> None:
    """Reproducer (never remove): the tasklet kept its logical indices against the stored order."""
    sdfg = indexes_its_range(language, memlet)
    variant(sdfg, f"{type(ops[0]).__name__}")
    if refused:
        with pytest.raises(LayoutError, match="'pick' indexes the range"):
            relayout_array(sdfg, "A", layout(ops, ["3", "3"]))
        return
    relayout_array(sdfg, "A", layout(ops, ["3", "3"]))
    a, b = np.arange(9.0).reshape(3, 3), np.zeros(1)
    sdfg(A=a.copy(), B=b)
    assert b[0] == (a[0, 1] if memlet.count(":") == 2 else a[1, 1])
