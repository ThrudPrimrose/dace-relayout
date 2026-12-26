# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``unzip`` of complex arrays on SDFGs: each complex array is stored as its real and its imaginary part while the
tasklets keep computing in complex, so the program computes what it computed before, sums keep accumulating, and
the parts take layouts of their own."""

import copy
import math
from collections.abc import Callable
from typing import Any

import dace
import numpy as np
import pytest
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.dot import Dot
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.gemv import Gemv
from dace.libraries.blas.nodes.matmul import MatMul
from dace.sdfg.state import LoopRegion

from relayout.layout import IndexMap
from relayout.ops import ComplexCompute, Precision
from relayout.passes.sdfg.apply_requests import apply_requests, part_pairs
from relayout.passes.sdfg.common import LayoutError
from relayout.passes.sdfg.complex_arithmetic import lower_complex, raise_complex
from relayout.passes.sdfg.complex_gemm import mergeable_products
from relayout.passes.sdfg.placement import Laid
from relayout.passes.sdfg.rewrite_accesses import expand_direct_copies, move_array, nested_uses
from relayout.passes.sdfg.split_complex import complex_arrays, split_complex
from relayout.passes.sdfg.zip_complex import zip_complex
from relayout.requests import parse_requests
from tests.conftest import variant

N = dace.symbol("N")


@dace.program
def conj_mult128(A: dace.complex128[N, N], B: dace.complex128[N, N], C: dace.complex128[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        C[i, j] = A[i, j] * B[j, i] + 2.0


@dace.program
def conj_mult64(A: dace.complex64[N, N], B: dace.complex64[N, N], C: dace.complex64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        C[i, j] = A[i, j] * B[j, i] + 2.0


@dace.program
def dot(A: dace.complex128[N], B: dace.complex128[N], out: dace.complex128[1]) -> None:
    for i in dace.map[0:N]:
        out[0] += A[i] * B[i]


@dace.program
def through_transient(A: dace.complex128[N], B: dace.complex128[N]) -> None:
    tmp = dace.define_local([N], dace.complex128)
    for i in dace.map[0:N]:
        tmp[i] = A[i] * A[i]
    for i in dace.map[0:N]:
        B[i] = tmp[i] + A[i]


def draw(shape: tuple[int, ...], dtype: type, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random(shape) + 1j * rng.random(shape)).astype(dtype)


def unzip_all(compute: str = "real") -> list[dict[str, object]]:
    return [{"action": "unzip_complex", "compute": compute}]


@pytest.mark.parametrize(
    ("program", "dtype", "tolerance"), [(conj_mult128, np.complex128, 1e-12), (conj_mult64, np.complex64, 1e-5)]
)
@pytest.mark.parametrize("compute", ["real", "complex"])
def test_split_arrays_compute_what_the_complex_program_computes(
    program: object, dtype: type, tolerance: float, compute: str
) -> None:
    sdfg = program.to_sdfg(simplify=True)  # type: ignore[attr-defined]
    variant(sdfg, f"split_{compute}")
    working = apply_requests(sdfg, parse_requests({"operations": unzip_all(compute)}))
    assert {"A_re", "A_im", "B_re", "B_im", "C_re", "C_im"} <= set(sdfg.arrays)
    assert working == {}
    assert sdfg.arrays["A_re"].dtype == {np.complex128: dace.float64, np.complex64: dace.float32}[dtype]
    a, b = draw((5, 5), dtype, 1), draw((5, 5), dtype, 2)
    c: np.ndarray = np.zeros((5, 5), dtype)
    sdfg(A=a, B=b, C=c, N=5)
    np.testing.assert_allclose(c, a * b.T + 2.0, rtol=tolerance)


@pytest.mark.parametrize("join", [False, True], ids=["split", "joined"])
def test_a_product_that_overwrites_an_operand_waits_for_both_parts(join: bool) -> None:
    """Reproducer (never remove): ``A = C @ B`` wrote the real part of ``A`` once that of ``C = A @ B`` was done,
    while its imaginary part still read ``A``."""
    sdfg = dace.SDFG("overwritten_operand")
    for name in "ABC":
        sdfg.add_array(name, (3, 3), dace.complex128)
    state = sdfg.add_state()
    a, b, c = state.add_access("A"), state.add_access("B"), state.add_access("C")
    for label, left, result in (("first", a, c), ("second", c, state.add_access("A"))):
        node = MatMul(label)
        state.add_node(node)
        for conn, operand in (("_a", left), ("_b", b)):
            node.add_in_connector(conn)
            state.add_edge(operand, None, node, conn, dace.Memlet(f"{operand.data}[0:3, 0:3]"))
        out = next(iter(node.out_connectors))
        state.add_edge(node, out, result, None, dace.Memlet(f"{result.data}[0:3, 0:3]"))
    variant(sdfg, f"{join}")
    operations = unzip_all() + ([{"action": "zip_complex"}] if join else [])
    apply_requests(sdfg, parse_requests({"operations": operations}))
    first, second = draw((3, 3), np.complex128, 1), draw((3, 3), np.complex128, 2)
    got_a, got_c = first.copy(), np.zeros((3, 3), np.complex128)
    sdfg(A=got_a, B=second, C=got_c)
    np.testing.assert_allclose(got_c, first @ second, rtol=1e-12)
    np.testing.assert_allclose(got_a, first @ second @ second, rtol=1e-12)


def test_a_split_that_computes_complex_can_be_joined_again() -> None:
    """Reproducer (never remove): the joined value got the name of a local of the tasklet, and C++ did not compile."""

    @dace.program
    def squares(A: dace.complex128[4], B: dace.complex128[4]) -> None:
        for i in dace.map[0:4]:
            B[i] = A[i] * A[i] + 1j

    sdfg = squares.to_sdfg(simplify=True)
    variant(sdfg, "joined")
    apply_requests(sdfg, parse_requests({"operations": [*unzip_all("complex"), {"action": "zip_complex"}]}))
    a, b = draw((4,), np.complex128, 1), np.zeros(4, np.complex128)
    sdfg(A=a, B=b)
    np.testing.assert_allclose(b, a * a + 1j, rtol=1e-12)


def test_a_sum_into_a_split_array_keeps_accumulating() -> None:
    sdfg = dot.to_sdfg(simplify=True)
    variant(sdfg, "split_dot")
    split_complex(sdfg, {name: (f"{name}_re", f"{name}_im") for name in complex_arrays(sdfg)})
    a, b = draw((7,), np.complex128, 3), draw((7,), np.complex128, 4)
    out = np.full(1, 1 + 1j)
    sdfg(A=a, B=b, out=out, N=7)
    np.testing.assert_allclose(out[0], 1 + 1j + np.sum(a * b))


def test_a_split_transient_leaves_no_complex_array() -> None:
    sdfg = through_transient.to_sdfg(simplify=True)
    variant(sdfg, "split_tmp")
    names = complex_arrays(sdfg)
    split_complex(sdfg, {name: (f"{name}_re", f"{name}_im") for name in names})
    assert not any(sdfg.arrays[n].transient for n in complex_arrays(sdfg))
    a = draw((6,), np.complex128, 5)
    b = np.zeros(6, np.complex128)
    sdfg(A=a, B=b, N=6)
    np.testing.assert_allclose(b, a * a + a)


def test_split_parts_take_layouts_of_their_own() -> None:
    sdfg = conj_mult128.to_sdfg(simplify=True)
    variant(sdfg, "split_permute")
    operations = [
        *unzip_all(),
        {"action": "permute", "array": "B_re", "order": ["i1", "i0"]},
        {"action": "permute", "array": "B_im", "order": ["i1", "i0"]},
    ]
    apply_requests(sdfg, parse_requests({"operations": operations}))
    a, b = draw((4, 4), np.complex128, 6), draw((4, 4), np.complex128, 7)
    c = np.zeros((4, 4), np.complex128)
    sdfg(A=a, B=b, C=c, N=4)
    np.testing.assert_allclose(c, a * b.T + 2.0)


@dace.program
def copy_whole(A: dace.complex128[N], B: dace.complex128[N]) -> None:
    B[:] = A


def test_a_copy_to_a_complex_array_left_whole_is_refused() -> None:
    sdfg = copy_whole.to_sdfg(simplify=True)
    with pytest.raises(LayoutError, match="split both"):
        split_complex(sdfg, {"A": ("A_re", "A_im")})


@pytest.mark.parametrize(
    "code",
    [
        "out = a * b + 2.0",
        "out = a / b - b / 2.0",
        "out = conj(a) * a.imag + b.conjugate()",
        "t = a * b\nout = t * t - 1j",
        "out = abs(a / b) + dace.complex128(a.real, 3.0)",
        "out = -a\nout += b",
        "out = exp(a * 1j) + abs(b) + real(a) * imag(b)",
    ],
)
def test_real_arithmetic_on_the_parts_computes_the_complex_result(code: str) -> None:
    """The lowered code run on floats gives the parts of what the complex code gives."""
    a, b = 0.3 - 1.7j, -2.1 + 0.4j
    names = {"conj": np.conj, "abs": abs, "dace": dace, "sqrt": math.sqrt, "exp": np.exp, "cos": math.cos}
    names |= {"sin": math.sin, "real": np.real, "imag": np.imag}
    whole = dict(names, a=a, b=b)
    exec(code.replace("dace.complex128", "complex"), whole)
    parts = dict(names, a__re=a.real, a__im=a.imag, b__re=b.real, b__im=b.imag)
    exec(lower_complex(code, ["a", "b"], ["out"]), parts)
    assert complex(parts["out__re"], parts["out__im"]) == pytest.approx(whole["out"])


def test_a_complex_value_reaching_an_unknown_call_is_refused() -> None:
    with pytest.raises(LayoutError, match="no real form"):
        lower_complex("out = log(a)", ["a"], ["out"])


@pytest.mark.parametrize(
    "code", ["c = a\nc = complex(c.imag, c.real)\nout = c", "c = a\nc = conj(complex(c.imag, c.real))\nout = c"]
)
def test_a_name_assigned_from_its_own_parts_reads_both_before_writing_either(code: str) -> None:
    # Reproducer (never remove): the real part was overwritten before the imaginary part read it.
    parts = {"a__re": 1.0, "a__im": 2.0}
    exec(lower_complex(code, ["a"], ["out"]), parts)
    expected = {"a": 1 + 2j, "conj": np.conj}
    exec(code, expected)
    assert complex(parts["out__re"], parts["out__im"]) == expected["out"]


@dace.program
def chained_products(A: dace.complex128[N, N], B: dace.complex128[N, N], C: dace.complex128[N, N]) -> None:
    C[:] = (A @ B) @ A


@pytest.mark.parametrize("compute", ["real", "complex"])
def test_a_complex_matrix_product_becomes_four_real_ones(compute: str) -> None:
    sdfg = chained_products.to_sdfg(simplify=True)
    variant(sdfg, f"split_gemm_{compute}")
    apply_requests(sdfg, parse_requests({"operations": unzip_all(compute)}))
    products = [n for n, _ in sdfg.all_nodes_recursive() if type(n).__name__ == "MatMul"]
    assert len(products) == 8
    inside = [s for s in sdfg.states() if not s.label.startswith(("split_in_", "split_out_"))]
    assert all(sdfg.arrays[e.data.data].dtype == dace.float64 for s in inside for e in s.edges() if e.data.data)
    a, b = draw((4, 4), np.complex128, 8), draw((4, 4), np.complex128, 9)
    c = np.zeros((4, 4), np.complex128)
    sdfg(A=a, B=b, C=c, N=4)
    np.testing.assert_allclose(c, (a @ b) @ a)


@pytest.mark.parametrize("program", [conj_mult128, through_transient, chained_products, dot])
def test_zip_complex_undoes_unzip_complex(program: object) -> None:
    """Split then zipped back: the complex arrays return, the tasklets compute in complex again, the result holds."""
    sdfg = program.to_sdfg(simplify=True)  # type: ignore[attr-defined]
    variant(sdfg, "rezip")
    before = sorted(complex_arrays(sdfg))
    apply_requests(sdfg, parse_requests({"operations": [*unzip_all(), {"action": "zip_complex"}]}))
    sdfg.validate()
    assert sorted(complex_arrays(sdfg)) == before
    assert not [n for n in sdfg.arrays if n.endswith(("_re", "_im"))]
    codes = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert not [code for code in codes if "real(" in code or "__re" in code]
    assert len([n for n, _ in sdfg.all_nodes_recursive() if type(n).__name__ == "MatMul"]) in (0, 2)
    arguments = {n: d for n, d in sdfg.arrays.items() if not d.transient}
    shapes = {n: tuple(int(dace.symbolic.evaluate(s, {N: 4})) for s in d.shape) for n, d in arguments.items()}
    values = {n: draw(shape, np.complex128, 10 + k) for k, (n, shape) in enumerate(sorted(shapes.items()))}
    expected = {n: v.copy() for n, v in values.items()}
    reference = program.to_sdfg(simplify=True)  # type: ignore[attr-defined]
    variant(reference, "rezip_reference")
    reference(**expected, N=4)
    sdfg(**values, N=4)
    for name in values:
        np.testing.assert_allclose(values[name], expected[name])


@dace.program
def part_fields(x: dace.float64[N], y: dace.float64[N], out: dace.float64[N]) -> None:
    z_re = dace.define_local([N], dace.float64)
    z_im = dace.define_local([N], dace.float64)
    for i in dace.map[0:N]:
        z_re[i] = x[i] * x[i] - y[i] * y[i]
        z_im[i] = 2.0 * x[i] * y[i]
    for i in dace.map[0:N]:
        out[i] = z_re[i] + z_im[i]


def test_zip_complex_gathers_the_tasklets_of_one_element() -> None:
    """The real and the imaginary part computed by tasklets of their own become one complex value."""
    sdfg = part_fields.to_sdfg(simplify=True)
    variant(sdfg, "gather")
    apply_requests(sdfg, parse_requests({"operations": [{"action": "zip_complex", "arrays": ["z"]}]}))
    sdfg.validate()
    assert sdfg.arrays["z"].dtype == dace.complex128 and "z_re" not in sdfg.arrays
    rng = np.random.default_rng(11)
    x, y = rng.random(6), rng.random(6)
    out = np.zeros(6)
    sdfg(x=x, y=y, out=out, N=6)
    np.testing.assert_allclose(out, x * x - y * y + 2.0 * x * y)


def operand(values: np.ndarray, op: str) -> np.ndarray:
    return values if op == "N" else values.T if op == "T" else values.conj().T


def split_all(sdfg: dace.SDFG, passed: tuple[str, ...] = ()) -> None:
    split_complex(sdfg, {n: (f"{n}_re", f"{n}_im") for n in complex_arrays(sdfg)}, passed=passed)
    sdfg.validate()


def add_arrays(sdfg: dace.SDFG, values: dict[str, np.ndarray]) -> None:
    for name, value in values.items():
        sdfg.add_array(name, value.shape, dace.typeclass(value.dtype.type))


def node_graph(
    node: dace.nodes.LibraryNode,
    values: dict[str, np.ndarray],
    reads: dict[str, str],
    write: tuple[str, str],
    wcr: str | None = None,
) -> dace.SDFG:
    """One state: ``node`` reading ``reads`` (connector -> array) and writing ``write``."""
    sdfg = dace.SDFG(node.label)
    add_arrays(sdfg, values)
    state = sdfg.add_state()
    state.add_node(node)
    for conn, name in reads.items():
        node.add_in_connector(conn, force=True)
        state.add_edge(state.add_read(name), None, node, conn, dace.Memlet.from_array(name, sdfg.arrays[name]))
    conn, name = write
    node.add_out_connector(conn, force=True)
    memlet = dace.Memlet.from_array(name, sdfg.arrays[name])
    memlet.wcr = wcr
    state.add_edge(node, conn, state.add_write(name), None, memlet)
    return sdfg


def real_draw(shape: tuple[int, ...], seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random(shape) - 0.5


@pytest.mark.parametrize("op_a", ["N", "T", "C"])
@pytest.mark.parametrize("op_b", ["N", "T", "C"])
@pytest.mark.parametrize(("alpha", "beta"), [(1, 0), (2.5, -1.5), (0.5 - 2j, 0), (1.5, 0.25 + 1j), (-1j, 2.0)])
def test_a_complex_gemm_splits_for_every_op_and_coefficient(
    op_a: str, op_b: str, alpha: complex, beta: complex
) -> None:
    """``C = alpha op(A) op(B) + beta C``; a conjugate transpose arrives as a conjugating map and a transposed read."""
    m, k, n = 3, 4, 5
    shape_a = (m, k) if op_a == "N" else (k, m)
    shape_b = (k, n) if op_b == "N" else (n, k)
    values = {
        "A": draw(shape_a, np.complex128, 20),
        "B": draw(shape_b, np.complex128, 21),
        "C": draw((m, n), np.complex128, 22),
    }
    sdfg = dace.SDFG(f"gemm_{op_a}{op_b}")
    add_arrays(sdfg, values)
    state = sdfg.add_state()
    coefficients: dict[str, Any] = {"alpha": alpha, "beta": beta}
    node = Gemm("gemm", transA=op_a != "N", transB=op_b != "N", **coefficients)
    state.add_node(node)
    for conn, name, op, shape in (("_a", "A", op_a, shape_a), ("_b", "B", op_b, shape_b)):
        source = state.add_read(name)
        if op == "C":
            conjugated, _ = sdfg.add_transient(f"conj_{name}", shape, dace.complex128)
            written = state.add_access(conjugated)
            state.add_mapped_tasklet(
                f"conj_{name}",
                {"i": f"0:{shape[0]}", "j": f"0:{shape[1]}"},
                {"v": dace.Memlet(f"{name}[i,j]")},
                "o = conj(v)",
                {"o": dace.Memlet(f"{conjugated}[i,j]")},
                input_nodes={name: source},
                output_nodes={conjugated: written},
                external_edges=True,
            )
            source, name = written, conjugated
        state.add_edge(source, None, node, conn, dace.Memlet.from_array(name, sdfg.arrays[name]))
    if beta != 0:
        state.add_edge(state.add_read("C"), None, node, "_c", dace.Memlet.from_array("C", sdfg.arrays["C"]))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet.from_array("C", sdfg.arrays["C"]))
    variant(sdfg, f"split_{op_a}{op_b}_{alpha}_{beta}".translate(str.maketrans(" .+-()", "______")))
    expected = alpha * operand(values["A"], op_a) @ operand(values["B"], op_b) + beta * values["C"]
    split_all(sdfg)
    sdfg(**values)
    np.testing.assert_allclose(values["C"], expected)


@pytest.mark.parametrize("node_type", [MatMul, Gemm])
@pytest.mark.parametrize(
    ("alpha", "beta", "wcr", "real_operand"),
    [
        # Reproducer (never remove): beta of an in-place MatMul was dropped by the split.
        (1, 1, None, None),
        # Reproducer (never remove): a complex alpha reached the real products and failed to compile.
        (1j, 2, None, None),
        (3 - 1j, 0, "lambda x, y: x + y", None),
        (1, 0, None, "A"),
        (2, 1, None, "B"),
        # Reproducer (never remove): beta=1 reached fresh transients, which hold nothing to add to.
        (1j, 1, None, "A"),
    ],
)
def test_coefficients_sums_and_real_operands_of_a_matrix_product(
    node_type: type, alpha: complex, beta: complex, wcr: str | None, real_operand: str | None
) -> None:
    values = {
        "A": draw((3, 4), np.complex128, 23),
        "B": draw((4, 5), np.complex128, 24),
        "C": draw((3, 5), np.complex128, 25),
    }
    if real_operand is not None:
        values[real_operand] = np.real(values[real_operand]).copy()
    keywords: dict[str, Any] = {"alpha": alpha, "beta": beta} | ({"cin": False} if node_type is Gemm else {})
    node = node_type("product", **keywords)
    sdfg = node_graph(node, values, {"_a": "A", "_b": "B"}, ("_c", "C"), wcr)
    variant(sdfg, f"split_coefficients_{node_type.__name__}_{real_operand}_{beta}".replace(" ", "_"))
    expected = alpha * values["A"] @ values["B"] + (1 if wcr else beta) * values["C"]
    split_all(sdfg)
    sdfg(**values)
    np.testing.assert_allclose(values["C"], expected)


@pytest.mark.parametrize(
    ("alpha", "beta", "transposed"),
    [
        (1, 0, False),
        (1 - 1j, 0.5j, False),
        # spcl's dace does not validate a transposed batched product, split or not
        pytest.param(2, 1, True, marks=pytest.mark.extended),
    ],
)
def test_a_batched_product_splits(alpha: complex, beta: complex, transposed: bool) -> None:
    values = {
        "A": draw((2, 4, 3) if transposed else (2, 3, 4), np.complex128, 26),
        "B": draw((2, 5, 4) if transposed else (2, 4, 5), np.complex128, 27),
        "C": draw((2, 3, 5), np.complex128, 28),
    }
    node = BatchedMatMul("batched")
    node.alpha, node.beta, node.transA, node.transB = alpha, beta, transposed, transposed
    sdfg = node_graph(node, values, {"_a": "A", "_b": "B"}, ("_c", "C"))
    variant(sdfg, f"split_batched_{int(transposed)}_{int(beta != 0)}")
    a, b = (v.swapaxes(1, 2) if transposed else v for v in (values["A"], values["B"]))
    expected = alpha * a @ b + beta * values["C"]
    split_all(sdfg)
    sdfg(**values)
    np.testing.assert_allclose(values["C"], expected)


@pytest.mark.parametrize(("alpha", "beta", "transposed"), [(1, 0, False), (2, 1, True), (3, -2, False)])
def test_a_matrix_vector_product_splits(alpha: float, beta: float, transposed: bool) -> None:
    values = {
        "A": draw((3, 4), np.complex128, 29),
        "x": draw((3 if transposed else 4,), np.complex128, 30),
        "y": draw((4 if transposed else 3,), np.complex128, 31),
    }
    node = Gemv("gemv", transA=transposed)
    node.alpha, node.beta = alpha, beta
    reads = {"_A": "A", "_x": "x"} | ({"_y": "y"} if beta else {})
    sdfg = node_graph(node, values, reads, ("_y", "y"))
    variant(sdfg, f"split_gemv_{int(transposed)}_{int(beta != 0)}_{int(alpha)}")
    a = values["A"].T if transposed else values["A"]
    expected = alpha * a @ values["x"] + beta * values["y"]
    split_all(sdfg)
    sdfg(**values)
    np.testing.assert_allclose(values["y"], expected)


@pytest.mark.parametrize("conjugate", [False, True])
@pytest.mark.parametrize("real_operand", [None, "x", "y"])
def test_a_dot_splits(conjugate: bool, real_operand: str | None) -> None:
    # Reproducer (never remove): an array named like a connector of the conversion maps ("r") did not validate.
    values = {
        "x": draw((4,), np.complex128, 32),
        "y": draw((4,), np.complex128, 33),
        "r": draw((1,), np.complex128, 34),
    }
    if real_operand is not None:
        values[real_operand] = np.real(values[real_operand]).copy()
    sdfg = node_graph(Dot("dot", conjugate=conjugate), values, {"_x": "x", "_y": "y"}, ("_result", "r"))
    variant(sdfg, f"split_dot_{int(conjugate)}_{real_operand}")
    x = values["x"].conj() if conjugate else values["x"]
    expected = x @ values["y"]
    split_all(sdfg)
    sdfg(**values)
    np.testing.assert_allclose(values["r"][0], expected)


@dace.program
def partial_write(A: dace.complex128[N], B: dace.complex128[N]) -> None:
    for i in dace.map[0:N:2]:
        B[i] = A[i]


def test_a_partly_written_complex_argument_keeps_its_other_elements() -> None:
    # Reproducer (never remove): the elements the program never wrote came back as garbage.
    sdfg = partial_write.to_sdfg(simplify=True)
    variant(sdfg, "split_partial")
    split_all(sdfg)
    a, b = draw((6,), np.complex128, 35), draw((6,), np.complex128, 36)
    expected = b.copy()
    expected[::2] = a[::2]
    sdfg(A=a, B=b, N=6)
    np.testing.assert_allclose(b, expected)


@pytest.mark.parametrize("identity", [None, 1])
def test_a_reduction_keeps_what_it_starts_from(identity: int | None) -> None:
    # Reproducer (never remove): without an identity the old values were lost, and a real one seeded both parts.
    sdfg = dace.SDFG("reduction_start")
    sdfg.add_array("A", [4, 3], dace.complex128)
    sdfg.add_array("out", [3], dace.complex128)
    state = sdfg.add_state()
    node = state.add_reduce("lambda x, y: x + y", [0], identity=identity)
    # a DaCe that declares the node's connectors names them
    into, out = next(iter(node.in_connectors), None), next(iter(node.out_connectors), None)
    state.add_edge(state.add_read("A"), None, node, into, dace.Memlet("A[0:4, 0:3]"))
    state.add_edge(node, out, state.add_write("out"), None, dace.Memlet("out[0:3]"))
    variant(sdfg, f"split_reduction_{identity}")
    split_all(sdfg)
    a, result = draw((4, 3), np.complex128, 43), draw((3,), np.complex128, 44)
    expected = a.sum(axis=0) + (result if identity is None else identity)
    sdfg(A=a, out=result)
    np.testing.assert_allclose(result, expected)


def test_a_nested_partial_write_keeps_the_other_elements() -> None:
    # Reproducer (never remove): the whole-array memlet out of a nested SDFG was taken for a full write.
    inner = dace.SDFG("writes_one")
    outer = dace.SDFG("nested_partial")
    for sdfg in (inner, outer):
        for name in ("a", "b"):
            sdfg.add_array(name, [4], dace.complex128)
    state = inner.add_state()
    tasklet = state.add_tasklet("double", {"x"}, {"y"}, "y = x * 2")
    state.add_edge(state.add_read("a"), None, tasklet, "x", dace.Memlet("a[1]"))
    state.add_edge(tasklet, "y", state.add_write("b"), None, dace.Memlet("b[1]"))
    state = outer.add_state()
    nested = state.add_nested_sdfg(inner, {"a"}, {"b"})
    state.add_edge(state.add_read("a"), None, nested, "a", dace.Memlet("a[0:4]"))
    state.add_edge(nested, "b", state.add_write("b"), None, dace.Memlet("b[0:4]"))
    variant(outer, "split_nested_partial")
    split_all(outer)
    a, b = draw((4,), np.complex128, 45), draw((4,), np.complex128, 46)
    expected = b.copy()
    expected[1] = 2 * a[1]
    outer(a=a, b=b)
    np.testing.assert_allclose(b, expected)


@dace.program
def updated_in_a_nested_loop(A: dace.complex128[N, N], B: dace.complex128[N, N]) -> None:
    for i in dace.map[0:N]:
        for j in range(N):  # pyright: ignore[reportArgumentType]  # symbolic bound
            B[i, j] = B[i, j] * A[i, j]


def test_an_array_a_nested_sdfg_reads_and_writes_splits() -> None:
    # Reproducer (never remove): the part had the input connector only, and the split failed on the output.
    sdfg = updated_in_a_nested_loop.to_sdfg(simplify=True)
    variant(sdfg, "split_nested_inout")
    assert any(isinstance(n, dace.nodes.NestedSDFG) for n, _ in sdfg.all_nodes_recursive())
    split_all(sdfg)
    a, b = draw((4, 4), np.complex128, 43), draw((4, 4), np.complex128, 44)
    expected = a * b
    sdfg(A=a, B=b, N=4)
    np.testing.assert_allclose(b, expected)


def test_parts_passed_by_the_caller_replace_the_argument() -> None:
    sdfg = conj_mult128.to_sdfg(simplify=True)
    variant(sdfg, "split_passed")
    split_all(sdfg, passed=("A", "B", "C"))
    assert sorted(sdfg.arglist())[:6] == ["A_im", "A_re", "B_im", "B_re", "C_im", "C_re"]
    a, b = draw((4, 4), np.complex128, 37), draw((4, 4), np.complex128, 38)
    c_re, c_im = np.zeros((4, 4)), np.zeros((4, 4))
    parts = {f"{n}_{s}": f(v).copy() for n, v in (("A", a), ("B", b)) for s, f in (("re", np.real), ("im", np.imag))}
    sdfg(**parts, C_re=c_re, C_im=c_im, N=4)
    np.testing.assert_allclose(c_re + 1j * c_im, a * b.T + 2.0)


def product_reduction(sdfg: dace.SDFG) -> None:
    sdfg.add_array("A", [4], dace.complex128)
    sdfg.add_array("out", [1], dace.complex128)
    state = sdfg.add_state()
    node = state.add_reduce("lambda x, y: x * y", None, identity=1)
    # a DaCe that declares the node's connectors names them
    into, out = next(iter(node.in_connectors), None), next(iter(node.out_connectors), None)
    state.add_edge(state.add_read("A"), None, node, into, dace.Memlet("A[0:4]"))
    state.add_edge(node, out, state.add_write("out"), None, dace.Memlet("out[0]"))


def mixed_tasklet(sdfg: dace.SDFG) -> None:
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [1], dace.complex128)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("t", {"a", "b"}, {"c"}, "c = a * b")
    for conn, name in (("a", "A"), ("b", "B")):
        state.add_edge(state.add_read(name), None, tasklet, conn, dace.Memlet(f"{name}[0]"))
    state.add_edge(tasklet, "c", state.add_write("C"), None, dace.Memlet("C[0]"))


def taken_part_name(sdfg: dace.SDFG) -> None:
    sdfg.add_array("A", [4], dace.complex128)
    sdfg.add_array("A_re", [4], dace.float64)


@pytest.mark.parametrize(
    ("build", "split", "reason"),
    [
        # Reproducer (never remove): a product reduction ran once per part and returned a wrong result.
        (product_reduction, ("A", "out"), "is no sum"),
        # Reproducer (never remove): a split and an unsplit complex operand failed only at compile time.
        (mixed_tasklet, ("A", "C"), "also takes complex 'B'"),
        # Reproducer (never remove): an array named like a part failed in the middle of the rewrite.
        (taken_part_name, ("A",), "names the program has already"),
    ],
)
def test_what_has_no_split_form_is_refused_before_any_change(
    build: Callable[[dace.SDFG], None], split: tuple[str, ...], reason: str
) -> None:
    sdfg = dace.SDFG(build.__name__)
    build(sdfg)
    before = sdfg.hash_sdfg()
    with pytest.raises(LayoutError, match=reason):
        split_complex(sdfg, {name: (f"{name}_re", f"{name}_im") for name in split})
    assert sdfg.hash_sdfg() == before


@dace.program
def returns_early(A: dace.complex128[N], stop: dace.int64) -> None:
    for i in dace.map[0:N]:
        A[i] = A[i] * 2
    if stop > 0:
        return
    for i in dace.map[0:N]:
        A[i] = A[i] + 1


@pytest.mark.parametrize("stop", [0, 1])
def test_a_program_that_returns_early_converts_back_on_every_way_out(stop: int) -> None:
    sdfg = returns_early.to_sdfg(simplify=True)
    variant(sdfg, f"stop_{stop}")
    split_all(sdfg)
    a = draw((8,), np.complex128, 3)
    want = a * 2 if stop else a * 2 + 1
    sdfg(A=a, stop=stop, N=8)
    np.testing.assert_allclose(a, want)


@pytest.mark.parametrize("change", ["split", "zip"])
def test_an_array_a_condition_reads_is_refused(change: str) -> None:
    """Reproducer (never remove): zip_complex looked at interstate edges only, so a loop condition kept reading a
    part it had removed."""
    sdfg = dace.SDFG("read_by_a_condition")
    names, dtype = (["A"], dace.complex128) if change == "split" else (["A_re", "A_im"], dace.float64)
    for name in names:
        sdfg.add_transient(name, [4], dtype)
    sdfg.add_node(LoopRegion("until", f"{names[0]}[1] < 100"), is_start_block=True)
    with pytest.raises(LayoutError, match="a condition reads them"):
        split_all(sdfg) if change == "split" else zip_complex(sdfg, {"A": ("A_re", "A_im")})


def test_a_conditional_complex_write_stays_conditional() -> None:
    """Reproducer (never remove): the parts of a value assigned in a branch were stored after the branch, where C++
    has no such name, and a write that may be skipped was refused as a range."""
    sdfg = dace.SDFG("conditional_complex")
    sdfg.add_array("A", [N], dace.complex128)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "store",
        {"i": "0:N"},
        {"b": dace.Memlet("B[i]")},
        "if b > 3:\n    o = 5.0 + 1j * b",
        {"o": dace.Memlet("A[i]", dynamic=True)},
        external_edges=True,
    )
    split_complex(sdfg, {"A": ("A_re", "A_im")}, compute=ComplexCompute.COMPLEX)
    a, b = draw((8,), np.complex128, 4), np.arange(8.0)
    want = np.where(b > 3, 5 + 1j * b, a)
    sdfg(A=a, B=b, N=8)
    np.testing.assert_allclose(a, want)


def test_zip_complex_refuses_a_real_product_on_one_part() -> None:
    # Reproducer (never remove): a real product on a part became a complex product.
    values = {"A_re": real_draw((3, 3), 39), "B": real_draw((3, 3), 40), "A_im": real_draw((3, 3), 41)}
    sdfg = node_graph(MatMul("product"), values, {"_a": "A_re", "_b": "B"}, ("_c", "A_im"))
    sdfg.arrays["A_re"].transient = sdfg.arrays["A_im"].transient = True
    with pytest.raises(LayoutError, match="no part of a complex one"):
        apply_requests(sdfg, parse_requests({"operations": [{"action": "zip_complex", "arrays": ["A"]}]}))


def test_zip_complex_takes_only_pairs_a_complex_type_holds() -> None:
    # Reproducer (never remove): an unrelated int32 pair made a default zip_complex fail.
    sdfg = dace.SDFG("pairs")
    for name, dtype in (("z", dace.float64), ("count", dace.int32)):
        for part in ("re", "im"):
            sdfg.add_array(f"{name}_{part}", [4], dtype)
    assert part_pairs(sdfg.arrays) == ["z"]


def two_products() -> dace.SDFG:
    """``C = A B`` on the parts, as the split of a complex ``MatMul`` writes it."""
    values = {name: draw((3, 3), np.complex128, 42) for name in ("A", "B", "C")}
    sdfg = node_graph(MatMul("product"), values, {"_a": "A", "_b": "B"}, ("_c", "C"))
    split_all(sdfg)
    return sdfg


@pytest.mark.parametrize("change", ["subset", "reader", "transposed"])
def test_products_that_are_not_one_complex_product_are_not_merged(change: str) -> None:
    # Reproducer (never remove): four products were merged by their part indices alone.
    sdfg = two_products()
    by_part = {f"{name}_{part}": (name, k) for name in ("A", "B", "C") for k, part in enumerate(("re", "im"))}
    state = next(s for s in sdfg.states() if any(isinstance(n, MatMul) for n in s.nodes()))
    assert len(mergeable_products(state, by_part)) == 1
    second: Any = next(n for n in state.nodes() if isinstance(n, MatMul) and n.label.endswith("_re1"))
    if change == "subset":
        edge = next(e for e in state.in_edges(second) if e.dst_conn == "_a")
        edge.data.subset = dace.subsets.Range([(1, 1, 1), (0, 2, 1)])
    elif change == "transposed":
        second.transA = True
    else:
        between = next(e.src for e in state.in_edges(second) if e.data.is_empty())
        sdfg.add_array("seen", [3, 3], dace.float64)
        state.add_nedge(between, state.add_access("seen"), dace.Memlet("C_re[0:3,0:3]"))
    assert mergeable_products(state, by_part) == []


@pytest.mark.parametrize(
    "code",
    [
        "x = real(a)\ny = imag(a)\nx = x * 2.0\no = dace.complex128(x, y)",
        "w = a * 2\nr = real(w)\ni = imag(w)\no = dace.complex128(r, i)",
        "x = real(a)\ny = imag(a)\no = dace.complex128(x, y)\nx = 3.0\np = dace.complex128(x, y)",
    ],
)
def test_real_code_with_no_complex_form_stays(code: str) -> None:
    # Reproducer (never remove): a reassigned name or a part of a local value was raised to another program.
    assert raise_complex(code) == code


def test_zip_refuses_a_name_the_program_uses() -> None:
    # Reproducer (never remove): the parts Z_re and Z_im were stored into the unrelated argument Z.
    sdfg = dace.SDFG("zip_taken_name")
    sdfg.add_array("Z", [4], dace.complex128)
    sdfg.add_array("out", [4], dace.float64)
    for part in ("Z_re", "Z_im"):
        sdfg.add_transient(part, [4], dace.float64)
    state = sdfg.add_state()
    parts = [state.add_access(part) for part in ("Z_re", "Z_im")]
    state.add_mapped_tasklet(
        "twice",
        {"i": "0:4"},
        {"z": dace.Memlet("Z[i]")},
        "a = real(z) * 2\nb = imag(z)",
        {"a": dace.Memlet("Z_re[i]"), "b": dace.Memlet("Z_im[i]")},
        output_nodes={node.data: node for node in parts},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "add",
        {"i": "0:4"},
        {"a": dace.Memlet("Z_re[i]"), "b": dace.Memlet("Z_im[i]")},
        "c = a + b",
        {"c": dace.Memlet("out[i]")},
        input_nodes={node.data: node for node in parts},
        external_edges=True,
    )
    with pytest.raises(LayoutError, match="uses an array of that name"):
        zip_complex(sdfg, {"Z": ("Z_re", "Z_im")})


def part_arrays(name: str, copies: list[tuple[str, str]], n: int = 4) -> dace.SDFG:
    """``A_re = x``, ``A_im = 10 x`` and ``B = 7 + 9i`` in parts, then ``copies`` (source, target) between access
    nodes, then the parts of ``B`` read out."""
    sdfg = dace.SDFG(name)
    for array in ("x", "re", "im", "out"):
        sdfg.add_array(array, [n], dace.float64)
    for part in ("A_re", "A_im", "B_re", "B_im"):
        sdfg.add_transient(part, [n], dace.float64)
    first, middle, last = (sdfg.add_state(label) for label in ("first", "middle", "last"))
    sdfg.add_edge(first, middle, dace.InterstateEdge())
    sdfg.add_edge(middle, last, dace.InterstateEdge())
    first.add_mapped_tasklet(
        "start", {"i": f"0:{n}"}, {"v": dace.Memlet("x[i]")}, "a = v\nb = 10 * v\nc = 7.0\nd = 9.0",
        {c: dace.Memlet(f"{p}[i]") for c, p in zip("abcd", ("A_re", "A_im", "B_re", "B_im"), strict=True)},
        external_edges=True,
    )  # fmt: skip
    for source, target in copies:
        middle.add_nedge(middle.add_read(source), middle.add_write(target), dace.Memlet(f"{source}[0:{n}]"))
    last.add_mapped_tasklet(
        "end", {"i": f"0:{n}"}, {"a": dace.Memlet("B_re[i]"), "b": dace.Memlet("B_im[i]")}, "c = a\nd = b",
        {"c": dace.Memlet("re[i]"), "d": dace.Memlet("im[i]")}, external_edges=True,
    )  # fmt: skip
    return sdfg


@pytest.mark.parametrize(
    ("copies", "refused"),
    [
        ([("A_re", "B_re"), ("A_im", "B_im")], False),
        ([("A_re", "B_re")], True),
        ([("A_re", "B_im"), ("A_im", "B_re")], True),
        ([("A_im", "out")], False),
    ],
)
def test_zip_complex_copies_what_the_parts_copied(copies: list[tuple[str, str]], refused: bool) -> None:
    """Reproducer (never remove): a copy of one part copied both, a crossed pair of copies was uncrossed, and a copy
    into a real array did not compile."""
    sdfg = part_arrays("copies_" + "_".join(f"{a}{b}" for a, b in copies), copies)
    pairs = {name: (f"{name}_re", f"{name}_im") for name in "AB"}
    if refused:
        with pytest.raises(LayoutError, match="moves one part alone or into the other part"):
            zip_complex(sdfg, pairs)
        return
    zip_complex(sdfg, pairs)
    sdfg.validate()
    x = np.arange(1.0, 5.0)
    out = {name: np.zeros(4) for name in ("re", "im", "out")}
    sdfg(x=x, **out)
    both = len(copies) == 2
    np.testing.assert_array_equal(out["re"], x if both else np.full(4, 7.0))
    np.testing.assert_array_equal(out["im"], 10 * x if both else np.full(4, 9.0))
    np.testing.assert_array_equal(out["out"], np.zeros(4) if both else 10 * x)


def test_zip_complex_refuses_a_library_node_on_one_part() -> None:
    """Reproducer (never remove): the reduction of a part got a complex operand and failed to compile."""
    sdfg = part_arrays("reduce_part", [])
    state = sdfg.add_state_after(next(s for s in sdfg.states() if s.label == "first"))
    node = state.add_reduce("lambda x, y: x + y", None, identity=0)
    into, out = (next(iter(names), None) for names in (node.in_connectors, node.out_connectors))
    state.add_edge(state.add_read("A_re"), None, node, into, dace.Memlet("A_re[0:4]"))
    state.add_edge(node, out, state.add_write("out"), None, dace.Memlet("out[0]"))
    with pytest.raises(LayoutError, match="no part of a complex one"):
        zip_complex(sdfg, {name: (f"{name}_re", f"{name}_im") for name in "AB"})


@dace.program
def transposed_sum(A: dace.complex128[N, N], B: dace.complex128[N, N], C: dace.complex128[N]) -> None:
    B[:] = np.transpose(A)
    C[:] = np.sum(B, axis=0)


def test_zip_complex_joins_the_library_nodes_a_split_runs_per_part() -> None:
    """Reproducer (never remove): a split transpose kept its real type on the complex array and failed to compile."""
    sdfg = transposed_sum.to_sdfg(simplify=True)
    variant(sdfg, "library_twins")
    count = len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.LibraryNode)])
    apply_requests(sdfg, parse_requests({"operations": [*unzip_all(), {"action": "zip_complex"}]}))
    sdfg.validate()
    assert len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.LibraryNode)]) == count
    a, b, c = draw((3, 3), np.complex128, 80), np.zeros((3, 3), np.complex128), np.zeros(3, np.complex128)
    sdfg(A=a, B=b, C=c, N=3)
    np.testing.assert_allclose(b, a.T)
    np.testing.assert_allclose(c, a.sum(axis=1))


@dace.program
def in_place_left(B: dace.complex128[N, N], C: dace.complex128[N, N]) -> None:
    C[:] = C @ B


@dace.program
def in_place_square(B: dace.complex128[N, N], C: dace.complex128[N, N]) -> None:
    C[:] = C @ C
    C[:] = B @ C


@pytest.mark.parametrize("program", [in_place_left, in_place_square])
def test_zip_complex_undoes_the_split_of_an_in_place_product(program: Any) -> None:
    """Reproducer (never remove): the read of one part was joined with the write of the other, which made a cycle."""
    sdfg = program.to_sdfg(simplify=True)
    variant(sdfg, "in_place_zip")
    apply_requests(sdfg, parse_requests({"operations": [*unzip_all(), {"action": "zip_complex"}]}))
    sdfg.validate()
    b, c = draw((3, 3), np.complex128, 50), draw((3, 3), np.complex128, 51)
    want = c @ b if program is in_place_left else b @ (c @ c)
    sdfg(B=b, C=c, N=3)
    np.testing.assert_allclose(c, want)


@pytest.mark.parametrize(
    ("node_type", "alpha", "beta"),
    [(Gemm, 1, 0), (Gemm, -1, 0), (Gemm, 2.5, -1.5), (MatMul, 2, 0), (MatMul, -2, 3), (Gemm, 2j, 0)],
)
def test_zip_complex_merges_a_product_with_real_coefficients(node_type: type, alpha: complex, beta: complex) -> None:
    """Reproducer (never remove): only a MatMul with alpha 1 and beta 0 merged back; every other one was refused."""
    values = {name: draw((3, 3), np.complex128, 60 + k) for k, name in enumerate("ABC")}
    accumulates = node_type is Gemm and beta != 0
    reads = {"_a": "A", "_b": "B"} | ({"_c": "C"} if accumulates else {})
    keywords: dict[str, Any] = {"alpha": alpha, "beta": beta} | ({"cin": accumulates} if node_type is Gemm else {})
    sdfg = node_graph(node_type("product", **keywords), values, reads, ("_c", "C"))
    variant(sdfg, f"merge_{node_type.__name__}_{alpha}_{beta}".translate(str.maketrans(" .+-()", "______")))
    request = parse_requests({"operations": [*unzip_all(), {"action": "zip_complex"}]})
    if complex(alpha).imag:
        with pytest.raises(LayoutError, match="no part of a complex one"):
            apply_requests(sdfg, request)
        return
    apply_requests(sdfg, request)
    sdfg.validate()
    assert len([n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, MatMul | Gemm)]) == 1
    want = alpha * values["A"] @ values["B"] + beta * values["C"]
    sdfg(**values)
    np.testing.assert_allclose(values["C"], want)


def cast_in_place(sdfg: dace.SDFG, name: str, to: Precision, convert: bool) -> str:
    """A cast of real transients, as the Tactics adapter does it: complex arrays are refused."""
    assert sdfg.arrays[name].dtype == dace.float64 and sdfg.arrays[name].transient, name
    sdfg.arrays[name].dtype = dace.float32
    for state in sdfg.states():  # spcl's dace copies between containers of one type only, a tasklet converts
        expand_direct_copies(state, name)
    for inner, connector in nested_uses(sdfg, name):
        inner.arrays[connector].transient = True
        cast_in_place(inner, connector, to, convert)
        inner.arrays[connector].transient = False
    return name


def cast_into_new(sdfg: dace.SDFG, name: str, to: Precision, convert: bool) -> str:
    """The same into an array of another name, which the callback may choose."""
    original = sdfg.arrays[name]
    cast_in_place(sdfg, name, to, convert)
    sdfg.arrays[name] = original
    target = f"{name}_{to.value}"
    desc = copy.deepcopy(original)
    desc.dtype = dace.float32
    sdfg.add_datadesc(target, desc)
    shape = [str(extent) for extent in original.shape]
    move_array(sdfg, name, target, Laid(IndexMap.identity(shape)))
    return target


@dace.program
def two_columns(Z: dace.complex128[N, 2], out: dace.complex128[N]) -> None:
    for i in dace.map[0:N]:
        out[i] = Z[i, 0] * Z[i, 1]
    for i in dace.map[0:N]:
        Z[i, 0] = Z[i, 0] + Z[i, 1]


def op(action: str, **fields: object) -> dict[str, object]:
    return {"action": action, **fields}


CAST_Z = op("cast", array="Z", to="fp32")
PARTS = [op("cast", array="Z_re", to="fp32"), op("cast", array="Z_im", to="fp32")]
COLUMNS = op("unzip", array="Z", into=["a", "b"], dim=1)
SPLIT_Z = op("unzip_complex", arrays=["Z", "out"])
#: Operations, then the arrays they leave with their element types.
CAST_ORDERS: dict[str, tuple[list[dict[str, object]], dict[str, Any]]] = {
    "cast, split all": ([CAST_Z, op("unzip_complex")], {"Z_re": dace.float32, "Z_im": dace.float32}),
    "cast, split one": (
        [CAST_Z, op("unzip_complex", arrays=["Z"])], {"Z_re": dace.float32, "out": dace.complex128}
    ),
    "cast, split named": ([CAST_Z, SPLIT_Z], {"Z_re": dace.float32, "out_re": dace.float64}),
    "cast, split in complex arithmetic": (
        [CAST_Z, op("unzip_complex", arrays=["Z"], compute="complex")], {"Z_re": dace.float32}
    ),
    "cast, unzip": (
        [CAST_Z, op("unzip_complex", arrays=["out"], compute="complex"), op("unzip", array="Z", into=["zr", "zi"])],
        {"zr": dace.float32, "zi": dace.float32},
    ),
    "split, cast": ([SPLIT_Z, *PARTS], {"Z_re": dace.float32}),
    "split, cast, zip": ([SPLIT_Z, *PARTS, op("zip_complex", arrays=["Z"])], {"Z": dace.complex64}),
    "cast, split, zip all": ([CAST_Z, SPLIT_Z, op("zip_complex")], {"Z": dace.complex64}),
    "split, cast, zip, split": ([SPLIT_Z, *PARTS, op("zip_complex"), op("unzip_complex")], {"Z_re": dace.float32}),
    "split twice": ([op("unzip_complex"), op("unzip_complex")], {"Z_re": dace.float64}),
    "columns, split": ([COLUMNS, op("unzip_complex")], {"a_re": dace.float64, "b_im": dace.float64}),
    "cast, columns, split": ([CAST_Z, COLUMNS, op("unzip_complex")], {"a_re": dace.float32, "b_im": dace.float32}),
}  # fmt: skip


@pytest.mark.parametrize("cast", [cast_in_place, cast_into_new])
@pytest.mark.parametrize("case", list(CAST_ORDERS))
def test_a_cast_and_a_split_of_a_complex_array_work_in_every_order(case: str, cast: Any) -> None:
    """Reproducer (never remove): a cast before the split left a complex conversion the split refused, or parts named
    after the cast's own array, and a zip did not find the parts a cast had renamed."""
    operations, types = CAST_ORDERS[case]
    sdfg = two_columns.to_sdfg(simplify=True)
    variant(sdfg, f"{cast.__name__}_{case}".replace(", ", "_").replace(" ", "_"))
    working = apply_requests(sdfg, parse_requests({"operations": operations}), cast=cast)
    sdfg.validate()
    for name, dtype in types.items():
        assert sdfg.arrays[working.get(name, name)].dtype == dtype, (name, working)
    assert not [name for name in sdfg.arrays if "fp32_re" in name or "fp32_im" in name]
    z = draw((5, 2), np.complex128, 70)
    out, want = np.zeros(5, np.complex128), z[:, 0] * z[:, 1]
    after = np.stack([z[:, 0] + z[:, 1], z[:, 1]], axis=1)
    sdfg(Z=z, out=out, N=5)
    single = any(o["action"] == "cast" for o in operations)
    np.testing.assert_allclose(out, want, rtol=1e-5 if single else 1e-13)
    np.testing.assert_allclose(z, after, rtol=1e-6 if single else 1e-13)


def test_an_explicit_split_takes_the_temporaries_of_its_products_with_it() -> None:
    """Reproducer (never remove): a split that named the arguments was refused for the transient between two products."""
    sdfg = chained_products.to_sdfg(simplify=True)
    variant(sdfg, "explicit")
    apply_requests(sdfg, parse_requests({"operations": [op("unzip_complex", arrays=["A", "B", "C"])]}))
    sdfg.validate()
    assert not [n for n, d in sdfg.arrays.items() if d.transient and "complex" in d.dtype.to_string()]
