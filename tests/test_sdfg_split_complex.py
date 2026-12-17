# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``unzip`` of complex arrays on SDFGs: each complex array is stored as its real and its imaginary part while the
tasklets keep computing in complex, so the program computes what it computed before, sums keep accumulating, and
the parts take layouts of their own."""

import math

import dace
import numpy as np
import pytest

from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.sdfg.common import LayoutError
from relayout.passes.sdfg.complex_arithmetic import lower_complex
from relayout.passes.sdfg.split_complex import complex_arrays, split_complex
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
        B[i] = tmp[N - 1 - i] + A[i]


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
    np.testing.assert_allclose(b, (a * a)[::-1] + a)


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
    ],
)
def test_real_arithmetic_on_the_parts_computes_the_complex_result(code: str) -> None:
    """The lowered code run on floats gives the parts of what the complex code gives."""
    a, b = 0.3 - 1.7j, -2.1 + 0.4j
    names = {"conj": np.conj, "abs": abs, "dace": dace, "sqrt": math.sqrt}
    whole = dict(names, a=a, b=b)
    exec(code.replace("dace.complex128", "complex"), whole)
    parts = dict(names, a__re=a.real, a__im=a.imag, b__re=b.real, b__im=b.imag)
    exec(lower_complex(code, ["a", "b"], ["out"]), parts)
    assert complex(parts["out__re"], parts["out__im"]) == pytest.approx(whole["out"])


def test_a_complex_value_reaching_an_unknown_call_is_refused() -> None:
    with pytest.raises(LayoutError, match="no real form"):
        lower_complex("out = exp(a)", ["a"], ["out"])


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
