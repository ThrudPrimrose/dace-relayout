# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent references and Fortran-mirror checks for the layout-experiment corpus.

Every corpus module's own ``oracle`` is compared against a second, deliberately
naive implementation written here (a loop or an einsum the module does not use),
at small sizes, including the Fortran column-major mirror: a Fortran caller
declares the same buffer with reversed extents, so the numpy array transposed to
its axes-reversed shape in Fortran order must round-trip to the row-major array.
"""

import numpy

from relayout.corpus import (
    e7_ecrad_subblock,
    e8_tracer_advection,
    e9_evp_subcycle,
    k19_omen_batched_gemm,
    k20_omen_window,
    k21_omen_redistribute,
    k22_halo4d_ddt,
    k23_fft3d_reshape,
    k24_pic_sort_migrate,
    k25_sparse_tc_dist_spmm,
    k26_moe_permute_a2a,
)


def fortran_mirror(array: numpy.ndarray) -> numpy.ndarray:
    """``array`` as the Fortran caller sees it: axis-reversed, column-major, and back."""
    reversed_axes = tuple(range(array.ndim - 1, -1, -1))
    return numpy.transpose(numpy.asfortranarray(numpy.transpose(array, reversed_axes)), reversed_axes)


def test_k19_independent_batched_gemm() -> None:
    inputs = k19_omen_batched_gemm.make_inputs(3, 4, seed=0)
    got = k19_omen_batched_gemm.oracle(inputs["Gb"], inputs["Hb"])["out"]
    expected = numpy.stack(
        [
            numpy.array(
                [
                    [sum(inputs["Gb"][b, i, k] * inputs["Hb"][b, k, j] for k in range(4)) for j in range(4)]
                    for i in range(4)
                ]
            )
            for b in range(3)
        ]
    )
    numpy.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_array_equal(fortran_mirror(inputs["Gb"]), inputs["Gb"])


def test_k20_independent_window() -> None:
    inputs = k20_omen_window.make_inputs(2, 6, seed=1)
    got = k20_omen_window.oracle(inputs["G"], inputs["D"])["Sigma"]
    na, ne = inputs["G"].shape[0], inputs["G"].shape[1]
    expected = numpy.zeros_like(got)
    for a in range(na):
        for eo in range(ne - 3):
            for i in range(4):
                for j in range(4):
                    for w in range(3):
                        for k in range(4):
                            expected[a, eo, i, j] += inputs["G"][a, eo + 2 - w, i, k] * inputs["D"][w, k, j]
    numpy.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_array_equal(fortran_mirror(inputs["G"]), inputs["G"])


def test_k21_independent_redistribute() -> None:
    inputs = k21_omen_redistribute.make_inputs(2, 3, 2, 2, seed=2)
    got = k21_omen_redistribute.oracle(inputs["Gl_all"])["Gk_all"]
    ranks, kd_total, nel, na = inputs["Gl_all"].shape
    nkzl = kd_total // ranks
    expected = numpy.zeros_like(got)
    for r in range(ranks):
        for s in range(ranks):
            for kl in range(nkzl):
                for el in range(nel):
                    # Rank r's output slot (kl, s*nel+el) is what rank s packed from its chunk r.
                    expected[r, kl, s * nel + el] = inputs["Gl_all"][s, r * nkzl + kl, el]
    numpy.testing.assert_array_equal(got, expected)
    numpy.testing.assert_array_equal(fortran_mirror(inputs["Gl_all"]), inputs["Gl_all"])


def test_k22_independent_halo4d() -> None:
    inputs = k22_halo4d_ddt.make_inputs(3, 3, 3, 3, seed=3)
    got = k22_halo4d_ddt.oracle(inputs["psi"])["out"]
    psi = inputs["psi"]
    expected = numpy.empty_like(psi)
    for x in range(3):
        for y in range(3):
            for z in range(3):
                for t in range(3):
                    neighbours = [
                        psi[(x - 1) % 3, y, z, t],
                        psi[(x + 1) % 3, y, z, t],
                        psi[x, (y - 1) % 3, z, t],
                        psi[x, (y + 1) % 3, z, t],
                        psi[x, y, (z - 1) % 3, t],
                        psi[x, y, (z + 1) % 3, t],
                        psi[x, y, z, (t - 1) % 3],
                        psi[x, y, z, (t + 1) % 3],
                    ]
                    expected[x, y, z, t] = psi[x, y, z, t] + 0.125 * sum(neighbours)
    numpy.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_array_equal(fortran_mirror(psi), psi)


def test_k23_independent_fft3d() -> None:
    inputs = k23_fft3d_reshape.make_inputs(4, 4, 4, seed=4)
    got = k23_fft3d_reshape.oracle(inputs["A"])["F"]
    expected = numpy.zeros_like(got)
    for kx in range(4):
        for ky in range(4):
            for kz in range(4):
                acc = 0.0 + 0.0j
                for x in range(4):
                    for y in range(4):
                        for z in range(4):
                            phase = numpy.exp(-2j * numpy.pi * (kx * x + ky * y + kz * z) / 4)
                            acc += inputs["A"][x, y, z] * phase
                expected[kx, ky, kz] = acc
    numpy.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-10)
    numpy.testing.assert_array_equal(fortran_mirror(inputs["A"]), inputs["A"])
    slabs = k23_fft3d_reshape.pack_slab(inputs["A"], 2)
    assert sum(slab.size for slab in slabs) == inputs["A"].size


def test_k24_independent_pic() -> None:
    inputs = k24_pic_sort_migrate.make_inputs(10, 4, seed=5)
    got = k24_pic_sort_migrate.oracle(inputs["pos"], inputs["w"], 4)["grid"]
    expected = numpy.zeros(4)
    for p, weight in zip(inputs["pos"], inputs["w"], strict=True):
        expected[p] += weight
    numpy.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    left, right = k24_pic_sort_migrate.migrate_split(inputs["pos"], inputs["w"], 4)
    assert left["pos"].size + right["pos"].size == inputs["pos"].size
    numpy.testing.assert_array_equal(fortran_mirror(inputs["w"]), inputs["w"])


def test_k25_independent_spmm() -> None:
    inputs = k25_sparse_tc_dist_spmm.make_inputs(6, 5, 0.4, 3, seed=6)
    got = k25_sparse_tc_dist_spmm.oracle(inputs["row_ptr"], inputs["col_idx"], inputs["values"], inputs["X"])["C"]
    dense = numpy.zeros((6, 5))
    for i in range(6):
        for p in range(int(inputs["row_ptr"][i]), int(inputs["row_ptr"][i + 1])):
            dense[i, int(inputs["col_idx"][p])] += inputs["values"][p]
    expected = dense @ inputs["X"]
    numpy.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_array_equal(fortran_mirror(inputs["X"]), inputs["X"])


def test_k26_independent_moe() -> None:
    inputs = k26_moe_permute_a2a.make_inputs(12, 4, 3, seed=7)
    got = k26_moe_permute_a2a.oracle(inputs["tok"], inputs["route"], 3)
    order = got["order"]
    # Every expert's block is exactly the tokens routed to it, in stable order.
    for expert in range(3):
        block = order[got["starts"][expert] : got["starts"][expert + 1]]
        assert numpy.array_equal(inputs["route"][block], numpy.full(block.size, expert))
    assert numpy.array_equal(numpy.sort(order), numpy.arange(12))
    numpy.testing.assert_array_equal(fortran_mirror(inputs["tok"]), inputs["tok"])


def test_e7_independent_ecrad() -> None:
    inputs = e7_ecrad_subblock.make_inputs(4, 3, 6, seed=8)
    got = e7_ecrad_subblock.oracle(inputs["trans"], inputs["src"])["flux"]
    expected = numpy.zeros_like(got)
    for g in range(4):
        for k in range(3):
            for c in range(6):
                expected[g, k, c] = inputs["trans"][g, k] * inputs["src"][g, k, c]
    numpy.testing.assert_allclose(got, expected, rtol=0.0, atol=0.0)
    blocked = e7_ecrad_subblock.oracle_subblocked(inputs["trans"], inputs["src"], 4)["flux"]
    numpy.testing.assert_allclose(blocked, expected, rtol=0.0, atol=0.0)
    numpy.testing.assert_array_equal(fortran_mirror(inputs["src"]), inputs["src"])


def test_e8_independent_tracer() -> None:
    inputs = e8_tracer_advection.make_inputs(5, 3, 4, seed=9)
    got = e8_tracer_advection.oracle(inputs["q"], inputs["edge_vel"], inputs["weights"], inputs["area"])["out"]
    expected = numpy.zeros_like(got)
    for c in range(5):
        for k in range(4):
            acc = sum(inputs["edge_vel"][e, k] * inputs["weights"][c, e] for e in range(3))
            expected[c, k] = inputs["q"][c, k] - 0.1 * acc / inputs["area"][c]
    numpy.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_array_equal(fortran_mirror(inputs["q"]), inputs["q"])


def test_e9_independent_evp() -> None:
    inputs = e9_evp_subcycle.make_inputs(6, 2, seed=10)
    got = e9_evp_subcycle.oracle(inputs["u"], inputs["wind"], inputs["mass"], inputs["neigh"], 3)["u"]
    current = inputs["u"].copy()
    for _ in range(3):
        updated = numpy.empty_like(current)
        for c in range(6):
            mean_neighbour = sum(current[inputs["neigh"][c, d]] for d in range(2)) / 2
            updated[c] = (
                current[c]
                + 0.01 * (inputs["wind"][c] - current[c]) / inputs["mass"][c]
                + 0.01 * 0.5 * (mean_neighbour - current[c])
            )
        current = updated
    numpy.testing.assert_allclose(got, current, rtol=1e-12, atol=1e-12)
    numpy.testing.assert_array_equal(fortran_mirror(inputs["u"]), inputs["u"])
