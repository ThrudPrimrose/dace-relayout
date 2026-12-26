# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Zip and unzip on SDFGs, each the other's inverse: arrays of one element type are stacked along a new
dimension of one array (last: AoS, first: SoA, or a layout places it), reductions into a zipped field keep
accumulating, an array of a small constant extent unzips into one array per index, and an outer rank zips a
block record (one array member per source with a shape suffix beyond the common outer shape, one scalar member
per source without one) that a later unzip splits into independent arrays."""

import os
import subprocess
import sys

import warnings

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import LoopRegion
from tests.conftest import variant
from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.sdfg.common import LayoutError
from relayout.passes.sdfg.relayout_array import relayout_array
from relayout.passes.sdfg.unzip_array import trip_count, unzip_array
from relayout.passes.sdfg.zip_arrays import zip_arrays
from relayout.ops import ArraySpec, Block, Permute, run
from relayout.requests import parse_requests

N = dace.symbol("N")
M = dace.symbol("M")
KRED = 5
#: How dace spells the block count ``(N + 3) // 4``: ``__int_floor`` before 1.2.0, ``py_floor`` from there on.
FLOOR = str(dace.symbolic.pystr_to_symbolic("(N + 3) // 4")).partition("(")[0]
BZ, BY, BX, Z, Y, X = (dace.symbol(s) for s in ("BZ", "BY", "BX", "Z", "Y", "X"))


def blocked_sdfg(name: str) -> dace.SDFG:
    """An empty SDFG that declares the block grid and tile symbols its arrays use."""
    sdfg = dace.SDFG(name)
    for extent in (BZ, BY, BX, Z, Y, X):
        sdfg.add_symbol(extent.name, extent.dtype)
    return sdfg


@dace.program
def madd(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        C[i, j] = 0.5 * (A[i, j] + B[i, j])


@dace.program
def two_writes(A: dace.float32[N], B: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        A[i] = 1.0
        B[i] = 2.0


def test_a_refused_struct_zip_leaves_the_sdfg_unchanged() -> None:
    """Two members written in one state would race on one struct element: the zip is refused before it adds
    the struct array, so a retry under the same name does not fail on a stray descriptor."""
    sdfg = two_writes.to_sdfg(simplify=True)
    before = set(sdfg.arrays)
    with pytest.raises(LayoutError, match="in one state"):
        zip_arrays(sdfg, ["A", "B"], "Z")
    assert set(sdfg.arrays) == before


@dace.program
def dual_reduce(x: dace.float64[N], acc0: dace.float64[N], acc1: dace.float64[N]) -> None:
    for i, j in dace.map[0:N, 0:KRED]:
        acc0[i] += x[i]
        acc1[i] += x[i] * 2.0


def test_zipped_fields_are_one_array_in_either_order() -> None:
    a, b = np.random.default_rng(0).random((2, 6, 6))
    for order in ("aos", "soa", "stacked_first"):
        sdfg = madd.to_sdfg(simplify=True)
        variant(sdfg, order)
        zip_arrays(sdfg, ["A", "B"], "Z", 0 if order == "stacked_first" else None)
        expected = ["2", "N", "N"] if order == "stacked_first" else ["N", "N", "2"]
        assert [str(s) for s in sdfg.arrays["Z"].shape] == expected
        if order == "soa":
            soa = run([Permute("A", ("i2", "i0", "i1"))], [ArraySpec("A", 3)], (), "ops").layout("A", ["N", "N", "2"])
            relayout_array(sdfg, "Z", soa)
            assert [str(s) for s in sdfg.arrays["Z"].shape] == ["2", "N", "N"]
        sdfg.validate()
        c = np.zeros((6, 6))
        sdfg(A=a.copy(), B=b.copy(), C=c, N=6)
        np.testing.assert_allclose(c, 0.5 * (a + b))


@dace.program
def mixed(A: dace.float32[N, N], B: dace.float64[N, N], C: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        C[i, j] = A[i, j] + B[i, j]
    for i, j in dace.map[0:N, 0:N]:
        B[i, j] = 2.0 * C[i, j]


def test_arrays_of_different_element_types_zip_into_a_struct() -> None:
    """A (fp32) and B (fp64) become one array of structs; B is read in one state and written in the next."""
    sdfg = mixed.to_sdfg(simplify=True)
    variant(sdfg, "struct")
    zip_arrays(sdfg, ["A", "B"], "Z")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # ensure copy-in states do not read uninitialized struct elements
        sdfg.validate()
    assert isinstance(sdfg.arrays["Z"].dtype, dace.struct) and [str(s) for s in sdfg.arrays["Z"].shape] == ["N", "N"]
    rng = np.random.default_rng(9)
    a, b = rng.random((4, 4)).astype(np.float32), rng.random((4, 4))
    want_c = a.astype(np.float64) + b
    c = np.zeros((4, 4))
    got_b = b.copy()
    sdfg(A=a.copy(), B=got_b, C=c, N=4)
    np.testing.assert_allclose(c, want_c)
    np.testing.assert_allclose(got_b, 2.0 * want_c)


def test_a_reduction_into_zipped_fields_keeps_accumulating() -> None:
    sdfg = dual_reduce.to_sdfg(simplify=True)
    variant(sdfg, "zipped")
    zip_arrays(sdfg, ["acc0", "acc1"], "acc")
    x = np.random.default_rng(1).random(7)
    acc0, acc1 = np.ones(7), np.ones(7)
    sdfg(x=x, acc0=acc0, acc1=acc1, N=7)
    np.testing.assert_allclose(acc0, 1 + KRED * x)
    np.testing.assert_allclose(acc1, 1 + 2 * KRED * x)


NCLV = 3


@dace.program
def species_sum(q: dace.float64[NCLV, N], out: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        out[i] = q[0, i] + 2.0 * q[1, i] + 3.0 * q[2, i]


@dace.program
def species_loop(q: dace.float64[NCLV, N], out: dace.float64[N]) -> None:
    for s in range(NCLV):
        for i in dace.map[0:N]:
            out[i] = out[i] + (s + 1.0) * q[s, i]


K = dace.symbol("K")


@dace.program
def species_pick(q: dace.float64[NCLV, N], out: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        out[i] = q[K, i]


def test_unzip_splits_an_array_along_a_small_dimension() -> None:
    """One array per species, also when a loop walks the species (it is unrolled)."""
    q = np.random.default_rng(2).random((NCLV, 5))
    for program in (species_sum, species_loop):
        sdfg = program.to_sdfg(simplify=True)
        variant(sdfg, "split")
        unzip_array(sdfg, "q", ["q_rain", "q_ice", "q_snow"], 0)
        assert {"q_rain", "q_ice", "q_snow"} <= set(sdfg.arrays)
        sdfg.validate()
        out = np.zeros(5)
        sdfg(q=q.copy(), out=out, N=5)
        np.testing.assert_allclose(out, q[0] + 2 * q[1] + 3 * q[2])


def test_a_request_zips_then_lays_out() -> None:
    """The JSON an agent sends: zip A and B (AoS), then permute the field outermost (SoA)."""
    request = parse_requests(
        {
            "operations": [
                {"action": "zip", "arrays": ["A", "B"], "into": "Z"},
                {"action": "permute", "array": "Z", "order": ["i2", "i0", "i1"]},
            ]
        }
    )
    sdfg = madd.to_sdfg(simplify=True)
    variant(sdfg, "request")
    assert apply_requests(sdfg, request) == {"Z": "Z"}
    a, b = np.random.default_rng(3).random((2, 4, 4))
    c = np.zeros((4, 4))
    sdfg(A=a.copy(), B=b.copy(), C=c, N=4)
    np.testing.assert_allclose(c, 0.5 * (a + b))


def test_a_request_zips_along_a_dimension_and_unzips_back() -> None:
    """zip with dim stacks the fields first; the unzip that names no dim splits along that same dimension."""
    request = parse_requests(
        {
            "operations": [
                {"action": "zip", "arrays": ["A", "B"], "into": "Z", "dim": 0},
                {"action": "unzip", "array": "Z", "into": ["A2", "B2"]},
            ]
        }
    )
    sdfg = madd.to_sdfg(simplify=True)
    variant(sdfg, "zip_unzip")
    apply_requests(sdfg, request)
    assert {"A2", "B2"} <= set(sdfg.arrays) and "Z" not in sdfg.arrays
    a, b = np.random.default_rng(5).random((2, 4, 4))
    c = np.zeros((4, 4))
    sdfg(A=a.copy(), B=b.copy(), C=c, N=4)
    np.testing.assert_allclose(c, 0.5 * (a + b))


def test_a_data_dependent_index_selects_among_the_parts() -> None:
    """``q[K, i]`` with K known only at run time: the tasklet reads every part and picks the one K names."""
    sdfg = species_pick.to_sdfg(simplify=True)
    variant(sdfg, "pick")
    unzip_array(sdfg, "q", ["a", "b", "c"], 0)
    sdfg.validate()
    q = np.random.default_rng(6).random((NCLV, 5))
    for k in range(NCLV):
        out = np.zeros(5)
        sdfg(q=q.copy(), out=out, N=5, K=k)
        np.testing.assert_allclose(out, q[k])


@dace.program
def species_put(q: dace.float64[NCLV, N], x: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        q[K, i] = x[i] * 2.0


def test_a_data_dependent_write_stores_into_the_part_it_names() -> None:
    sdfg = species_put.to_sdfg(simplify=True)
    variant(sdfg, "put")
    unzip_array(sdfg, "q", ["a", "b", "c"], 0)
    sdfg.validate()
    x = np.random.default_rng(7).random(5)
    q = np.zeros((NCLV, 5))
    sdfg(q=q, x=x, N=5, K=1)
    np.testing.assert_allclose(q, np.stack([np.zeros(5), 2 * x, np.zeros(5)]))


def blocked_add() -> dace.SDFG:
    """values, one int32 tile per block, and scale, one float64 scalar per block, added into out."""
    sdfg = blocked_sdfg("blocked_add")
    sdfg.add_array("values", [BZ, BY, BX, Z, Y, X], dace.int32)
    sdfg.add_array("scale", [BZ, BY, BX], dace.float64)
    sdfg.add_array("out", [BZ, BY, BX, Z, Y, X], dace.float64)
    state = sdfg.add_state("add")
    entry, exit_ = state.add_map("add", {"bz": "0:BZ", "by": "0:BY", "bx": "0:BX", "z": "0:Z", "y": "0:Y", "x": "0:X"})
    tasklet = state.add_tasklet("add", {"__v": None, "__s": None}, {"__o": None}, "__o = __v + __s")
    state.add_memlet_path(
        state.add_read("values"), entry, tasklet, dst_conn="__v", memlet=dace.Memlet("values[bz, by, bx, z, y, x]")
    )
    state.add_memlet_path(
        state.add_read("scale"), entry, tasklet, dst_conn="__s", memlet=dace.Memlet("scale[bz, by, bx]")
    )
    state.add_memlet_path(
        tasklet, exit_, state.add_write("out"), src_conn="__o", memlet=dace.Memlet("out[bz, by, bx, z, y, x]")
    )
    return sdfg


def test_a_block_record_zips_and_unzips_into_independent_arrays() -> None:
    """One record per block: values keeps its tile as an array member of the record, scale stays one
    scalar member per block (not one scalar per value), and the unzip splits the record into independent
    arrays of exactly the common outer shape plus the member's own, the outer shape alone for the scalar.
    Adjacent blocks carry different scalars, and one scalar is shared by the whole tile of values in its
    block. The record is eliminated before code generation; no whole record is read or written."""
    sdfg = blocked_add()
    zip_arrays(sdfg, ["values", "scale"], "records", outer_rank=3)
    record = sdfg.arrays["records"]
    assert isinstance(record, dace.data.ContainerArray) and isinstance(record.stype, dace.data.Structure)
    assert [str(s) for s in record.shape] == ["BZ", "BY", "BX"]  # one record per block element
    members = record.stype.members
    assert list(members) == ["values", "scale"]  # one member per source, named after it
    assert isinstance(members["values"], dace.data.Array) and members["values"].dtype == dace.int32
    assert [str(s) for s in members["values"].shape] == ["Z", "Y", "X"]  # the tile, the suffix beyond the outer rank
    assert isinstance(members["scale"], dace.data.Scalar) and members["scale"].dtype == dace.float64
    assert "values" in sdfg.arrays and "scale" in sdfg.arrays  # arguments keep their descriptors
    sdfg.validate()
    unzip_array(sdfg, "records", ["values_soa", "scale_soa"])
    assert "records" not in sdfg.arrays  # the record is eliminated before code generation
    assert [str(s) for s in sdfg.arrays["values_soa"].shape] == ["BZ", "BY", "BX", "Z", "Y", "X"]  # grid + tile
    assert [str(s) for s in sdfg.arrays["scale_soa"].shape] == ["BZ", "BY", "BX"]  # the grid alone
    for state in sdfg.states():  # no view of the record, no whole-record tasklet access
        assert all(node.data != "records" for node in state.data_nodes())
        for node in state.nodes():
            if isinstance(node, dace.nodes.Tasklet):
                assert "records" not in node.code.as_string
    sdfg.validate()
    bz, by, bx, z, y, x = 2, 3, 4, 5, 6, 7
    values = np.arange(bz * by * bx * z * y * x, dtype=np.int32).reshape(bz, by, bx, z, y, x)
    scale = np.arange(bz * by * bx, dtype=np.float64).reshape(bz, by, bx)  # adjacent blocks differ
    out = np.zeros((bz, by, bx, z, y, x))
    sdfg(values=values.copy(), scale=scale.copy(), out=out, BZ=bz, BY=by, BX=bx, Z=z, Y=y, X=x)
    np.testing.assert_allclose(out, values + scale[..., None, None, None])


def flat_pointwise() -> dace.SDFG:
    """B[i] = A[i] * 0.5 over one flat map of N points: the minimal read-one-array, write-one-array
    program the composed-lane regressions tile, zip and unzip."""
    sdfg = dace.SDFG("flat_pointwise")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", (N,), dace.float64)
    sdfg.add_array("B", (N,), dace.float64)
    state = sdfg.add_state("compute")
    entry, exit_ = state.add_map("points", {"i": "0:N"})
    tasklet = state.add_tasklet("scale", {"inp"}, {"out"}, "out = inp * 0.5")
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit_.add_in_connector("IN_B")
    exit_.add_out_connector("OUT_B")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:N]"))
    state.add_edge(entry, "OUT_A", tasklet, "inp", dace.Memlet("A[i]"))
    state.add_edge(tasklet, "out", exit_, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(exit_, "OUT_B", state.add_write("B"), None, dace.Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


def plane_pointwise() -> dace.SDFG:
    """B[i, j] = A[i, j] * 0.5 over one map of N x M points, each index composing its own block and
    lane: the rank-2 member of the record the composed-lane regressions split."""
    sdfg = dace.SDFG("plane_pointwise")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", (N, M), dace.float64)
    sdfg.add_array("B", (N, M), dace.float64)
    state = sdfg.add_state("compute")
    entry, exit_ = state.add_map("points", {"i": "0:N", "j": "0:M"})
    tasklet = state.add_tasklet("scale", {"inp"}, {"out"}, "out = inp * 0.5")
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit_.add_in_connector("IN_B")
    exit_.add_out_connector("OUT_B")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:N, 0:M]"))
    state.add_edge(entry, "OUT_A", tasklet, "inp", dace.Memlet("A[i, j]"))
    state.add_edge(tasklet, "out", exit_, "IN_B", dace.Memlet("B[i, j]"))
    state.add_edge(exit_, "OUT_B", state.add_write("B"), None, dace.Memlet("B[0:N, 0:M]"))
    sdfg.validate()
    return sdfg


@pytest.mark.extended
def test_a_composed_cmod_lane_zips_and_unzips_into_independent_arrays() -> None:
    """One record per block over a lane composed of a block index and a lane index, both spelled as
    calls: the zip takes the block index into the record element and spells the lane CMod(i, 4), one
    index of the rank-1 values member that holds a comma, into the tasklet's member access, and the
    unzip splits the record into independent arrays of exactly the common outer shape plus the
    member's own for the values, the outer shape alone for the scalar. The record is eliminated
    before code generation; no whole record is read or written."""
    sdfg = flat_pointwise()
    for name in ("A", "B"):
        layout = run(
            [Block(name, "i0", "4", ("xb", "xi")), Permute(name, ("xb", "xi"))],
            [ArraySpec(name, 1)],
            (),
            "ops",
        ).layout(name, ["N"])
        relayout_array(sdfg, name, layout, convert=False)
    for name in ("A", "B"):
        sdfg.arrays[name].transient = True
        sdfg.add_array(f"{name}_scale", (f"{FLOOR}(N + 3, 4)",), dace.float64, transient=True)
        zip_arrays(sdfg, [name, f"{name}_scale"], f"{name}_record", outer_rank=1)
    record = sdfg.arrays["A_record"]
    assert isinstance(record, dace.data.ContainerArray) and isinstance(record.stype, dace.data.Structure)
    assert [str(s) for s in record.shape] == [f"{FLOOR}(N + 3, 4)"]  # one record per block
    assert list(record.stype.members) == ["A", "A_scale"]  # one member per source, named after it
    assert [str(s) for s in record.stype.members["A"].shape] == ["4"]  # the lane, beyond the outer rank
    assert isinstance(record.stype.members["A_scale"], dace.data.Scalar)
    for name in ("A", "B"):
        unzip_array(sdfg, f"{name}_record", [f"{name}_values", f"{name}_scales"])
    assert "A_record" not in sdfg.arrays and "B_record" not in sdfg.arrays  # eliminated before codegen
    assert "A" not in sdfg.arrays and "B" not in sdfg.arrays  # the transients were absorbed
    assert [str(s) for s in sdfg.arrays["A_values"].shape] == [f"{FLOOR}(N + 3, 4)", "4"]  # grid+lane
    assert [str(s) for s in sdfg.arrays["A_scales"].shape] == [f"{FLOOR}(N + 3, 4)"]  # grid alone
    assert [str(s) for s in sdfg.arrays["B_values"].shape] == [f"{FLOOR}(N + 3, 4)", "4"]
    assert [str(s) for s in sdfg.arrays["B_scales"].shape] == [f"{FLOOR}(N + 3, 4)"]
    state = next(sdfg.states())
    tasklet = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet))
    assert tasklet.code.as_string == "inp = inp__z\nout = (inp * 0.5)\nout__z = out"  # no member access
    spellings = {f"{e.data.data}[{e.data.subset}]" for e in state.edges() if isinstance(e.data, dace.Memlet)}
    assert spellings == {
        f"A_values[0:{FLOOR}(N + 3, 4), 0:4]",
        f"A_values[{FLOOR}(i, 4), CMod(i, 4)]",  # the composed lane: block then lane
        f"B_values[0:{FLOOR}(N + 3, 4), 0:4]",
        f"B_values[{FLOOR}(i, 4), CMod(i, 4)]",
    }
    for desc in sdfg.arrays.values():
        desc.transient = False  # the split arrays become the program's arguments
    sdfg.validate()
    n, blocks = 9, 3
    a = np.arange(blocks * 4, dtype=np.float64).reshape(blocks, 4)
    b = np.zeros_like(a)
    sdfg(A_values=a.copy(), B_values=b, A_scales=np.ones(blocks), B_scales=np.ones(blocks), N=n)
    expected = np.zeros_like(a)  # b starts empty; only the i < n cells are written
    for i in range(n):
        expected[i // 4, i % 4] = a[i // 4, i % 4] * 0.5
    np.testing.assert_allclose(b, expected)


@pytest.mark.extended
def test_two_composed_lanes_split_a_rank_2_member() -> None:
    """One record per block pair over two lanes spelled as calls: each of the two map indices
    composes its own block index and lane index, the zip takes the block pair into the record
    element and spells the lane pair CMod(i, 4), CMod(j, 2), two indices of the rank-2 values member
    that each hold a comma, into the tasklet's member access, and the unzip splits the record into
    independent arrays of exactly the common outer shape plus the member's own for the values, the
    outer shape alone for the scalar. The record is eliminated before code generation; no whole
    record is read or written."""
    sdfg = plane_pointwise()
    for name in ("A", "B"):
        layout = run(
            [
                Block(name, "i0", "4", ("ib", "il")),
                Block(name, "i1", "2", ("jb", "jl")),
                Permute(name, ("ib", "jb", "il", "jl")),
            ],
            [ArraySpec(name, 2)],
            (),
            "ops",
        ).layout(name, ["N", "M"])
        relayout_array(sdfg, name, layout, convert=False)
    for name in ("A", "B"):
        sdfg.arrays[name].transient = True
        outer = (f"{FLOOR}(N + 3, 4)", f"{FLOOR}(M + 1, 2)")
        sdfg.add_array(f"{name}_scale", outer, dace.float64, transient=True)
        zip_arrays(sdfg, [name, f"{name}_scale"], f"{name}_record", outer_rank=2)
    record = sdfg.arrays["A_record"]
    assert isinstance(record, dace.data.ContainerArray) and isinstance(record.stype, dace.data.Structure)
    assert [str(s) for s in record.shape] == [f"{FLOOR}(N + 3, 4)", f"{FLOOR}(M + 1, 2)"]  # blocks
    assert list(record.stype.members) == ["A", "A_scale"]  # one member per source, named after it
    assert [str(s) for s in record.stype.members["A"].shape] == ["4", "2"]  # the lane pair, beyond the rank
    assert isinstance(record.stype.members["A_scale"], dace.data.Scalar)
    for name in ("A", "B"):
        unzip_array(sdfg, f"{name}_record", [f"{name}_values", f"{name}_scales"])
    assert "A_record" not in sdfg.arrays and "B_record" not in sdfg.arrays  # eliminated before codegen
    assert "A" not in sdfg.arrays and "B" not in sdfg.arrays  # the transients were absorbed
    assert [str(s) for s in sdfg.arrays["A_values"].shape] == [
        f"{FLOOR}(N + 3, 4)",
        f"{FLOOR}(M + 1, 2)",
        "4",
        "2",
    ]  # grid + lane pair
    assert [str(s) for s in sdfg.arrays["A_scales"].shape] == [
        f"{FLOOR}(N + 3, 4)",
        f"{FLOOR}(M + 1, 2)",
    ]  # the grid alone
    assert [str(s) for s in sdfg.arrays["B_values"].shape] == [
        f"{FLOOR}(N + 3, 4)",
        f"{FLOOR}(M + 1, 2)",
        "4",
        "2",
    ]
    assert [str(s) for s in sdfg.arrays["B_scales"].shape] == [
        f"{FLOOR}(N + 3, 4)",
        f"{FLOOR}(M + 1, 2)",
    ]
    state = next(sdfg.states())
    tasklet = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet))
    assert tasklet.code.as_string == "inp = inp__z\nout = (inp * 0.5)\nout__z = out"  # no member access
    spellings = {f"{e.data.data}[{e.data.subset}]" for e in state.edges() if isinstance(e.data, dace.Memlet)}
    assert spellings == {
        f"A_values[0:{FLOOR}(N + 3, 4), 0:{FLOOR}(M + 1, 2), 0:4, 0:2]",
        f"A_values[{FLOOR}(i, 4), {FLOOR}(j, 2), CMod(i, 4), CMod(j, 2)]",  # both composed lanes
        f"B_values[0:{FLOOR}(N + 3, 4), 0:{FLOOR}(M + 1, 2), 0:4, 0:2]",
        f"B_values[{FLOOR}(i, 4), {FLOOR}(j, 2), CMod(i, 4), CMod(j, 2)]",
    }
    for desc in sdfg.arrays.values():
        desc.transient = False  # the split arrays become the program's arguments
    sdfg.validate()
    n, m, blocks_i, blocks_j = 5, 7, 2, 4
    a = np.arange(blocks_i * 4 * blocks_j * 2, dtype=np.float64).reshape(blocks_i, 4, blocks_j, 2)
    b = np.zeros_like(a)
    sdfg(
        A_values=a.copy(),
        B_values=b,
        A_scales=np.ones((blocks_i, blocks_j)),
        B_scales=np.ones((blocks_i, blocks_j)),
        N=n,
        M=m,
    )
    expected = np.zeros_like(a)  # b starts empty; only the (i, j) < (n, m) cells are written
    for i in range(n):
        for j in range(m):
            expected[i // 4, j // 2, i % 4, j % 2] = a[i // 4, j // 2, i % 4, j % 2] * 0.5
    np.testing.assert_allclose(b, expected)


@pytest.mark.extended
def test_an_int_floor_lane_zips_and_unzips_into_independent_arrays() -> None:
    """One record per lane element over a block index spelled as a call: the layout orders the lane
    before the block, so the zip takes the lane index into the record element and spells the block
    index i // 4, one index of the rank-1 values member that holds a comma, into the
    tasklet's member access, and the unzip splits the record into independent arrays of exactly the
    lane extent plus the member's own for the values, the lane extent alone for the scalar. The
    record is eliminated before code generation; no whole record is read or written."""
    sdfg = flat_pointwise()
    for name in ("A", "B"):
        layout = run(
            [Block(name, "i0", "4", ("xb", "xi")), Permute(name, ("xi", "xb"))],
            [ArraySpec(name, 1)],
            (),
            "ops",
        ).layout(name, ["N"])
        relayout_array(sdfg, name, layout, convert=False)
    for name in ("A", "B"):
        sdfg.arrays[name].transient = True
        sdfg.add_array(f"{name}_scale", ("4",), dace.float64, transient=True)
        zip_arrays(sdfg, [name, f"{name}_scale"], f"{name}_record", outer_rank=1)
    record = sdfg.arrays["A_record"]
    assert isinstance(record, dace.data.ContainerArray) and isinstance(record.stype, dace.data.Structure)
    assert [str(s) for s in record.shape] == ["4"]  # one record per lane element
    assert list(record.stype.members) == ["A", "A_scale"]  # one member per source, named after it
    assert [str(s) for s in record.stype.members["A"].shape] == [
        f"{FLOOR}(N + 3, 4)"
    ]  # the blocks, beyond the outer rank
    assert isinstance(record.stype.members["A_scale"], dace.data.Scalar)
    for name in ("A", "B"):
        unzip_array(sdfg, f"{name}_record", [f"{name}_values", f"{name}_scales"])
    assert "A_record" not in sdfg.arrays and "B_record" not in sdfg.arrays  # eliminated before codegen
    assert "A" not in sdfg.arrays and "B" not in sdfg.arrays  # the transients were absorbed
    assert [str(s) for s in sdfg.arrays["A_values"].shape] == ["4", f"{FLOOR}(N + 3, 4)"]  # lane+blocks
    assert [str(s) for s in sdfg.arrays["A_scales"].shape] == ["4"]  # the lane extent alone
    assert [str(s) for s in sdfg.arrays["B_values"].shape] == ["4", f"{FLOOR}(N + 3, 4)"]
    assert [str(s) for s in sdfg.arrays["B_scales"].shape] == ["4"]
    state = next(sdfg.states())
    tasklet = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet))
    assert tasklet.code.as_string == "inp = inp__z\nout = (inp * 0.5)\nout__z = out"  # no member access
    spellings = {f"{e.data.data}[{e.data.subset}]" for e in state.edges() if isinstance(e.data, dace.Memlet)}
    assert spellings == {
        f"A_values[0:4, 0:{FLOOR}(N + 3, 4)]",
        f"A_values[CMod(i, 4), {FLOOR}(i, 4)]",  # the composed lane: lane then block
        f"B_values[0:4, 0:{FLOOR}(N + 3, 4)]",
        f"B_values[CMod(i, 4), {FLOOR}(i, 4)]",
    }
    for desc in sdfg.arrays.values():
        desc.transient = False  # the split arrays become the program's arguments
    sdfg.validate()
    n, blocks = 9, 3
    a = np.arange(4 * blocks, dtype=np.float64).reshape(4, blocks)
    b = np.zeros_like(a)
    sdfg(A_values=a.copy(), B_values=b, A_scales=np.ones(4), B_scales=np.ones(4), N=n)
    expected = np.zeros_like(a)  # b starts empty; only the i < n cells are written
    for i in range(n):
        expected[i % 4, i // 4] = a[i % 4, i // 4] * 0.5
    np.testing.assert_allclose(b, expected)


def one_state_flow() -> dace.SDFG:
    """values and scale as transients: one producer state fills both (two members of one record
    element), a consumer reads them back, so both members are stored in one state."""
    sdfg = blocked_sdfg("one_state_flow")
    sdfg.add_array("src", [BZ, BY, BX, Z, Y, X], dace.int32)
    sdfg.add_array("out", [BZ, BY, BX, Z, Y, X], dace.float64)
    sdfg.add_transient("values", [BZ, BY, BX, Z, Y, X], dace.int32)
    sdfg.add_transient("scale", [BZ, BY, BX], dace.float64)
    produce = sdfg.add_state("produce")
    fill, fexit = produce.add_map("p6", {"bz": "0:BZ", "by": "0:BY", "bx": "0:BX", "z": "0:Z", "y": "0:Y", "x": "0:X"})
    filler = produce.add_tasklet("fill_v", {"__i"}, {"__v"}, "__v = __i")
    produce.add_memlet_path(
        produce.add_read("src"), fill, filler, dst_conn="__i", memlet=dace.Memlet("src[bz, by, bx, z, y, x]")
    )
    produce.add_memlet_path(
        filler, fexit, produce.add_write("values"), src_conn="__v", memlet=dace.Memlet("values[bz, by, bx, z, y, x]")
    )
    outer, oexit = produce.add_map("p3", {"bz": "0:BZ", "by": "0:BY", "bx": "0:BX"})
    scaler = produce.add_tasklet("fill_s", {"__i0"}, {"__s"}, "__s = __i0 * 0.5")
    produce.add_memlet_path(
        produce.add_read("src"), outer, scaler, dst_conn="__i0", memlet=dace.Memlet("src[bz, by, bx, 0, 0, 0]")
    )
    produce.add_memlet_path(
        scaler, oexit, produce.add_write("scale"), src_conn="__s", memlet=dace.Memlet("scale[bz, by, bx]")
    )
    consume = sdfg.add_state_after(produce, "consume")
    centry, cexit = consume.add_map("c", {"bz": "0:BZ", "by": "0:BY", "bx": "0:BX", "z": "0:Z", "y": "0:Y", "x": "0:X"})
    user = consume.add_tasklet("use", {"__v": None, "__s": None}, {"__o": None}, "__o = __v + __s")
    consume.add_memlet_path(
        consume.add_read("values"), centry, user, dst_conn="__v", memlet=dace.Memlet("values[bz, by, bx, z, y, x]")
    )
    consume.add_memlet_path(
        consume.add_read("scale"), centry, user, dst_conn="__s", memlet=dace.Memlet("scale[bz, by, bx]")
    )
    consume.add_memlet_path(
        user, cexit, consume.add_write("out"), src_conn="__o", memlet=dace.Memlet("out[bz, by, bx, z, y, x]")
    )
    return sdfg


def test_values_and_scale_stored_in_one_state_stay_independent_after_the_split() -> None:
    """A producer fills values and scale in one state and a consumer reads both back: the record's
    members are written through one record element but no whole record is read or written, so after the
    unzip the two stores are independent arrays and cannot race on one record element."""
    sdfg = one_state_flow()
    zip_arrays(sdfg, ["values", "scale"], "records", outer_rank=3)
    assert "values" not in sdfg.arrays and "scale" not in sdfg.arrays  # transients are absorbed into the record
    sdfg.validate()
    unzip_array(sdfg, "records", ["values_soa", "scale_soa"])
    assert "records" not in sdfg.arrays
    assert [str(s) for s in sdfg.arrays["scale_soa"].shape] == ["BZ", "BY", "BX"]
    sdfg.validate()
    bz, by, bx, z, y, x = 2, 3, 4, 5, 6, 7
    src = np.random.default_rng(3).integers(-50, 50, (bz, by, bx, z, y, x)).astype(np.int32)
    out = np.zeros((bz, by, bx, z, y, x))
    sdfg(src=src, out=out, BZ=bz, BY=by, BX=bx, Z=z, Y=y, X=x)
    np.testing.assert_allclose(out, src + 0.5 * src[:, :, :, 0, 0, 0][..., None, None, None])


def test_a_cpp_block_record_round_trip_executes() -> None:
    """C++ tasklets keep their scalar locals through record zipping and the independent-array split."""
    sdfg = blocked_add()
    variant(sdfg, "cpp_record")
    state = next(sdfg.states())
    tasklet = next(node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet))
    tasklet.code = CodeBlock("__o = static_cast<double>(__v) + __s;", dace.Language.CPP)
    zip_arrays(sdfg, ["values", "scale", "out"], "records", outer_rank=3)
    unzip_array(sdfg, "records", ["values_soa", "scale_soa", "out_soa"])
    code = tasklet.code.as_string
    assert tasklet.language is dace.Language.CPP
    assert "__v__z.values" not in code and "__s__z.scale" not in code and "__o__z.out" not in code
    assert "const int __v = __v__z;" in code
    assert "const double __s = __s__z;" in code
    assert "double __o;" in code
    assert code.index("__v = __v__z;") < code.index("__o =")
    assert code.index("__s = __s__z;") < code.index("__o =")
    assert code.index("__o =") < code.rindex("__o__z = __o;")

    shape = (2, 3, 4, 1, 2, 3)
    rng = np.random.default_rng(31)
    values = rng.integers(-50, 50, shape).astype(np.int32)
    scale = rng.random(shape[:3])
    out = np.zeros(shape)
    sdfg(values=values, scale=scale, out=out, **dict(zip(("BZ", "BY", "BX", "Z", "Y", "X"), shape, strict=True)))
    np.testing.assert_allclose(out, values + scale[..., None, None, None])


def blocked_reduce() -> dace.SDFG:
    """values, one int32 tile per block, reduced over the tile into scale, one float64 scalar per
    block (a WCR into one member)."""
    sdfg = blocked_sdfg("blocked_reduce")
    sdfg.add_array("values", [BZ, BY, BX, Z, Y, X], dace.int32)
    sdfg.add_array("scale", [BZ, BY, BX], dace.float64)
    state = sdfg.add_state("reduce")
    entry, exit_ = state.add_map("r", {"bz": "0:BZ", "by": "0:BY", "bx": "0:BX", "z": "0:Z", "y": "0:Y", "x": "0:X"})
    tasklet = state.add_tasklet("sum", {"__v"}, {"__s"}, "__s = __v")
    state.add_memlet_path(
        state.add_read("values"), entry, tasklet, dst_conn="__v", memlet=dace.Memlet("values[bz, by, bx, z, y, x]")
    )
    state.add_memlet_path(
        tasklet,
        exit_,
        state.add_write("scale"),
        src_conn="__s",
        memlet=dace.Memlet("scale[bz, by, bx]", wcr="lambda a, b: a + b"),
    )
    return sdfg


def test_a_reduction_into_one_member_is_refused_without_mutation() -> None:
    """A WCR into one member of one record element would race on that element: the record's members are
    written through one record element, so a reduction is refused before anything changes, exactly as
    the struct path refuses it."""
    sdfg = blocked_reduce()
    before = sdfg.to_json()
    with pytest.raises(LayoutError, match="reduction"):
        zip_arrays(sdfg, ["values", "scale"], "records", outer_rank=3)
    assert sdfg.to_json() == before


def blocked_copy() -> dace.SDFG:
    """values and scale of one shape joined by a direct copy of one element, no tasklet in between."""
    sdfg = blocked_sdfg("blocked_copy")
    sdfg.add_array("values", [BZ, BY, BX, Z, Y, X], dace.int32)
    sdfg.add_array("scale", [BZ, BY, BX, Z, Y, X], dace.float64)
    state = sdfg.add_state("copy", is_start_block=True)
    state.add_edge(
        state.add_read("values"), None, state.add_write("scale"), None, dace.Memlet("values[0, 0, 0, 0, 0, 0]")
    )
    return sdfg


def test_a_plain_copy_between_the_sources_is_refused_without_mutation() -> None:
    """A plain copy between two zipped sources carries no tasklet to hang the member access on: the
    record path expresses member accesses only at tasklet connectors, and the copy's far side would
    widen into a whole record, so the copy is refused before anything changes."""
    sdfg = blocked_copy()
    before = sdfg.to_json()
    with pytest.raises(LayoutError, match="no tasklet"):
        zip_arrays(sdfg, ["values", "scale"], "records", outer_rank=3)
    assert sdfg.to_json() == before


@pytest.mark.parametrize(
    ("offense", "outer_rank"),
    [
        ("a range of values", 3),
        ("a nested SDFG use", 3),
        ("an interstate read", 3),
        ("another subset of values", 3),
        ("a taken record name", 3),
        ("an outer rank beyond a source", 7),
    ],
)
def test_an_unsupported_record_use_is_refused_without_mutation(offense: str, outer_rank: int) -> None:
    """The refusal families (range, nested, interstate, view, name, outer rank) raise by name and leave the
    SDFG structurally unchanged: the preflight refuses before anything changes."""
    sdfg = blocked_add()
    state = next(sdfg.states())
    if offense == "a range of values":
        tasklet = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet))
        edge = next(e for e in state.in_edges(tasklet) if e.dst_conn == "__v")
        edge.data.subset = dace.subsets.Range(
            [(0, "BZ", 1), ("by", "by", 1), ("bx", "bx", 1), ("z", "z", 1), ("y", "y", 1), ("x", "x", 1)]
        )
    elif offense == "a nested SDFG use":
        inner = blocked_sdfg("inner")
        inner.add_array("values", [BZ, BY, BX, Z, Y, X], dace.int32)
        nested = state.add_nested_sdfg(inner, {"values"}, set())
        state.add_edge(state.add_read("values"), None, nested, "values", dace.Memlet("values[0, 0, 0, 0, 0, 0]"))
    elif offense == "an interstate read":
        second = sdfg.add_state("after")
        sdfg.add_edge(state, second, dace.InterstateEdge(assignments={"picked": "values[0, 0, 0, 0, 0, 0]"}))
    elif offense == "another subset of values":
        tasklet = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet))
        edge = next(e for e in state.in_edges(tasklet) if e.dst_conn == "__v")
        assert isinstance(edge.data.subset, dace.subsets.Range)  # the memlet's own subset: a real one, not missing
        edge.data.other_subset = dace.subsets.Range([(0, 0, 1)] * len(edge.data.subset))
    elif offense == "a taken record name":
        sdfg.add_array("records", [BZ, BY, BX], dace.int32)
    else:
        assert offense == "an outer rank beyond a source"  # the rank alone offends
    before = sdfg.to_json()
    with pytest.raises(LayoutError):
        zip_arrays(sdfg, ["values", "scale"], "records", outer_rank=outer_rank)
    assert sdfg.to_json() == before


def test_an_unsupported_record_split_is_refused_without_mutation() -> None:
    """A record formed by a legitimate zip, then an unzip that names the wrong number of parts, one part
    twice, or a part an existing array owns: each is refused by name and the SDFG keeps its record."""
    sdfg = blocked_add()
    zip_arrays(sdfg, ["values", "scale"], "records", outer_rank=3)
    before = sdfg.to_json()
    for into, pattern in (
        (["values_soa"], "one array per member"),
        (["values_soa", "values_soa"], "name one member twice"),
        (["scale", "out_soa"], "names an existing array"),
    ):
        with pytest.raises(LayoutError, match=pattern):
            unzip_array(sdfg, "records", into)
    assert sdfg.to_json() == before


def test_a_nontransient_record_split_is_refused_without_mutation() -> None:
    """The record path owns no interface conversions; an outside non-transient record is refused."""
    sdfg = blocked_add()
    zip_arrays(sdfg, ["values", "scale"], "records", outer_rank=3)
    sdfg.arrays["records"].transient = False
    before = sdfg.to_json()
    with pytest.raises(LayoutError, match="non-transient record"):
        unzip_array(sdfg, "records", ["values_soa", "scale_soa"])
    assert sdfg.to_json() == before


def test_a_malformed_member_subscript_is_refused_without_mutation() -> None:
    """A member subscript that names too few indices (values[z, y] against the rank-3 member), spans
    a range where the split needs a point (values[0:z, y, x]), spells an index no arithmetic
    expression knows (values[z, 'y', x]), or never closes (values[z, y in a C++ tasklet's unparsed
    code) is refused by name and the record keeps its shape: the split needs one point index per
    member dimension."""
    sdfg = blocked_add()
    zip_arrays(sdfg, ["values", "scale"], "records", outer_rank=3)
    state = next(sdfg.states())
    tasklet = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet))
    tail = "__s = __s__z.scale\n__o = __v + __s"
    for offense, language, pattern in (
        # too few indices for the rank-3 member
        (f"__v = __v__z.values[z, y]\n{tail}", dace.dtypes.Language.Python, "has rank 3; 2 indices are given"),
        # a range where the split needs a point
        (f"__v = __v__z.values[0:z, y, x]\n{tail}", dace.dtypes.Language.Python, "spans a range"),
        # an index that spells no symbolic expression
        (f"__v = __v__z.values[z, 'y', x]\n{tail}", dace.dtypes.Language.Python, "spells no index"),
        # a subscript that never closes: C++ code no parser gates
        (f"__v = __v__z.values[z, y\n{tail}", dace.dtypes.Language.CPP, "never closes"),
    ):
        tasklet.code = CodeBlock(offense, language)
        before = sdfg.to_json()
        with pytest.raises(LayoutError, match=pattern):
            unzip_array(sdfg, "records", ["values_soa", "scale_soa"])
        assert sdfg.to_json() == before  # the preflight refuses before anything changes


def test_importing_relayout_and_the_changed_modules_needs_no_fp_arena() -> None:
    """fp_arena hidden, relayout and the changed zip/unzip modules still import (the FP-Arena cast is
    tactics' now; relayout neither needs nor imports it)."""
    code = (
        "import sys; sys.modules['fp_arena'] = None; "
        "import relayout, relayout.passes.sdfg.apply_requests, relayout.passes.sdfg.unzip_array, "
        "relayout.passes.sdfg.zip_arrays; "
        "assert sys.modules['fp_arena'] is None"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=os.environ.copy(), check=False
    )
    assert done.returncode == 0, done.stderr


@dace.program
def write_then_read(A: dace.float64[N], B: dace.float32[N], C: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        A[i] = 100 + i
    for i in dace.map[0:N]:
        C[i] = A[i] + B[i]


def test_a_write_of_a_struct_member_runs_before_the_read_of_it() -> None:
    """Reproducer (never remove): the struct zip gave every access an access node of its own, so nothing ordered the
    write of A before the read in the same state, which saw the old values."""
    sdfg = write_then_read.to_sdfg(simplify=True)
    variant(sdfg, "ordered_struct")
    assert sdfg.number_of_nodes() == 1
    zip_arrays(sdfg, ["A", "B"], "Z")
    a, b, c = np.zeros(8), np.arange(8, dtype=np.float32) * 10, np.zeros(8)
    sdfg(A=a, B=b, C=c, N=8)
    np.testing.assert_array_equal(a, 100 + np.arange(8))
    np.testing.assert_array_equal(c, 100 + np.arange(8) * 11.0)


def test_a_write_of_a_record_member_runs_before_the_read_of_it() -> None:
    """Reproducer (never remove): as above for a block record, whose graph lost the edge from the write to the read."""
    sdfg = dace.SDFG("ordered_record")
    for name, shape in (("A", [N, M]), ("B", [N]), ("C", [N, M])):
        sdfg.add_array(name, shape, dace.float64)
    state = sdfg.add_state()
    a, points = state.add_access("A"), {"i": "0:N", "j": "0:M"}
    state.add_mapped_tasklet(
        "write",
        points,
        {},
        "o = i + 100 * j",
        {"o": dace.Memlet("A[i, j]")},
        output_nodes={"A": a},
        external_edges=True,
    )
    reader, _, _ = state.add_mapped_tasklet(
        "read",
        points,
        {"a": dace.Memlet("A[i, j]")},
        "o = a + 1",
        {"o": dace.Memlet("C[i, j]")},
        input_nodes={"A": a},
        external_edges=True,
    )
    writer = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "write")
    zip_arrays(sdfg, ["A", "B"], "Z", outer_rank=1)
    unzip_array(sdfg, "Z", ["A_soa", "B_soa"])  # a record runs only once it is split again
    assert reader in set(state.bfs_nodes(writer))
    out = np.zeros((4, 6))
    sdfg(A=np.zeros((4, 6)), B=np.ones(4), C=out, N=4, M=6)
    np.testing.assert_array_equal(out, np.add.outer(np.arange(4), 100 * np.arange(6)) + 1)


CONDITIONAL = {
    "python": ("if b > 30:\n    o = 5.0", dace.Language.Python, True, None),
    "cpp": ("if (b > 30) *o = 5.0;", dace.Language.CPP, True, None),
    "both_branches": ("if b > 30:\n    o = 5.0\nelse:\n    o = -b", dace.Language.Python, False, -1.0),
}


@pytest.mark.parametrize("case", list(CONDITIONAL))
@pytest.mark.parametrize("change", ["zip", "unzip"])
def test_a_conditional_write_stays_conditional(change: str, case: str) -> None:
    """Reproducer (never remove): the store into a struct member, or into the part a data-dependent index names, ran
    after the branch that assigns the value and did not compile."""
    code, language, dynamic, scale = CONDITIONAL[case]
    sdfg = dace.SDFG(f"conditional_{change}_{case}")
    sdfg.add_array("A", [N, 2] if change == "unzip" else [N], dace.float64)
    sdfg.add_array("B", [N], dace.float32)
    target = "A[i, i % 2]" if change == "unzip" else "A[i]"
    sdfg.add_state().add_mapped_tasklet(
        "store",
        {"i": "0:N"},
        {"b": dace.Memlet("B[i]")},
        code,
        {"o": dace.Memlet(target, dynamic=dynamic)},
        external_edges=True,
        language=language,
    )
    if change == "unzip" and language is dace.Language.CPP:
        with pytest.raises(LayoutError, match="outside a Python tasklet"):
            unzip_array(sdfg, "A", ["A0", "A1"], 1)
        return
    if change == "zip":
        zip_arrays(sdfg, ["A", "B"], "Z")
    else:
        unzip_array(sdfg, "A", ["A0", "A1"], 1)
    a, b = np.arange(16.0).reshape(8, 2) + 1, np.arange(8, dtype=np.float32) * 10
    a = a if change == "unzip" else a[:, 0].copy()
    want = a.copy()
    written = want[np.arange(8), np.arange(8) % 2] if change == "unzip" else want
    values = np.where(b > 30, 5.0, written if scale is None else scale * b)
    if change == "unzip":
        want[np.arange(8), np.arange(8) % 2] = values
    else:
        want[:] = values
    sdfg(A=a, B=b, N=8)
    np.testing.assert_array_equal(a, want)
    np.testing.assert_array_equal(b, np.arange(8, dtype=np.float32) * 10)


@dace.program
def two_species(W: dace.float64[N, 2], out: dace.float64[N]) -> None:
    for i in dace.map[1 : N - 1]:
        out[i] = W[i - 1, 0] + W[i + 1, 0] + W[i, 1]


def test_a_stencil_reads_one_part_through_several_memlets() -> None:
    """Reproducer (never remove): every read of a part after the first added an access node nothing used, and the
    program failed validation with an isolated node."""
    sdfg = two_species.to_sdfg(simplify=True)
    unzip_array(sdfg, "W", ["W0", "W1"], 1)
    sdfg.validate()
    w, out = np.arange(16.0).reshape(8, 2).copy(), np.zeros(8)
    sdfg(W=w, out=out, N=8)
    np.testing.assert_array_equal(out[1:-1], w[:-2, 0] + w[2:, 0] + w[1:-1, 1])


@pytest.mark.parametrize("bounds", [(0, 8, 3), (0, 9, 3), (0, 10, 3), (1, 2, 1), (3, 3, 1), (2, -1, -1)])
def test_the_trip_count_is_pythons(bounds: tuple[int, int, int]) -> None:
    """Reproducer (never remove): a loop whose step does not divide its range counted one iteration too few, so an
    unzip did not unroll it."""
    start, stop, step = bounds
    condition = f"i {'<' if step > 0 else '>'} {stop}"
    loop = LoopRegion("loop", condition, "i", f"i = {start}", f"i = i + ({step})")
    assert trip_count(loop) == len(range(start, stop, step))


if __name__ == "__main__":
    test_zipped_fields_are_one_array_in_either_order()
    test_arrays_of_different_element_types_zip_into_a_struct()
    test_a_reduction_into_zipped_fields_keeps_accumulating()
    test_unzip_splits_an_array_along_a_small_dimension()
    test_a_request_zips_then_lays_out()
    test_a_request_zips_along_a_dimension_and_unzips_back()
    test_a_data_dependent_index_selects_among_the_parts()
    test_a_data_dependent_write_stores_into_the_part_it_names()
    test_a_block_record_zips_and_unzips_into_independent_arrays()
    test_values_and_scale_stored_in_one_state_stay_independent_after_the_split()
    test_a_cpp_block_record_round_trip_executes()
    test_a_reduction_into_one_member_is_refused_without_mutation()
    test_a_plain_copy_between_the_sources_is_refused_without_mutation()
    test_an_unsupported_record_split_is_refused_without_mutation()
    test_a_nontransient_record_split_is_refused_without_mutation()
    test_a_composed_cmod_lane_zips_and_unzips_into_independent_arrays()
    test_two_composed_lanes_split_a_rank_2_member()
    test_an_int_floor_lane_zips_and_unzips_into_independent_arrays()
    test_a_malformed_member_subscript_is_refused_without_mutation()
    test_importing_relayout_and_the_changed_modules_needs_no_fp_arena()


@pytest.mark.parametrize("over", ["unrelated", "split"])
def test_unzip_unrolls_only_what_indexes_the_dimension(over: str) -> None:
    """Reproducer (never remove): every loop of the split extent was unrolled, so one with a ``break`` that has nothing
    to do with the array failed. One that does index it keeps running and selects its part."""
    sdfg = dace.SDFG(f"unroll_{over}")
    sdfg.add_array("q", [4, 2], dace.float64)
    sdfg.add_array("x", [2], dace.float64)
    sdfg.add_array("total", [4], dace.float64)
    first = sdfg.add_state(is_start_block=True)
    first.add_mapped_tasklet(
        "add", {"i": "0:4"}, {"a": dace.Memlet("q[i, 0]"), "b": dace.Memlet("q[i, 1]")}, "c = a + b",
        {"c": dace.Memlet("total[i]")}, external_edges=True,
    )  # fmt: skip
    loop = LoopRegion("until", "k < 2", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(first, loop, dace.InterstateEdge())
    test = loop.add_state("test", is_start_block=True)
    body, stop = loop.add_state("body"), loop.add_break("stop")
    loop.add_edge(test, stop, dace.InterstateEdge("x[k] > 0"))
    loop.add_edge(test, body, dace.InterstateEdge("not (x[k] > 0)"))
    tasklet = body.add_tasklet("store", {"a"}, {"b"}, "b = a + 1")
    source = "q[3, k]" if over == "split" else "q[3, 1]"
    body.add_edge(body.add_read("q"), None, tasklet, "a", dace.Memlet(source))
    body.add_edge(tasklet, "b", body.add_write("x"), None, dace.Memlet("x[k]"))
    unzip_array(sdfg, "q", ["q0", "q1"], 1)
    assert loop in list(sdfg.all_control_flow_regions())
    q, x, total = np.arange(8.0).reshape(4, 2).copy(), np.array([0.0, 5.0]), np.zeros(4)
    sdfg(q=q, x=x, total=total)
    np.testing.assert_array_equal(total, q.sum(axis=1))
    np.testing.assert_array_equal(x, [q[3, 0 if over == "split" else 1] + 1, 5.0])


def test_a_one_dimensional_argument_unzips_into_single_elements() -> None:
    """Reproducer (never remove): the conversion of parts without a dimension had no map to run in."""
    sdfg = dace.SDFG("unzip_1d")
    sdfg.add_array("H", [2], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("swap", {"a", "b"}, {"c", "d"}, "c = b\nd = a * 2")
    for conn, k in (("a", 0), ("b", 1)):
        state.add_edge(state.add_read("H"), None, tasklet, conn, dace.Memlet(f"H[{k}]"))
    for conn, k in (("c", 0), ("d", 1)):
        state.add_edge(tasklet, conn, state.add_write("H"), None, dace.Memlet(f"H[{k}]"))
    unzip_array(sdfg, "H", ["H0", "H1"], 0)
    sdfg.validate()
    h = np.array([3.0, 5.0])
    sdfg(H=h)
    np.testing.assert_array_equal(h, [5.0, 6.0])


@pytest.mark.parametrize("change", ["zip", "unzip"])
def test_a_tasklet_that_strides_over_its_own_range_is_refused(change: str) -> None:
    """Reproducer (never remove): the code kept its strides over an array that had others, or over struct elements."""
    sdfg = dace.SDFG(f"own_range_{change}")
    sdfg.add_array("W", [4, 2], dace.float64)
    sdfg.add_array("S", [4], dace.float32)
    sdfg.add_array("D", [4], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    if change == "zip":
        tasklet, source = state.add_tasklet("pick", {"a"}, {"b"}, "b = a[2]"), "S[0:4]"
    else:
        tasklet = state.add_tasklet("pick", {"a"}, {"b"}, "b = a[4];", dace.Language.CPP)
        source = "W[0:4, 1]"
    state.add_edge(state.add_read(source[0]), None, tasklet, "a", dace.Memlet(source))
    state.add_edge(tasklet, "b", state.add_write("out"), None, dace.Memlet("out[0]"))
    with pytest.raises(LayoutError, match="give it point accesses"):
        if change == "zip":
            zip_arrays(sdfg, ["S", "D"], "Z")
        else:
            unzip_array(sdfg, "W", ["W0", "W1"], 1)
