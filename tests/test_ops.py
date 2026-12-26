# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The operations a request runs: their effect top to bottom, the grid, and the lowering to one split
per distributed dimension.

A kernel's default distribution is shown as short-form ``distribute`` operations
(``operations_for_axes``), so lowering them must give the default back; a program the lowering does
not cover is refused by name.
"""

import itertools
from collections.abc import Callable, Sequence

import numpy as np
import pytest

from relayout.convert import from_layout, to_layout
from relayout.layout import IndexMap
from relayout.ops import (
    ArraySpec,
    AxisSplit,
    BitMatrix,
    Block,
    Cast,
    Distribute,
    Format,
    LinearShuffle,
    Location,
    Operation,
    Pad,
    Permute,
    Place,
    Precision,
    Replicate,
    Requests,
    Scheme,
    Shuffle,
    Split,
    Startup,
    Unblock,
    Unsplit,
    Unzip,
    UnzipComplex,
    Zip,
    ZipComplex,
    eval_index,
    gf2_inverse,
    grid_extents,
    inverse_sequence,
    lower,
    lower_with_layout,
    operations_for_axes,
    run,
)

AXES = (
    None,
    AxisSplit(0, Scheme.BLOCK, 1),
    AxisSplit(0, Scheme.CYCLIC, 1),
    AxisSplit(0, Scheme.BLOCK_CYCLIC, 4),
    AxisSplit(1, Scheme.BLOCK, 1),
    AxisSplit(1, Scheme.BLOCK_CYCLIC, 3),
)
A2 = [ArraySpec("A", 2)]


def lowered(
    ops: Sequence[Operation], arrays: list[ArraySpec], grid: list[int]
) -> dict[str, list[AxisSplit | None] | None]:
    return lower(run(ops, arrays, grid, "operations"))


def test_the_three_schemes_lower_from_their_primitive_operations() -> None:
    bands = [Split("A", "i0", "P0", ("r", "i0")), Distribute("A", 0, digit="r")]
    assert lowered(bands, A2, [4]) == {"A": [AxisSplit(0, Scheme.BLOCK, 1), None]}
    cyclic = [Block("A", "i1", "P0", ("i1", "r")), Distribute("A", 0, digit="r")]
    assert lowered(cyclic, A2, [4]) == {"A": [None, AxisSplit(0, Scheme.CYCLIC, 1)]}
    blocked = [Block("A", "i0", "8*P0", ("i0", "c")), Block("A", "c", "8", ("r", "b")), Distribute("A", 0, digit="r")]
    assert lowered(blocked, A2, [4]) == {"A": [AxisSplit(0, Scheme.BLOCK_CYCLIC, 8), None]}


def test_the_short_form_is_the_primitive_operations() -> None:
    """``distribute dim scheme`` cuts the whole dimension and distributes its rank digit ``r<dim>``."""
    for scheme, width, split in (
        (Scheme.BLOCK, None, AxisSplit(0, Scheme.BLOCK, 1)),
        (Scheme.CYCLIC, None, AxisSplit(0, Scheme.CYCLIC, 1)),
        (Scheme.BLOCK_CYCLIC, 4, AxisSplit(0, Scheme.BLOCK_CYCLIC, 4)),
    ):
        short = Distribute("A", 0, dim=0, scheme=scheme, block_size=width)
        assert lowered([short], A2, [2]) == {"A": [split, None]}


def assert_local_round_trip(layout: IndexMap, shape: tuple[int, ...]) -> None:
    """The rank-local map stores every local cell once and its inverse recovers a sampled index."""
    logical = np.arange(np.prod(shape), dtype=np.int64).reshape(shape)
    stored = to_layout(logical, layout, {})
    np.testing.assert_array_equal(from_layout(stored, layout, {}), logical)
    index = tuple(min(1, extent - 1) for extent in shape)
    names = {f"x{dim}": value for dim, value in enumerate(index)}
    position = [eval_index(expr, names, "physical") for expr in layout.physical(list(names))]
    at = {f"p{dim}": value for dim, value in enumerate(position)}
    assert [eval_index(expr, at, "logical") for expr in layout.logical(list(at))] == list(index)


def test_lower_with_layout_keeps_the_legacy_undistributed_contract() -> None:
    operations = [
        Block("A", "i1", "2", ("o", "f")),
        Replicate("B"),
        Cast("C", Precision.FP32),
    ]
    arrays = [ArraySpec("A", 2), ArraySpec("B", 2), ArraySpec("C", 2)]
    state = run(operations, arrays, (), "operations")
    shapes = {"A": ["4", "6"], "B": ["4", "6"]}
    result = lower_with_layout(state, shapes)
    assert lower(state) == {"A": [None, None], "B": None}
    assert {name: item.ownership for name, item in result.items()} == {"A": [None, None], "B": None}
    assert result["A"].layout == state.layout("A", shapes["A"])
    assert result["B"].layout.is_identity()
    assert_local_round_trip(result["A"].layout, (4, 6))


@pytest.mark.parametrize(
    ("scheme", "width", "axis", "shape", "extents"),
    [
        (Scheme.BLOCK, None, AxisSplit(0, Scheme.BLOCK, 1), (3, 2), ("3", "2")),
        (Scheme.CYCLIC, None, AxisSplit(0, Scheme.CYCLIC, 1), (3, 2), ("3", "2")),
        (
            Scheme.BLOCK_CYCLIC,
            4,
            AxisSplit(0, Scheme.BLOCK_CYCLIC, 4),
            (11, 3),
            ("3", "4", "3"),
        ),
    ],
)
def test_lower_with_layout_combines_ownership_and_the_local_map(
    scheme: Scheme, width: int | None, axis: AxisSplit, shape: tuple[int, ...], extents: tuple[str, ...]
) -> None:
    operation = Distribute("A", 0, dim=0, scheme=scheme, block_size=width)
    state = run([operation], [ArraySpec("A", 2)], [4], "operations")
    result = lower_with_layout(state, {"A": [str(extent) for extent in shape]})["A"]
    assert result.ownership == [axis, None]
    assert result.layout.extents() == extents
    assert_local_round_trip(result.layout, shape)


def test_lower_with_layout_supports_local_permutation_raggedness_and_padding() -> None:
    operations = [
        Distribute("A", 0, dim=0, scheme=Scheme.BLOCK_CYCLIC, block_size=4),
        Pad("A", "b0", "2"),
        Permute("A", ("b0", "i1", "i0")),
    ]
    state = run(operations, [ArraySpec("A", 2)], [2], "operations")
    result = lower_with_layout(state, {"A": ["11", "3"]})["A"]
    assert result.ownership == [AxisSplit(0, Scheme.BLOCK_CYCLIC, 4), None]
    assert [axis.name for axis in result.layout.axes] == ["b0", "i1", "i0"]
    assert result.layout.extents() == ("4 + 2", "3", "3")
    assert_local_round_trip(result.layout, (11, 3))
    np.testing.assert_array_equal(to_layout(np.ones((11, 3)), result.layout, {})[4:, :, :], 0)
    with pytest.raises(ValueError, match="pad is not implemented yet"):
        lower(state)


@pytest.mark.parametrize(
    ("operations", "action"),
    [
        ([Shuffle("A", ("i0",), ("i0",), ("i0",))], "shuffle"),
        ([Zip(("A", "B"), "Z")], "zip"),
        ([Unzip("A", ("U", "V"), dim=0)], "unzip"),
    ],
)
def test_lower_with_layout_still_refuses_incomplete_composition(operations: list[Operation], action: str) -> None:
    state = run(operations, [ArraySpec("A", 2), ArraySpec("B", 2)], [2], "operations")
    names = set(state.arrays) & {"A", "B", "Z", "U", "V"}
    with pytest.raises(ValueError, match=rf"{action} composition .*not implemented yet"):
        lower_with_layout(state, {name: ["8", "6"] for name in names})


def test_a_grid_factor_re_evaluates_at_every_rank_count() -> None:
    """One request stays valid when a scaling run re-sizes the grid: ``P0`` is read at each P."""
    ops = [Block("A", "i0", "2*P0", ("i0", "c")), Block("A", "c", "2", ("r", "b")), Distribute("A", 0, digit="r")]
    for p in (1, 2, 4, 8):
        assert lowered(ops, [ArraySpec("A", 1)], [p]) == {"A": [AxisSplit(0, Scheme.BLOCK_CYCLIC, 2)]}


def test_a_grid_is_extents_over_the_rank_count() -> None:
    """A square grid spans only the square rank counts; a 1-D grid every one."""
    square = Requests(Startup(grid=("root(P, 2)", "root(P, 2)")))
    assert square.grid_at(16) == (4, 4)
    assert square.grid_at(8) is None
    assert grid_extents(("P // 2", "2"), 8, "grid") == (4, 2)
    with pytest.raises(ValueError, match="extent below 1"):
        grid_extents(("P // 2", "2"), 1, "grid")
    with pytest.raises(ValueError, match="does not span 8 rank"):
        square.run(A2, 8)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_the_default_layout_raises_to_operations_that_lower_back(ndim: int) -> None:
    """``operations_for_axes`` is what a caller is shown; lowering it must be the split it came from."""
    for axes in itertools.product(AXES, repeat=ndim):
        grid_dims = [axis.grid_dim for axis in axes if axis is not None]
        if len(grid_dims) != len(set(grid_dims)):
            continue
        ops = operations_for_axes("A", axes)
        for grid in ([1, 1], [2, 3], [4, 4]):
            expected = None if all(a is None for a in axes) else list(axes)
            assert lowered(list(ops), [ArraySpec("A", ndim)], grid) == {"A": expected}, (axes, grid)


def test_operations_see_what_the_previous_ones_left() -> None:
    """Names a cut makes are usable on the next line; a struct unzipped into two arrays is gone."""
    arrays = [ArraySpec("A", 2), ArraySpec("Z", 1, members=("re", "im")), ArraySpec("x", 1)]
    ops = [
        Cast("A", Precision.FP32),
        Block("A", "i0", "4", ("o", "f")),
        Permute("A", ("o", "f", "i1")),
        Unzip("Z", ("Z_re", "Z_im")),
        Cast("Z_re", Precision.FP32),
        Zip(("Z_re", "Z_im"), "W"),
        Replicate("x"),
        Place("A", Location.DEVICE),
    ]
    state = run(ops, arrays, None, "operations")
    assert sorted(state.arrays) == ["A", "W", "x"]
    assert state.arrays["A"].digits.order() == ("o", "f", "i1")
    assert state.arrays["A"].precision is Precision.FP32
    assert state.arrays["A"].location is Location.DEVICE
    assert state.arrays["W"].members == (("Z_re", Precision.FP32), ("Z_im", None))
    assert state.arrays["x"].replicated


def test_a_zip_of_one_precision_is_a_field_dimension() -> None:
    """Three components of one precision become a last dimension of extent 3 the digit operations place:
    field-outer is SoA, and unzip splits it back; mixed precisions make a struct."""
    xyz = [ArraySpec(name, 1) for name in ("x", "y", "z")]
    soa = [Zip(("x", "y", "z"), "p"), Permute("p", ("i1", "i0"))]
    state = run(soa, xyz, (), "operations")
    assert state.arrays["p"].fields == ("x", "y", "z")
    layout = state.layout("p", ["N", "3"])
    assert layout.view() == ((None, None), (1, 0))
    back = run([Zip(("x", "y", "z"), "p"), Unzip("p", ("u", "v", "w"))], xyz, (), "operations")
    assert sorted(back.arrays) == ["u", "v", "w"]
    mixed = run([Cast("x", Precision.FP32), Zip(("x", "y"), "q")], xyz, (), "operations")
    assert mixed.arrays["q"].members == (("x", Precision.FP32), ("y", None))
    with pytest.raises(ValueError, match="splits into 3 array"):
        run([Zip(("x", "y", "z"), "p"), Unzip("p", ("u", "v"))], xyz, (), "operations")
    first = run([Zip(("x", "y", "z"), "p", dim=0)], xyz, (), "operations").arrays["p"]
    assert first.field_dim == 0 and first.digits.digits[0].extent == 3
    with pytest.raises(ValueError, match="struct, which has no dim"):
        run([Cast("x", Precision.FP32), Zip(("x", "y"), "q", dim=0)], xyz, (), "operations")


def test_a_zip_compares_element_types_not_casts() -> None:
    """Problem element types decide too: float64 and float32 make a struct uncast, and a cast to the
    other's type stacks; unzipped parts keep the element type (a complex array's parts its component)."""
    mixed = [ArraySpec("a", 1, element="float64"), ArraySpec("b", 1, element="float32")]
    assert run([Zip(("a", "b"), "z")], mixed, (), "operations").arrays["z"].members
    stacked = run([Cast("a", Precision.FP32), Zip(("a", "b"), "z")], mixed, (), "operations").arrays["z"]
    assert stacked.fields == ("a", "b") and stacked.element_type == "float32"
    complex_z = [ArraySpec("Z", 1, members=("re", "im"), native=True, element="complex128")]
    parts = run([Unzip("Z", ("re", "im"))], complex_z, (), "operations").arrays
    assert [part.element_type for part in parts.values()] == ["float64", "float64"]
    mixed_back = [Zip(("a", "b"), "z"), Unzip("z", ("a2", "b2"))]
    back = run(mixed_back, mixed, (), "operations").arrays
    assert [back[name].element_type for name in ("a2", "b2")] == ["float64", "float32"]


def test_a_cast_complex_array_is_still_complex() -> None:
    """Reproducer (never remove): a complex array cast to fp32 counted as float32, so unzip_complex refused it."""
    complex_z = [ArraySpec("Z", 1, members=("re", "im"), native=True, element="complex128")]
    cast = run([Cast("Z", Precision.FP32)], complex_z, (), "operations")
    assert cast.arrays["Z"].element_type == "complex64"
    for split in (UnzipComplex(("Z",)), UnzipComplex()):
        parts = run([Cast("Z", Precision.FP32), split], complex_z, (), "operations").arrays
        assert {name: part.element_type for name, part in parts.items()} == {"Z_re": "float32", "Z_im": "float32"}
        # Reproducer (never remove): no complex type holds fp16 parts, so the array cast to it counted as real
        narrow = run([Cast("Z", Precision.FP16), split], complex_z, (), "operations").arrays
        assert {name: part.element_type for name, part in narrow.items()} == {"Z_re": "float16", "Z_im": "float16"}


def test_the_pieces_of_a_complex_array_split_and_stack_as_complex_arrays() -> None:
    """Reproducer (never remove): a piece of a complex array was no struct, so unzip_complex refused it, and one of two
    stacked pieces split along the field in place of into its parts."""
    complex_z = [ArraySpec("Z", 2, members=("re", "im"), native=True, element="complex128")]
    pieces = Unzip("Z", ("a", "b"), dim=1)
    parts = run([Cast("Z", Precision.FP32), pieces, UnzipComplex()], complex_z, (), "operations").arrays
    assert {name: (p.element_type, p.digits.ndim) for name, p in parts.items()} == dict.fromkeys(
        ("a_re", "a_im", "b_re", "b_im"), ("float32", 1)
    )
    stacked = run([pieces, Zip(("a", "b"), "S"), UnzipComplex()], complex_z, (), "operations").arrays
    assert {name: part.digits.ndim for name, part in stacked.items()} == {"S_re": 2, "S_im": 2}


def test_a_request_names_the_arrays_of_the_complex_operations() -> None:
    """Reproducer (never remove): named() left out the arrays an unzip_complex or zip_complex selects."""
    assert Requests(operations=(UnzipComplex(("Z", "Y")), ZipComplex(("X",)))).named() == {"X", "Y", "Z"}
    assert Requests(operations=(UnzipComplex(), ZipComplex())).named() == set()


def test_an_inner_digit_blocks_only_by_a_divisor_of_its_extent() -> None:
    """Only a dimension's outermost digit pads: cutting an inner one by a non-divisor would store cells twice."""
    ops = [Block("A", "i0", "4", ("a", "b")), Block("A", "b", "3", ("c", "d"))]
    with pytest.raises(ValueError, match="which 3 does not divide"):
        run(ops, [ArraySpec("A", 1)], (), "operations")


@pytest.mark.parametrize(
    "ops",
    [
        # b of extent 2 cut by 2 leaves c of extent 1 at stride 2, the stride of the outermost a
        [Block("A", "i0", "2", ("a", "b")), Block("A", "b", "2", ("c", "d")), Block("A", "c", "4", ("e", "f"))],
        # a block by 1 leaves its fine digit of extent 1 at the stride of the coarse one
        [Block("A", "i0", "1", ("a", "b")), Block("A", "b", "3", ("c", "d"))],
    ],
)
def test_a_digit_of_extent_one_under_an_equal_stride_is_inner(ops: list[Operation]) -> None:
    """A digit of extent 1 shares its stride with the digit above it; it is still inner, so a non-divisor
    cut of it is refused (it stored two indices in one cell)."""
    with pytest.raises(ValueError, match="does not divide"):
        run(ops, [ArraySpec("A", 1)], (), "operations")


def test_a_shuffle_takes_root_over_grid_expressions_only() -> None:
    """The kernels have no integer root of a digit value; over the grid it folds to a constant."""
    with pytest.raises(ValueError, match="root"):
        run([Shuffle("A", ("i0",), ("root(i0, 2)",), ("i0",))], [ArraySpec("A", 1)], (), "operations")


def test_unzip_along_a_dimension_splits_an_array() -> None:
    """One array per index of a small dimension, the inverse of a zip along it (the extent of a dimension
    no zip made is the frontend's to check)."""
    state = run([Unzip("q", ("q_rain", "q_ice"), dim=1)], [ArraySpec("q", 2)], (), "operations")
    assert {name: array.digits.ndim for name, array in state.arrays.items()} == {"q_rain": 1, "q_ice": 1}
    with pytest.raises(ValueError, match="no dimension 2"):
        run([Unzip("q", ("a", "b"), dim=2)], [ArraySpec("q", 2)], (), "operations")


def test_a_complex_array_is_one_element_and_a_struct() -> None:
    """A native struct (complex) is laid out and cast like any array, and unzips into its members,
    which keep its precision and placement."""
    complex_z = [ArraySpec("Z", 1, members=("re", "im"), native=True)]
    short = Distribute("Z", 0, dim=0, scheme=Scheme.BLOCK)
    assert lowered([Cast("Z", Precision.FP32), short], complex_z, [2]) == {"Z": [AxisSplit(0, Scheme.BLOCK, 1)]}
    ops = [Cast("Z", Precision.FP32), Place("Z", Location.DEVICE), Unzip("Z", ("Z_re", "Z_im"))]
    state = run(ops, complex_z, None, "operations")
    assert [(a.precision, a.location) for a in state.arrays.values()] == [(Precision.FP32, Location.DEVICE)] * 2


def test_a_non_row_major_local_order_is_refused_with_the_permute_that_fixes_it() -> None:
    ops = [Block("A", "i0", "4", ("o", "f")), Permute("A", ("f", "o", "i1"))]
    expected = r'append \{"action": "permute", "array": "A", "order": \[\'o\', \'f\', \'i1\'\]\}'
    with pytest.raises(ValueError, match=expected):
        lowered(ops, A2, [4])


@pytest.mark.parametrize(
    ("ops", "match"),
    [
        ([Pad("A", "i0", "4")], "pad is not implemented yet"),
        ([Zip(("A", "B"), "W")], "zip is not implemented yet"),
        ([Block("A", "i0", "3", ("i0", "r")), Distribute("A", 0, digit="r")], "must have extent P0 = 4"),
        ([Distribute("A", 0, digit="i0")], "has an unknown extent"),
        ([Split("A", "i0", "2", ("a", "b")), Split("A", "a", "2", ("x", "y"))], "already cut"),
        ([Block("A", "i2", "4", ("a", "b"))], "no digit 'i2'"),
        ([Block("A", "i0", "4", ("i1", "b"))], r"name\(s\) \['i1'\] are taken"),
        ([Split("A", "i0", "P1", ("r", "i0")), Distribute("A", 3, digit="r")], "grid_dim 3 does not exist"),
        ([Permute("A", ("i1",))], "must name every digit once"),
        ([Cast("Q", Precision.FP32)], "no array 'Q'"),
        ([Block("M", "i0", "2", ("a", "b"))], "block applies to dense arrays only"),
        ([Format("A", "csr")], "format applies to sparse arrays"),
        ([Distribute("A", 0, dim=0, scheme=Scheme.BLOCK), Replicate("A")], "cannot also be replicated"),
        ([Block("A", "i0", "2", ("o", "f")), Zip(("A", "B"), "W")], "regroups whole arrays"),
        ([Unzip("A", ("a", "b"))], "neither a struct nor zipped"),
        ([Block("A", "i0", "4", ("o", "f")), Replicate("A")], "replicate it before any digit operation"),
        (
            [Block("A", "i0", "8", ("a", "b")), Block("A", "b", "4", ("c", "d")), Unblock("A", ("a", "d"), "4", "x")],
            "not the two digits of one block",
        ),
        (
            [Split("A", "i0", "2", ("a", "b")), Block("A", "b", "4", ("c", "d")), Unsplit("A", ("a", "c"), "2", "x")],
            "not the two digits of one split",
        ),
        ([Split("A", "i0", "4", ("a", "b")), Unsplit("A", ("a", "b"), "7", "i0")], "has 4 bands, not the parts 7"),
        ([Place("A", Location.DEVICE), Zip(("A", "B"), "W")], "placed alike"),
        ([Pad("A", "i0", "2"), Block("A", "i0", "4", ("o", "f"))], "padded or shuffled; cut or merge digits before"),
    ],
)
def test_an_operation_that_cannot_apply_is_refused_by_name(ops: list[Operation], match: str) -> None:
    arrays = [ArraySpec("A", 2), ArraySpec("B", 2), ArraySpec("M", 2, sparse=True)]
    with pytest.raises(ValueError, match=match):
        lowered(ops, arrays, [4, 2])


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: Distribute("A", 0), "either the digit, or the dim and scheme"),
        (lambda: Distribute("A", 0, digit="r", dim=0, scheme=Scheme.BLOCK), "either the digit"),
        (lambda: Distribute("A", 0, dim=0), "needs both dim and scheme"),
        (lambda: Distribute("A", 0, dim=0, scheme=Scheme.BLOCK_CYCLIC), "block_size goes with"),
        (lambda: Shuffle("A", ("i0", "i1"), ("i0",), ("i0",)), "one expression per"),
        (lambda: LinearShuffle("A", ("i0",), (2,), ((1, 1), (1, 1))), "singular"),
        (lambda: Zip(("A", "A"), "W"), "names one twice"),
        (lambda: Block("A", "i0", "2", ("x",)), "two digits the cut leaves"),
        (lambda: Block("A", "P0", "2", ("a", "b")), "other than P, P0"),
        (lambda: Block("A", "i0", "2 ** P0", ("a", "b")), "uses Pow"),
    ],
)
def test_a_malformed_operation_is_refused_when_it_is_made(make: Callable[[], Operation], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make()


def test_every_digit_operation_has_its_inverse() -> None:
    """pad <-> unpad, permute <-> the order before it, block <-> unblock, split <-> unsplit, shuffle f <-> f_inv."""
    shuffle = Shuffle("A", ("i0", "f"), ("i0", "f ^ (i0 % 8)"), ("i0", "f ^ (i0 % 8)"))
    ops = (Block("A", "i1", "P0", ("o", "f")), Pad("A", "i0", "4"), Permute("A", ("f", "o", "i0")), shuffle)
    assert inverse_sequence(ops, 2) == (
        shuffle,
        Permute("A", ("i0", "o", "f")),
        ops[1].inverse(()),
        Unblock("A", ("o", "f"), "P0", "i1"),
    )
    assert Split("A", "i0", "P0", ("r", "l")).inverse(()) == Unsplit("A", ("r", "l"), "P0", "i0")
    with pytest.raises(ValueError, match="undone by the gather"):
        inverse_sequence((Split("A", "i0", "2", ("r", "i0")), Distribute("A", 0, digit="r")), 1)


def test_unblock_and_unsplit_undo_their_cuts_in_the_digit_tuple() -> None:
    ops = [
        Block("A", "i0", "4", ("o", "f")),
        Unblock("A", ("o", "f"), "4", "i0"),
        Split("A", "i0", "3", ("a", "b")),
        Unsplit("A", ("a", "b"), "3", "i0"),
        Distribute("A", 0, dim=0, scheme=Scheme.BLOCK),
    ]
    assert lowered(ops, [ArraySpec("A", 1)], [2]) == {"A": [AxisSplit(0, Scheme.BLOCK, 1)]}


def test_unblock_of_a_padded_outermost_block_restores_the_dimensions_extent() -> None:
    """``A[N, 3]``: a block of ``i1`` by 2 pads it to 2 x 2 cells; unblocked, ``i1`` has extent 3 again, not the
    padded 4, so a 2-bit linear shuffle of it (extent 4) is refused instead of renumbering a cell past the
    dimension. An inner digit's re-merge keeps the product of its parts."""
    spec = ArraySpec("A", 2, extents=(None, 3))
    cut = [Block("A", "i1", "2", ("a", "b")), Unblock("A", ("a", "b"), "2", "i1")]
    assert run(cut, [spec], (), "ops").arrays["A"].digits.digits[1].extent == 3
    swizzle = LinearShuffle("A", ("i1",), (2,), ((1, 1), (0, 1)))
    with pytest.raises(ValueError, match=r"'i1' has extent 3, not 2\*\*2"):
        run([*cut, swizzle], [spec], (), "ops")
    inner = [Block("A", "i0", "4", ("a", "b")), Block("A", "b", "2", ("c", "d")), Unblock("A", ("c", "d"), "2", "b")]
    digits = run(inner, [ArraySpec("A", 1, extents=(10,))], (), "ops").arrays["A"].digits.digits
    assert [(digit.name, digit.extent) for digit in digits] == [("a", 3), ("b", 4)]


def test_a_linear_shuffle_inverts_its_matrix_over_gf2() -> None:
    """The XOR swizzle ``col' = col ^ row`` on 2-bit indices is its own inverse; a general one is not."""
    swizzle = ((1, 0, 0, 0), (0, 1, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1))
    assert gf2_inverse(swizzle) == swizzle
    skew: BitMatrix = ((1, 1, 0), (0, 1, 1), (0, 0, 1))
    inverse = gf2_inverse(skew)
    assert inverse is not None
    product = [[sum(skew[r][k] * inverse[k][c] for k in range(3)) % 2 for c in range(3)] for r in range(3)]
    assert product == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert gf2_inverse(((1, 1), (1, 1))) is None
    assert LinearShuffle("A", ("i0", "i1"), (2, 1), skew).inverse(()).matrix == inverse


def test_a_request_reads_its_precisions_formats_and_locations() -> None:
    requests = Requests(
        Startup(("openblas",), ("P",)),
        (Cast("A", Precision.FP16), Cast("A", Precision.FP32), Format("M", "csr"), Place("A", Location.DEVICE)),
    )
    assert requests.distributed
    assert requests.precisions() == {"A": Precision.FP32}
    assert requests.formats() == {"M": "csr"}
    assert requests.locations() == {"A": Location.DEVICE}


def test_an_index_expression_evaluates_with_python_floor_semantics() -> None:
    names = {"i0": -3, "P0": 4}
    assert eval_index("i0 // 2 + i0 % P0", names, "t") == -2 + 1
    assert eval_index("(5 ^ 3) << 1 | min(P0, 7)", names, "t") == ((5 ^ 3) << 1) | 4
    assert eval_index("root(P0 * 16, 3)", names, "t") == 4
    with pytest.raises(ValueError, match="names 'N'"):
        eval_index("N + 1", names, "t")
    with pytest.raises(ValueError, match="uses Call"):
        eval_index("min(P0)", names, "t")


def test_block_cyclic_of_width_one_lowers_as_cyclic() -> None:
    """The short form's ``block_cyclic`` takes ``block_size`` 1 (its schema allows it): that is cyclic, at
    every grid extent, and not a refusal of the width-1 digit its two cuts would leave."""
    width_one = Distribute("A", 0, dim=0, scheme=Scheme.BLOCK_CYCLIC, block_size=1)
    for p in (1, 2, 4):
        assert lowered([width_one], A2, [p]) == {"A": [AxisSplit(0, Scheme.CYCLIC, 1), None]}


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("P0 // 0", "divides by zero"),
        ("P0 % (P0 - 4)", "divides by zero"),
        ("root((1 << 1000) * (1 << 100), 2)", None),
        ("root(P0, 1 << 70)", None),
        ("1 << (1 << 40)", "more than 1024 bits"),
        ("1 << (P0 - 5)", r"^t: '1 << \(P0 - 5\)' shifts by -1; a shift count must be >= 0"),
        ("P0 >> (P0 - 5)", r"^t: 'P0 >> \(P0 - 5\)' shifts by -1"),
        ("root(P0 - 5, 2)", r"^t: 'root\(P0 - 5, 2\)': root\(-1, 2\) needs a non-negative value"),
    ],
)
def test_an_index_expression_fault_is_a_value_error_at_once(text: str, match: str | None) -> None:
    """Every expression a request can write evaluates quickly to an int or a ValueError naming it: a
    division by zero, a float overflow in ``root`` or an unbounded power is never another exception or
    a hang."""
    names = {"P0": 4}
    if match is not None:
        with pytest.raises(ValueError, match=match):
            eval_index(text, names, "t")
    else:
        assert isinstance(eval_index(text, names, "t"), int)


def test_root_is_the_exact_integer_root() -> None:
    assert eval_index("root((1 << 1000) * (1 << 100), 2)", {}, "t") == 1 << 550
    assert eval_index("root(P0, 1 << 70)", {"P0": 4}, "t") == 1
    for value in range(300):
        for degree in range(1, 6):
            root = eval_index(f"root({value}, {degree})", {}, "t")
            assert root**degree <= value < (root + 1) ** degree


if __name__ == "__main__":
    test_the_three_schemes_lower_from_their_primitive_operations()
    test_the_short_form_is_the_primitive_operations()
    test_a_grid_factor_re_evaluates_at_every_rank_count()
    test_a_grid_is_extents_over_the_rank_count()
    test_the_default_layout_raises_to_operations_that_lower_back(1)
    test_the_default_layout_raises_to_operations_that_lower_back(2)
    test_the_default_layout_raises_to_operations_that_lower_back(3)
    test_operations_see_what_the_previous_ones_left()
    test_a_zip_of_one_precision_is_a_field_dimension()
    test_a_zip_compares_element_types_not_casts()
    test_an_inner_digit_blocks_only_by_a_divisor_of_its_extent()
    test_a_digit_of_extent_one_under_an_equal_stride_is_inner(
        [Block("A", "i0", "1", ("a", "b")), Block("A", "b", "3", ("c", "d"))]
    )
    test_a_shuffle_takes_root_over_grid_expressions_only()
    test_unzip_along_a_dimension_splits_an_array()
    test_a_complex_array_is_one_element_and_a_struct()
    test_a_non_row_major_local_order_is_refused_with_the_permute_that_fixes_it()
    test_an_operation_that_cannot_apply_is_refused_by_name([Pad("A", "i0", "4")], "pad is not implemented yet")
    test_an_operation_that_cannot_apply_is_refused_by_name([Cast("Q", Precision.FP32)], "no array 'Q'")
    test_a_malformed_operation_is_refused_when_it_is_made(lambda: Distribute("A", 0), "either the digit")
    test_every_digit_operation_has_its_inverse()
    test_unblock_and_unsplit_undo_their_cuts_in_the_digit_tuple()
    test_unblock_of_a_padded_outermost_block_restores_the_dimensions_extent()
    test_a_linear_shuffle_inverts_its_matrix_over_gf2()
    test_a_request_reads_its_precisions_formats_and_locations()
    test_an_index_expression_evaluates_with_python_floor_semantics()
    test_block_cyclic_of_width_one_lowers_as_cyclic()
    for text, match in (
        ("P0 // 0", "divides by zero"),
        ("P0 % (P0 - 4)", "divides by zero"),
        ("root((1 << 1000) * (1 << 100), 2)", None),
        ("root(P0, 1 << 70)", None),
        ("1 << (1 << 40)", "more than 1024 bits"),
        ("1 << (P0 - 5)", r"^t: '1 << \(P0 - 5\)' shifts by -1; a shift count must be >= 0"),
        ("P0 >> (P0 - 5)", r"^t: 'P0 >> \(P0 - 5\)' shifts by -1"),
        ("root(P0 - 5, 2)", r"^t: 'root\(P0 - 5, 2\)': root\(-1, 2\) needs a non-negative value"),
    ):
        test_an_index_expression_fault_is_a_value_error_at_once(text, match)
    test_root_is_the_exact_integer_root()
