# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""How a library node takes an operand stored permuted (:mod:`relayout.rules` on dace's library nodes):
it flips a flag or renames its axes, or the layout is refused by name.
"""

from collections.abc import Callable, Sequence
from typing import Any

import dace
from dace import nodes, subsets, symbolic
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.linalg import TensorDot, TensorTranspose
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.libraries.comm.nodes.node import CommNode
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState

from relayout.flavour import EXTENDED
from relayout.passes.sdfg.common import LayoutError, as_expr, as_range, data_name, keeps_prior_operand
from relayout.passes.sdfg.placement import Placement
from relayout.rules import einsum_operand, flips_transpose, transpose_axes

__all__ = ["LIBRARY_RULES", "library_rule"]


def blas_rule(state: SDFGState, node: Gemm | MatMul, connector: str, perm: tuple[int, ...], output: bool) -> None:
    """A 2-D BLAS operand stored transposed toggles its transpose flag (``transA`` / ``transB``); an
    output stored transposed swaps the operands, ``C^T = op(B)^T op(A)^T``. The prior value it adds to
    (``_c``, or ``_cin``) follows when it is the same array and is refused otherwise."""
    if not flips_transpose(perm):
        return
    if connector == "_a":
        node.transA = not node.transA
    elif connector == "_b":
        node.transB = not node.transB
    else:
        keeps_prior_operand(state, node, ("_c", "_cin"))
        if not output:
            return
        for edge in state.in_edges(node):
            if edge.dst_conn in ("_a", "_b"):
                edge.dst_conn = "_b" if edge.dst_conn == "_a" else "_a"
        node.transA, node.transB = not node.transB, not node.transA


def einsum_rule(state: SDFGState, node: Einsum, connector: str, perm: tuple[int, ...], output: bool) -> None:
    """An einsum operand (or its output) stored permuted names its subscripts in stored order."""
    parts = node.einsum_str.partition("->")
    groups = [group.strip() for group in parts[0].split(",")]
    result = parts[2]
    if connector.startswith("_ein"):
        k = sorted(c for c in node.in_connectors if c.startswith("_ein")).index(connector)
        groups[k] = einsum_operand(groups[k], perm)
    else:
        result = einsum_operand(result.strip(), perm)
    node.einsum_str = f"{','.join(groups)}->{result.strip()}"


def tensor_transpose_rule(
    state: SDFGState, node: TensorTranspose, connector: str, perm: tuple[int, ...], output: bool
) -> None:
    """``out = transpose(inp, axes)`` with ``inp`` (or ``out``) stored permuted."""
    axes = list(node.axes)
    node.axes = list(transpose_axes(axes, perm)) if connector == "_inp_tensor" else [axes[k] for k in perm]


def operand_rank(state: SDFGState, node: nodes.LibraryNode, connector: str) -> int:
    edge = next(e for e in state.in_edges(node) if e.dst_conn == connector)
    return len(as_range(edge.data.subset))


def tensor_dot_rule(state: SDFGState, node: TensorDot, connector: str, perm: tuple[int, ...], output: bool) -> None:
    """A contraction with an operand (or its output) stored permuted: one letter per operand axis,
    shared by each contracted pair; the stored order renames the contracted axes, and ``permutation``
    keeps the output's axes where they were."""
    letters = iter("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    left = [next(letters) for _ in range(operand_rank(state, node, "_left_tensor"))]
    right: list[str] = [""] * operand_rank(state, node, "_right_tensor")
    for a, b in zip(node.left_axes, node.right_axes, strict=True):
        right[b] = left[a]
    right = [label or next(letters) for label in right]
    pairs = [left[a] for a in node.left_axes]

    def standard(lhs: list[str], rhs: list[str]) -> list[str]:
        return [c for c in lhs if c not in pairs] + [c for c in rhs if c not in pairs]

    old = standard(left, right)
    out = [old[k] for k in (node.permutation or range(len(old)))]
    if connector == "_out_tensor":
        out = [out[k] for k in perm]
    elif connector == "_left_tensor":
        left = list(einsum_operand("".join(left), perm))
    else:
        right = list(einsum_operand("".join(right), perm))
    node.left_axes = [left.index(c) for c in pairs]
    node.right_axes = [right.index(c) for c in pairs]
    new = standard(left, right)
    permutation = [new.index(c) for c in out]
    node.permutation = None if permutation == list(range(len(permutation))) else permutation


def reduce_rule(state: SDFGState, node: Reduce, connector: str, perm: tuple[int, ...], output: bool) -> None:
    """A reduction of an input stored permuted reduces the stored positions of its axes (``None``: all of them), as
    long as the axes it keeps stay in their order (the output's; an axis of extent 1 has none unless the output has
    it too, since the expansion pairs them by position); an output stored permuted is refused."""
    if node.axes is None and not output:
        return
    axes: list[int] = node.axes or []
    kept_order: list[int] = []
    if not output:
        given, made = (
            as_range(next(e.data for e in edges if not e.data.is_empty()).subset).size()
            for edges in (state.in_edges(node), state.out_edges(node))
        )
        squeezed = len(made) < len(perm) - len(axes)
        kept_order = [
            axis for axis, size in zip(perm, given, strict=True) if axis not in axes and not (squeezed and size == 1)
        ]
    if output or kept_order != sorted(kept_order):
        raise LayoutError(f"{state.label}: reduce {node.label!r} cannot keep its output order under this layout")
    node.axes = sorted(perm.index(axis) for axis in axes)


def fill_rule(state: SDFGState, node: FillLibraryNode, connector: str, perm: tuple[int, ...], output: bool) -> None:
    """A constant written over a contiguous run of the stored array is the same in any order; the node requires the
    run, so a part of the array the stored order spreads out is refused."""
    if not output:
        return  # the fill value: one element
    edge = next(e for e in state.out_edges(node) if e.src_conn == connector)
    sizes, shape = as_range(edge.data.subset).size(), state.sdfg.arrays[data_name(edge.data)].shape
    first = next((axis for axis, size in enumerate(sizes) if size != 1), len(sizes))
    if any(symbolic.simplify(as_expr(sizes[k]) - as_expr(shape[k])) != 0 for k in range(first + 1, len(sizes))):
        raise LayoutError(f"{state.label}: fill {node.label!r} writes part of a permuted array, maybe not contiguous")


#: Library node type -> how it takes an operand (by connector) stored permuted.
LIBRARY_RULES: dict[type, Callable[[SDFGState, Any, str, tuple[int, ...], bool], None]] = {
    Gemm: blas_rule,
    MatMul: blas_rule,
    Einsum: einsum_rule,
    TensorTranspose: tensor_transpose_rule,
    TensorDot: tensor_dot_rule,
    Reduce: reduce_rule,
    FillLibraryNode: fill_rule,
}
if EXTENDED:  # Syrk and Symm exist only in dace-extended, so spcl's dace has no such node to lay out
    from relayout.passes.sdfg.symmetric_rules import SYMMETRIC_RULES

    LIBRARY_RULES.update(SYMMETRIC_RULES)


#: The nodes whose axes count every dimension of an operand's memlet; the others drop the ones it fixes.
COUNT_EVERY_DIMENSION = (Reduce, TensorDot, TensorTranspose, FillLibraryNode)


def operand_permutation(perm: tuple[int, ...], memlet: dace.Memlet, shape: Sequence[object]) -> tuple[int, ...]:
    """``perm`` as the operand ``memlet`` reads sees it: for a slice (a memlet over less than the stored ``shape``),
    the stored order of the dimensions it spans, the ones it fixes to one index dropped; ``perm`` for the whole
    array."""
    assert isinstance(memlet.subset, subsets.Range), "a library operand's memlet has a range subset"
    sizes = memlet.subset.size()
    if all(symbolic.simplify(size - extent) == 0 for size, extent in zip(sizes, shape, strict=True)):
        return perm
    spanned = [axis for axis, size in enumerate(sizes) if size != 1]
    logical = sorted(perm[axis] for axis in spanned)
    return tuple(logical.index(perm[axis]) for axis in spanned)


def library_rule(state: SDFGState, edge: MultiConnectorEdge[dace.Memlet], placement: Placement) -> None:
    """A library node at ``edge`` takes the placement by its rule, or the placement is refused."""
    for node, connector in ((edge.src, edge.src_conn), (edge.dst, edge.dst_conn)):
        if not isinstance(node, nodes.LibraryNode) or isinstance(node, CommNode):
            continue
        perm = placement.permutation()
        rule = LIBRARY_RULES.get(type(node))
        if rule is None or perm is None:
            raise LayoutError(
                f"{state.label}: library node {node.label!r} ({type(node).__name__}) has no rule for this layout"
            )
        library: Any = node  # its properties are dace's, which no stub types
        if type(node) not in COUNT_EVERY_DIMENSION:
            perm = operand_permutation(perm, edge.data, state.sdfg.arrays[data_name(edge.data)].shape)
        elif perm != tuple(range(len(perm))) and any(
            prop.attr_name.endswith("_dims") and dims is not None for prop, dims in library.properties()
        ):
            raise LayoutError(f"{state.label}: {node.label!r} names the dimensions of its operands' slices")
        if perm != tuple(range(len(perm))):
            rule(state, node, connector, perm, node is edge.src)
