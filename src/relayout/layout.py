# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One array's layout as index arithmetic.

Every pass and kernel generator reads this model. An :class:`IndexMap` places a logical row-major array in a
laid-out buffer. Each physical axis is one mixed-radix digit ``(i[dim] // stride) % live`` of the logical index. The
axis holds ``live + pad`` cells. A :class:`Renumber` maps the values of some axes through a bijection, such as an
XOR swizzle.

Both directions are index expressions (:meth:`IndexMap.physical`, :meth:`IndexMap.logical`).
:func:`relayout.ops.check_index_expr` defines their grammar. The AST rewrite puts them into subscripts. The SDFG
rewrite puts them into memlets. :mod:`relayout.convert` puts them into conversion kernels.
"""

import ast
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from relayout.expr import eval_index

__all__ = [
    "Axis",
    "IndexMap",
    "Renumber",
    "add",
    "ceil_div",
    "div",
    "linear",
    "mod",
    "mul",
    "rows_outermost",
    "substitute",
]


def is_int(text: str) -> bool:
    return text.lstrip("-").isdigit()


def wrap(text: str) -> str:
    """``text`` as an operand of any operator: parenthesized unless it is a name, a non-negative literal
    or a call."""
    if text.isidentifier() or text.isdigit():
        return text
    return text if isinstance(ast.parse(text, mode="eval").body, ast.Call) else f"({text})"


def term(text: str) -> str:
    """``text`` as a term of a sum: parenthesized when its outermost operator binds looser than ``+``."""
    node = ast.parse(text, mode="eval").body
    if isinstance(node, ast.BinOp) and not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)):
        return f"({text})"
    return text


def add(*terms: str) -> str:
    kept = [term(t) for t in terms if t != "0"]
    return " + ".join(kept) if kept else "0"


def mul(a: str, b: str) -> str:
    if "0" in (a, b):
        return "0"
    if a == "1":
        return b
    if b == "1":
        return a
    return f"{wrap(a)} * {wrap(b)}"


def div(a: str, b: str) -> str:
    if b == "1" or a == "0":
        return a
    if is_int(a) and is_int(b):
        return str(int(a) // int(b))
    return f"{wrap(a)} // {wrap(b)}"


def mod(a: str, b: str) -> str:
    if b == "1":
        return "0"
    return f"{wrap(a)} % {wrap(b)}"


def ceil_div(a: str, b: str) -> str:
    if b == "1":
        return a
    if is_int(a) and is_int(b):
        return str(-(-int(a) // int(b)))
    return div(add(a, str(int(b) - 1)) if is_int(b) else f"{a} + {b} - 1", b)


def linear(index: Sequence[str], extents: Sequence[str]) -> str:
    """The row-major offset of ``index`` in a buffer of ``extents``."""
    offset = "0"
    for value, extent in zip(index, extents, strict=True):
        offset = add(mul(offset, extent), value)
    return offset


def substitute(text: str, values: Mapping[str, str]) -> str:
    """``text`` with each name of ``values`` replaced by its (parenthesized) expression."""

    class Replace(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            if node.id not in values:
                return node
            return ast.parse(wrap(values[node.id]), mode="eval").body

    return ast.unparse(Replace().visit(ast.parse(text, mode="eval")))


@dataclass(frozen=True, slots=True)
class Axis:
    """One physical axis.

    It holds the digit ``(i[dim] // stride) % live`` of the logical index ``i`` in ``live + pad`` cells. ``live``
    None means the outermost digit of the dimension, ``i[dim] // stride``. The shape then gives its live extent.
    """

    name: str
    dim: int
    stride: int
    live: int | None = None
    pad: int = 0


@dataclass(frozen=True, slots=True)
class Renumber:
    """A bijection over the values of ``axes``.

    ``f`` gives the stored values, one expression per axis. ``f_inv`` gives the live values back. ``checked`` means
    a check proved the bijection. Otherwise :meth:`IndexMap.live` bounds every value from ``f_inv``.
    """

    axes: tuple[str, ...]
    f: tuple[str, ...]
    f_inv: tuple[str, ...]
    checked: bool = False


@dataclass(frozen=True, slots=True)
class IndexMap:
    """The layout of an array of logical ``shape``.

    ``axes`` lists the physical axes, outermost first. The renumberings apply to the axis values in order.
    """

    shape: tuple[str, ...]
    axes: tuple[Axis, ...]
    renumbers: tuple[Renumber, ...] = ()

    @classmethod
    def identity(cls, shape: Sequence[str]) -> "IndexMap":
        return cls(tuple(shape), tuple(Axis(f"i{d}", d, 1) for d in range(len(shape))))

    def live_extent(self, axis: Axis) -> str:
        return ceil_div(self.shape[axis.dim], str(axis.stride)) if axis.live is None else str(axis.live)

    def extents(self) -> tuple[str, ...]:
        """The laid-out buffer's shape, one extent per axis (live cells and pad)."""
        return tuple(add(self.live_extent(axis), str(axis.pad)) for axis in self.axes)

    def physical(self, index: Sequence[str]) -> tuple[str, ...]:
        """Map a logical index to its physical buffer position.

        :param index: Logical index expressions, one per logical dimension.
        :return: Physical coordinate expressions, one per physical axis.
        """
        values = {}
        for axis in self.axes:
            digit = div(index[axis.dim], str(axis.stride))
            values[axis.name] = digit if axis.live is None else mod(digit, str(axis.live))
        for renumber in self.renumbers:
            stored = [substitute(expr, values) for expr in renumber.f]
            values.update(zip(renumber.axes, stored, strict=True))
        return tuple(values[axis.name] for axis in self.axes)

    def logical(self, position: Sequence[str]) -> tuple[str, ...]:
        """Map a physical buffer position back to its logical index.

        :param position: Physical coordinate expressions, one per physical axis.
        :return: Logical index expressions, one per logical dimension.
        """
        values = {axis.name: value for axis, value in zip(self.axes, position, strict=True)}
        for renumber in reversed(self.renumbers):
            live = [substitute(expr, values) for expr in renumber.f_inv]
            values.update(zip(renumber.axes, live, strict=True))
        index = []
        for dim in range(len(self.shape)):
            terms = [mul(values[axis.name], str(axis.stride)) for axis in self.axes if axis.dim == dim]
            index.append(add(*terms))
        return tuple(index)

    def live(self, position: Sequence[str]) -> tuple[str, ...]:
        """Return conditions under which a physical position holds a live element.

        Checks that padded axes are below their live extents, unchecked renumberings stay within
        axis bounds, and blocked dimensions stay below the logical shape.

        :param position: Physical coordinate expressions, one per physical axis.
        :return: Tuple of boolean condition expressions (empty if always live).
        """
        values = {axis.name: value for axis, value in zip(self.axes, position, strict=True)}
        for renumber in reversed(self.renumbers):
            values.update(zip(renumber.axes, (substitute(e, values) for e in renumber.f_inv), strict=True))
        conditions = []
        for axis, stored in zip(self.axes, position, strict=True):
            # Pad cells lie past the live extent. Renumberings stay within it.
            if axis.pad:
                conditions.append(f"{wrap(stored)} < {wrap(self.live_extent(axis))}")
        conditions += self.renumbered_within(values)
        logical = self.logical(position)
        for dim, extent in enumerate(self.shape):
            own = [axis for axis in self.axes if axis.dim == dim]
            if len(own) > 1 and not divides(own, extent):
                conditions.append(f"{wrap(logical[dim])} < {wrap(extent)}")
        return tuple(conditions)

    def renumbered_within(self, values: Mapping[str, str]) -> list[str]:
        """The bounds that unchecked renumberings need.

        Each mapped axis must hold its ``values[axis]`` within its live extent. ``values`` maps axis names to
        expressions.
        """
        unchecked = {name for renumber in self.renumbers if not renumber.checked for name in renumber.axes}
        conditions = []
        for axis in self.axes:
            if axis.name in unchecked:
                value, extent = wrap(values[axis.name]), wrap(self.live_extent(axis))
                conditions += [f"-1 < {value}", f"{value} < {extent}"]
        return conditions

    def stored_within(self, index: Sequence[str]) -> tuple[str, ...]:
        """The conditions under which :meth:`physical` of the logical ``index`` lies in the laid-out buffer: every
        value an unchecked renumbering stores within its axis (empty = always)."""
        stored = self.physical(index)
        return tuple(self.renumbered_within({axis.name: value for axis, value in zip(self.axes, stored, strict=True)}))

    def permutation(self) -> tuple[int, ...] | None:
        """The axis permutation of this layout, or None when it cuts, pads or renumbers.

        ``axes[k]`` holds dimension ``perm[k]``.
        """
        if self.renumbers or len(self.axes) != len(self.shape):
            return None
        if any(axis.stride != 1 or axis.live is not None or axis.pad for axis in self.axes):
            return None
        return tuple(axis.dim for axis in self.axes)

    def view(self) -> tuple[tuple[str | None, ...], tuple[int, ...]] | None:
        """How to read the buffer as the logical array without a copy.

        The first result holds per physical axis the live extent to slice to (None means all). The second holds the
        physical axis of each logical dimension. A cut or a renumbering gives None.
        """
        if self.renumbers or len(self.axes) != len(self.shape):
            return None
        if any(axis.stride != 1 or axis.live is not None for axis in self.axes):
            return None
        live = tuple(self.shape[axis.dim] if axis.pad else None for axis in self.axes)
        order = tuple(next(k for k, axis in enumerate(self.axes) if axis.dim == dim) for dim in range(len(self.shape)))
        return live, order

    def is_identity(self) -> bool:
        return self.permutation() == tuple(range(len(self.shape)))

    def size(self, names: Mapping[str, int]) -> int:
        """The cell count of the buffer. ``names`` binds the shape symbols."""
        return math.prod(eval_index(extent, names, "extents") for extent in self.extents())

    def with_shape(self, shape: Sequence[str]) -> "IndexMap":
        return replace(self, shape=tuple(shape))


def divides(axes: Sequence[Axis], extent: str) -> bool:
    """Whether a dimension of ``extent`` cut into ``axes`` fills them exactly (statically known)."""
    if not is_int(extent):
        return False
    block = math.prod(axis.live for axis in axes if axis.live is not None)
    return int(extent) % block == 0


def rows_outermost(layout: IndexMap) -> bool:
    """Whether logical dimension 0 stays the outermost uncut axis.

    A collective with equal rank chunks then moves whole logical rows.
    """
    first = layout.axes[0]
    renumbered = {name for renumber in layout.renumbers for name in renumber.axes}
    alone = sum(axis.dim == 0 for axis in layout.axes) == 1
    return first.dim == 0 and first.stride == 1 and not first.pad and first.name not in renumbered and alone
