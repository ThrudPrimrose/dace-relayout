# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""How a library call absorbs a laid-out operand, independent of the pass.

An operand ``X`` stored permuted is the buffer ``S = transpose(X, perm)``: axis ``k`` of ``S`` is axis
``perm[k]`` of ``X`` (:meth:`relayout.layout.IndexMap.permutation`). A call on ``X`` becomes the same
call on ``S`` with its axis arguments renamed: a transpose composes, an einsum operand reorders its
subscripts, a contraction or a reduction renames its axes, a 2-D BLAS operand flips its transpose
flag. Each rule is a pure function of the call's arguments; the Python and SDFG passes apply them
to their own call forms. A layout that is not a permutation is not absorbed by any call: the pass
converts the operand (:mod:`relayout.convert`) or refuses.
"""

from collections.abc import Sequence

__all__ = ["contracted_axes", "einsum_operand", "flips_transpose", "inverse", "transpose_axes"]


def inverse(perm: Sequence[int]) -> tuple[int, ...]:
    """Return the inverse permutation satisfying ``inverse(perm)[perm[k]] == k``.

    :param perm: Axis permutation.
    :return: Inverse permutation.
    """
    out = [0] * len(perm)
    for k, axis in enumerate(perm):
        out[axis] = k
    return tuple(out)


def transpose_axes(axes: Sequence[int], perm: Sequence[int]) -> tuple[int, ...]:
    """Rewrite ``transpose(X, axes)`` as a transpose of ``S = transpose(X, perm)``.

    :param axes: Logical transpose axes.
    :param perm: Stored layout permutation of ``X``.
    :return: Composed transpose axes on ``S``.
    """
    back = inverse(perm)
    return tuple(back[axis] for axis in axes)


def einsum_operand(subscripts: str, perm: Sequence[int]) -> str:
    """Permute an einsum operand's subscript string to match ``S = transpose(X, perm)``.

    :param subscripts: Logical subscript string (one letter per axis of ``X``).
    :param perm: Stored layout permutation of ``X``.
    :return: Reordered subscript string for ``S``.
    :raises ValueError: If ``len(subscripts) != len(perm)``.
    """
    if len(subscripts) != len(perm):
        raise ValueError(f"einsum operand {subscripts!r} has {len(subscripts)} axes, the layout {len(perm)}")
    return "".join(subscripts[axis] for axis in perm)


def contracted_axes(axes: Sequence[int], perm: Sequence[int]) -> tuple[int, ...]:
    """Map logical contraction or reduction axes of ``X`` to axes of ``S = transpose(X, perm)``.

    :param axes: Logical axis indices.
    :param perm: Stored layout permutation of ``X``.
    :return: Corresponding axis indices on ``S``.
    """
    back = inverse(perm)
    return tuple(back[axis] for axis in axes)


def flips_transpose(perm: Sequence[int]) -> bool:
    """Return whether a 2-D BLAS operand permutation flips its transpose flag.

    :param perm: 2-D layout permutation (``(0, 1)`` or ``(1, 0)``).
    :return: ``True`` for ``(1, 0)``, ``False`` for ``(0, 1)``.
    :raises ValueError: If ``perm`` is not a 2-D permutation.
    """
    if tuple(perm) not in ((0, 1), (1, 0)):
        raise ValueError(f"a BLAS operand's layout must be a 2-D permutation, not {tuple(perm)}")
    return tuple(perm) == (1, 0)
