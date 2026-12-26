# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""How the symmetric BLAS library nodes (``Syrk``, ``Symm``, only in dace-extended) take an operand stored permuted.
Imported by :mod:`relayout.passes.sdfg.library_rules` on dace-extended only.
"""

from collections.abc import Callable
from typing import Any

from dace.libraries.blas.nodes.symm import Symm
from dace.libraries.blas.nodes.syrk import Syrk
from dace.sdfg.state import SDFGState

from relayout.passes.sdfg.common import LayoutError, keeps_prior_operand
from relayout.rules import flips_transpose

__all__ = ["SYMMETRIC_RULES"]


def syrk_rule(state: SDFGState, node: Syrk, connector: str, perm: tuple[int, ...], output: bool) -> None:
    """``C = alpha op(A) op(A)^T + beta C``: ``A`` stored transposed toggles ``transA``; ``C`` stored transposed
    keeps the same symmetric update in the other triangle (``uplo``), flipped once, on its output edge. A prior value
    from another array than ``C`` is refused."""
    if not flips_transpose(perm):
        return
    if connector == "_A":
        node.transA = not node.transA
        return
    keeps_prior_operand(state, node, ("_Cin",))
    if output:
        node.uplo = not node.uplo


def symm_rule(state: SDFGState, node: Symm, connector: str, perm: tuple[int, ...], output: bool) -> None:
    """``C = alpha A B + beta C`` with ``A`` symmetric: ``A`` stored transposed is the same matrix with its
    other triangle referenced (``uplo``); ``B`` or ``C`` stored transposed has no flag and is refused."""
    if not flips_transpose(perm):
        return
    if connector != "_A":
        raise LayoutError(f"{state.label}: Symm {node.label!r} takes {connector!r} only as it is; lay out A")
    node.uplo = not node.uplo


#: Library node type -> how it takes an operand (by connector) stored permuted.
SYMMETRIC_RULES: dict[type, Callable[[SDFGState, Any, str, tuple[int, ...], bool], None]] = {
    Syrk: syrk_rule,
    Symm: symm_rule,
}
