# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The symmetric BLAS library nodes (dace-extended only) take an operand stored permuted."""

import numpy as np
import pytest
from dace.libraries.blas.nodes.symm import Symm
from dace.libraries.blas.nodes.syrk import Syrk

from relayout.passes.sdfg.common import LayoutError
from relayout.passes.sdfg.relayout_array import relayout_array
from tests.test_sdfg_relayout_array import library_sdfg, transposed

pytestmark = pytest.mark.extended


def test_syrk_and_symm_absorb_a_transposed_operand() -> None:
    """Syrk: A and C transposed (trans and uplo flip); Symm: A transposed (uplo flips)."""
    rng = np.random.default_rng(8)
    a = rng.standard_normal((4, 3))
    syrk = library_sdfg(
        "laid_syrk",
        Syrk("syrk", uplo=False, transA=False),
        {"_A": ("A", (4, 3)), "_Cin": ("C", (4, 4)), "_Cout": ("C", (4, 4))},
    )
    relayout_array(syrk, "A", transposed("A", (4, 3)))
    relayout_array(syrk, "C", transposed("C", (4, 4)))
    syrk.expand_library_nodes()
    c = np.zeros((4, 4))
    syrk(A=a.copy(), C=c)
    np.testing.assert_allclose(np.tril(c), np.tril(a @ a.T))

    s = rng.standard_normal((4, 4))
    s = s + s.T
    b = rng.standard_normal((4, 2))
    symm = library_sdfg(
        "laid_symm",
        Symm("symm", side=False, uplo=False),
        {"_A": ("A", (4, 4)), "_B": ("B", (4, 2)), "_Cin": ("C", (4, 2)), "_Cout": ("C", (4, 2))},
    )
    relayout_array(symm, "A", transposed("A", (4, 4)))
    symm.expand_library_nodes()
    c = np.zeros((4, 2))
    symm(A=np.tril(s) + np.triu(rng.standard_normal((4, 4)), 1), B=b, C=c)
    np.testing.assert_allclose(c, s @ b)


@pytest.mark.parametrize("laid", ["C", "D"])
def test_an_update_of_another_array_than_it_adds_to_is_refused(laid: str) -> None:
    """Reproducer (never remove): the triangle flipped for the result alone, or the prior value kept its own."""
    node = Syrk("syrk", uplo=False, transA=False)
    sdfg = library_sdfg("syrk_apart", node, {"_A": ("A", (4, 3)), "_Cin": ("D", (4, 4)), "_Cout": ("C", (4, 4))})
    with pytest.raises(LayoutError, match="adds to one array and writes another"):
        relayout_array(sdfg, laid, transposed(laid, (4, 4)))
