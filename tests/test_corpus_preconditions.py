# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Degenerate-size preconditions of the corpus input generators."""

import pytest

from relayout.corpus import k10_omen_windowed_contraction, k11_thomas, k17_knn_bruteforce


def test_windowed_contraction_rejects_an_empty_window() -> None:
    with pytest.raises(ValueError, match="NE"):
        k10_omen_windowed_contraction.make_inputs(na=2, ne=2)


def test_thomas_rejects_zero_levels() -> None:
    with pytest.raises(ValueError, match="K"):
        k11_thomas.make_inputs(k=0, nb=4)


def test_knn_rejects_an_empty_reference_set() -> None:
    with pytest.raises(ValueError, match="NR"):
        k17_knn_bruteforce.make_inputs(nr=0, nq=5)
