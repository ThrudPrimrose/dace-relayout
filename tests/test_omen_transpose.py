# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The OMEN transpose experiment's size and payload bookkeeping, without a build."""

import importlib.util
import pathlib

import pytest

from tests.conftest import mpi_or_skip

OMEN = pathlib.Path(__file__).parents[1] / "examples" / "initial_experiments" / "omen_transpose.py"

pytestmark = pytest.mark.mpi


def omen():
    """The experiment script as a module: examples/ is not an importable package."""
    mpi_or_skip()
    spec = importlib.util.spec_from_file_location("omen_transpose", OMEN)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_three_configurations_are_distinct() -> None:
    module = omen()
    assert set(module.CONFIGS) == {"identity", "phase2", "precomm"}
    assert module.CONFIGS["identity"] == {}
    assert module.CONFIGS["phase2"]["operations"]
    assert len(module.CONFIGS["precomm"]["operations"]) == 3


def test_size_overrides_must_split_evenly_over_the_ranks() -> None:
    module = omen()
    size = module.size_for("S", 2, nkz=8, ne=8, scale=1)
    assert size["Nkz"] == 8 and size["NE"] == 8
    with pytest.raises(ValueError, match="must both divide"):
        module.size_for("S", 2, nkz=5, ne=8, scale=1)
    with pytest.raises(ValueError, match="scale must be positive"):
        module.size_for("S", 2, nkz=None, ne=None, scale=0)


def test_the_alltoall_payload_is_counted_once_per_rank() -> None:
    module = omen()
    symbols = {"P": 2, "Nkzl": 2, "NEl": 2, "NA": 2, "Norb": 2}
    assert module.payload_bytes(symbols) == 2 * 2 * 2 * 2 * 2 * 2 * 16
