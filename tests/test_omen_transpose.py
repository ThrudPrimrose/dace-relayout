# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The OMEN transpose experiment's size and payload bookkeeping, without a build."""

import pathlib
from types import ModuleType

import pytest

from relayout.corpus.omen_sse.sse_mpi import sse_mpi
from tests.conftest import load_example, mpi_or_skip

OMEN = pathlib.Path(__file__).parents[1] / "examples" / "initial_experiments" / "omen_transpose.py"


def omen() -> ModuleType:
    """The experiment script as a module: examples/ is not an importable package."""
    mpi_or_skip()  # import guard: the script imports mpi4py at top level
    return load_example(OMEN, "omen_transpose")


@pytest.mark.mpi
@pytest.mark.extended
@pytest.mark.parametrize(("name", "laid_out"), [("identity", 0), ("phase2", 1), ("precomm", 3)])
def test_a_configuration_applies_to_the_program(name: str, laid_out: int) -> None:
    """Each configuration lays out the arrays its requests name, and the program stays valid."""
    module = omen()
    assert set(module.CONFIGS) == {"identity", "phase2", "precomm"}
    before, sdfg = sse_mpi.to_sdfg(simplify=True), module.build(name)()
    sdfg.validate()
    shapes = {array: before.arrays[array].shape for array in ("send", "recv", "Gk")}
    assert sum(sdfg.arrays[array].shape != shape for array, shape in shapes.items()) == laid_out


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
