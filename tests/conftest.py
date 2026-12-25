# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared test helpers."""

import ast
import importlib.util
import inspect
import os
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import dace
import pytest

from relayout.flavour import EXTENDED
from relayout.ops import Block, LinearShuffle, Operation, Pad, Permute, Shuffle, Split, Unblock, Unpad, Unsplit


def pytest_configure() -> None:
    """Give each pytest-xdist worker its own DaCe build folder: tests reuse SDFG names, and two workers building
    the same name in one folder overwrite each other's library."""
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is not None:
        dace.Config.set("default_build_folder", value=str(Path(str(dace.Config.get("default_build_folder"))) / worker))


def pytest_ignore_collect(collection_path: Path) -> bool:
    """On spcl's dace, do not import a test module marked ``extended`` as a whole: it imports modules only
    dace-extended has at its top, so collecting it would fail."""
    return (
        not EXTENDED
        and collection_path.suffix == ".py"
        and "\npytestmark = pytest.mark.extended\n" in collection_path.read_text()
    )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip the tests marked ``extended`` on spcl's dace: a feature gate, the tests run on dace-extended."""
    if EXTENDED:
        return
    skip = pytest.mark.skip(reason="needs dace-extended (extra 'dace-extended')")
    for item in items:
        if "extended" in item.keywords:
            item.add_marker(skip)


def load_example(path: Path, name: str) -> ModuleType:
    """Import an examples/ script as a module: examples/ is not an importable package.

    Its directory is importable, as it is when the script runs, so scripts can import their siblings.
    """
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def mpi_or_skip() -> Any:  # noqa: ANN401  # the mpi4py.MPI module
    """mpi4py's ``MPI``, or a skip when the ``mpi`` extra or an MPI library is missing."""
    if importlib.util.find_spec("mpi4py") is None:
        pytest.skip("no mpi4py (extra 'mpi')")
    try:
        from mpi4py import MPI  # pyright: ignore[reportMissingImports]  # optional dependency
    except RuntimeError as exc:
        pytest.skip(f"mpi4py finds no MPI library: {str(exc).splitlines()[0]}")
    return MPI


@dataclass(frozen=True, slots=True)
class Rewritten:
    """A Python kernel after a pass: the compiled function and its source."""

    function: Callable[..., Any]
    source: str


def rewritten(function: Callable[..., Any], transform: Callable[[ast.Module], object]) -> Rewritten:
    """``function`` parsed from its source, ``transform`` applied to the module, compiled in ``function``'s module
    namespace (the rewritten function sees its module, as the original does)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    transform(tree)
    source = ast.unparse(ast.fix_missing_locations(tree))
    namespace = dict(function.__globals__)
    exec(compile(source, f"<rewritten {function.__name__}>", "exec"), namespace)  # noqa: S102  # the test's own kernel
    return Rewritten(namespace[function.__name__], source)


def flang_missing() -> bool:
    """The Fortran frontend needs the checkout group ``fortran`` and an LLVM flang."""
    if importlib.util.find_spec("dace_fortran") is None:
        return True
    from dace_fortran.llvm_toolchain import find_flang  # pyright: ignore[reportMissingImports]  # optional dependency

    return find_flang() is None


def variant(sdfg: object, suffix: str) -> None:
    """Name ``sdfg`` and every SDFG nested in it after one variant: dace keeps one library per build path
    in a process, so a second variant of a program under the same name would run the first's library."""
    for inner in sdfg.all_sdfgs_recursive():  # type: ignore[attr-defined]
        inner.name = f"{inner.name}_{suffix}"


#: Every single-node digit operation on a 2-D array ``A`` (rows ``i0``, columns ``i1``), alone, composed and undone
#: by its inverse (``split`` alone only lays bands out for a distribution, tests/test_ops.py; with its ``unsplit`` it
#: is in ``inverses``): the cases each layout check (index map, conversion kernels, SDFG and Python passes, MPI
#: transfers) runs over. Valid at any extents, so the MPI tests use them on ``[P, N]``; the fixed-shape tests use
#: :data:`LAYOUT_SHAPE`, where ``block_ragged`` leaves dead cells.
LAYOUT_CASES: dict[str, list[Operation]] = {
    "permute": [Permute("A", ("i1", "i0"))],
    "block": [Block("A", "i1", "2", ("o", "f"))],
    "block_ragged": [Block("A", "i1", "4", ("o", "f"))],
    "pad": [Pad("A", "i1", "3")],
    "shuffle": [Block("A", "i1", "2", ("o", "f")), Shuffle("A", ("f",), ("1 - f",), ("1 - f",))],
    "linear_shuffle": [
        Block("A", "i1", "2", ("o", "c")),
        Block("A", "i0", "2", ("r", "w")),
        LinearShuffle("A", ("w", "c"), (1, 1), ((1, 0), (1, 1))),
    ],
    "composed": [Block("A", "i1", "2", ("o", "f")), Pad("A", "i0", "1"), Permute("A", ("o", "i0", "f"))],
    # every inverse: unpad, unblock and unsplit undo their cut, the permutations around them stay
    "inverses": [
        Block("A", "i1", "2", ("o", "f")),
        Pad("A", "i0", "1"),
        Permute("A", ("f", "i0", "o")),
        Unpad("A", "i0", "1"),
        Permute("A", ("i0", "o", "f")),
        Unblock("A", ("o", "f"), "2", "i1"),
        Split("A", "i0", "2", ("b", "w")),
        Unsplit("A", ("b", "w"), "2", "i0"),
        Permute("A", ("i1", "i0")),
    ],
    # an unblock that leaves another cut in place, and a pad on a fine digit
    "partial_inverse": [
        Block("A", "i1", "2", ("o", "f")),
        Block("A", "i0", "2", ("p", "g")),
        Permute("A", ("o", "p", "g", "f")),
        Permute("A", ("p", "g", "o", "f")),
        Unblock("A", ("p", "g"), "2", "i0"),
        Pad("A", "f", "1"),
    ],
}

#: The logical shape the fixed-shape layout checks use.
LAYOUT_SHAPE = (4, 6)
