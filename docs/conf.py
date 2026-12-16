# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sphinx configuration for dace-relayout documentation (aligned with DaCe's doc style)."""

import importlib.metadata
import logging as _logging
import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "DaCe Relayout"
copyright = "2026, Scalable Parallel Computing Laboratory, ETH Zurich"
author = "Scalable Parallel Computing Laboratory, ETH Zurich and the relayout authors"

try:
    release = importlib.metadata.version("dace-relayout")
except importlib.metadata.PackageNotFoundError:
    release = "0.5.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx_autodoc_typehints",
    "sphinx.ext.mathjax",
    "sphinx_rtd_theme",
]

autodoc_mock_imports = ["mpi4py", "cupy", "dace_fortran", "hpcagent_bench"]


class _SympyClassVarForwardRefFilter(_logging.Filter):
    _signatures = ("name 'ClassVar' is not defined", "name 'JsonValue' is not defined")

    def filter(self, record: _logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return not any(sig in msg for sig in self._signatures)


_filter = _SympyClassVarForwardRefFilter()
for _name in ("sphinx", "sphinx_autodoc_typehints"):
    _logging.getLogger(_name).addFilter(_filter)

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
master_doc = "index"
numfig = True

rst_prolog = """
.. role:: pycode(code)
  :language: python
  :class: code-literal

"""
