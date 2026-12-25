# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The two DaCe flavours: no DaCe is one error naming both extras, and a feature only dace-extended has says so."""

import subprocess
import sys

import pytest

from relayout.flavour import EXTENDED, ExtendedOnlyError, extended_only


def test_importing_relayout_without_dace_names_both_extras() -> None:
    # the flavour is read from the installed distributions: report neither dace nor dace-extended as installed
    hide = (
        "from importlib import metadata; real = metadata.distribution\n"
        "def distribution(name):\n"
        "    if name in ('dace', 'dace-extended'): raise metadata.PackageNotFoundError(name)\n"
        "    return real(name)\n"
        "metadata.distribution = distribution\n"
        "import relayout"
    )
    result = subprocess.run(
        [sys.executable, "-c", hide],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "ImportError" in result.stderr
    assert "dace-relayout[dace]" in result.stderr
    assert "dace-relayout[dace-extended]" in result.stderr


@pytest.mark.skipif(EXTENDED, reason="the error fires on spcl's dace only")
def test_extended_only_features_name_the_extra_on_spcl_dace() -> None:
    with pytest.raises(ExtendedOnlyError, match=r"dace-relayout\[dace-extended\]"):
        extended_only("a feature")
    with pytest.raises(ExtendedOnlyError, match=r"relayout\.passes\.sdfg\.prepare needs dace-extended"):
        import relayout.passes.sdfg.prepare  # noqa: F401
