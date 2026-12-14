# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which DaCe is installed. relayout runs on spcl's ``dace`` (extra ``main``) or on ``dace-extended`` (extra
``extended``), never both and never neither. The features built on a module only DaCe extended has call
:func:`extended_only` first, so spcl's ``dace`` gets one error that names the extra.
"""

import importlib.util

__all__ = ["EXTENDED", "ExtendedOnlyError", "extended_only"]

if importlib.util.find_spec("dace") is None:
    raise ImportError(
        "relayout needs DaCe and installs none by itself: install `dace-relayout[main]` (spcl's dace) or "
        "`dace-relayout[extended]` (dace-extended)"
    )

#: Whether the installed DaCe is dace-extended (``dace.ordered`` is one of the modules only it has).
EXTENDED = importlib.util.find_spec("dace.ordered") is not None


class ExtendedOnlyError(ImportError):
    """A feature that needs dace-extended ran on spcl's dace."""


def extended_only(feature: str) -> None:
    """Raise :class:`ExtendedOnlyError` naming ``feature`` unless dace-extended is installed."""
    if not EXTENDED:
        raise ExtendedOnlyError(
            f"{feature} needs dace-extended, but spcl's dace is installed: install `dace-relayout[extended]` "
            "instead of `dace-relayout[main]`"
        )
