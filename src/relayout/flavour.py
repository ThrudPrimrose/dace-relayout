# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which DaCe is installed. relayout runs on spcl's ``dace`` (extra ``dace``) or on ``dace-extended`` (extra
``dace-extended``), never both and never neither. The features built on a module only DaCe extended has call
:func:`extended_only` first, so spcl's ``dace`` gets one error that names the extra.
"""

from importlib import metadata

__all__ = ["EXTENDED", "ExtendedOnlyError", "extended_only"]


def installed(distribution: str) -> bool:
    try:
        metadata.distribution(distribution)
    except metadata.PackageNotFoundError:
        return False
    return True


#: Whether the installed DaCe is the ``dace-extended`` distribution.
EXTENDED = installed("dace-extended")
if not EXTENDED and not installed("dace"):
    raise ImportError(
        "relayout needs DaCe and installs none by itself: install `dace-relayout[dace]` (spcl's dace) or "
        "`dace-relayout[dace-extended]` (dace-extended)"
    )


class ExtendedOnlyError(ImportError):
    """A feature that needs dace-extended ran on spcl's dace."""


def extended_only(feature: str) -> None:
    """Raise :class:`ExtendedOnlyError` naming ``feature`` unless dace-extended is installed."""
    if not EXTENDED:
        raise ExtendedOnlyError(
            f"{feature} needs dace-extended, but spcl's dace is installed: install `dace-relayout[dace-extended]` "
            "instead of `dace-relayout[dace]`"
        )
