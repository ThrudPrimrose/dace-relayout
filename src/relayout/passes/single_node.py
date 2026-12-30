# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The part of a request that a program rewrite carries out alone.

That is ``cast``, ``zip``, ``unzip`` and the digit operations of one node. The caller handles library loading,
scattering, replication, placement and formats. So a rewrite refuses such a request instead of applying half of it.
"""

from relayout.ops import Distribute, Format, Place, Replicate, Requests

__all__ = ["CALLER_OPERATIONS", "unapplied"]

#: The operations a program rewrite leaves to the caller.
CALLER_OPERATIONS = (Format, Distribute, Replicate, Place)


def unapplied(requests: Requests) -> str | None:
    """Why a program rewrite cannot carry out ``requests`` alone, or None."""
    reasons = []
    if requests.distributed:
        reasons.append("a startup grid (a distributed run)")
    if requests.startup.load:
        reasons.append(f"startup.load {list(requests.startup.load)}")
    named = sorted({op.action.value for op in requests.operations if isinstance(op, CALLER_OPERATIONS)})
    if named:
        reasons.append(f"the operations {named}")
    if not reasons:
        return None
    return (
        f"apply_requests rewrites one node's program; {' and '.join(reasons)} belong to the caller that runs it "
        "(lower a distributed request with relayout.ops.lower, format sparse arrays with relayout.sparse)"
    )
