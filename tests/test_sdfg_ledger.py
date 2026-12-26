# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The SDFG ledger: local traffic from memlets, wire bytes from MPI nodes, no silent guesses."""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")

import dace
import pytest
from dace.libraries.comm.nodes import Barrier, Gather
from dace.libraries.standard import Reduce
from relayout.corpus import e6_indirect_stencil, k19_omen_batched_gemm
from relayout.corpus.omen_sse.sse_mpi import sse_mpi
from relayout.search.ledger import Ledger, comm_messages, sdfg_ledger, wire_bytes


@dace.program
def scalar_loop(A: dace.float64[100]) -> None:
    for i in range(10):
        A[i] += 1.0


def test_collective_message_and_wire_formulas() -> None:
    assert comm_messages("Alltoall", 4) == 6
    assert comm_messages("Allgather", 4) == 2  # h = ceil(log2 4)
    assert comm_messages("Allreduce", 4) == 4  # 2h
    assert comm_messages("Reduce", 4) == 2
    assert comm_messages("Isend", 4) == 1
    assert wire_bytes("Alltoall", 8000, 4) == 6000
    assert wire_bytes("Allgather", 1000, 4) == 3000
    assert wire_bytes("Allreduce", 8000, 4) == 16000  # h * n
    assert wire_bytes("Bcast", 1000, 4) == 2000  # h * n
    with pytest.raises(ValueError):
        comm_messages("Frobnicate", 4)


def exchange_of(ledger: Ledger) -> Ledger:
    """The kernels of ``sse_mpi`` around its Alltoall. The rest multiplies matrices under an ``if``: no static count."""
    (branch,) = [k for k in ledger.kernels if k.unmodeled]
    assert "ConditionalBlock" in branch.unmodeled[0]
    return Ledger(tuple(k for k in ledger.kernels if k is not branch))


def test_omen_redistribution_wire_bytes_exclude_the_self_chunk() -> None:
    sdfg = sse_mpi.to_sdfg(simplify=True)
    symbols = {"P": 2, "Nkzl": 2, "NEl": 2, "NE": 4, "Nqz": 2, "Nw": 2, "N3D": 2, "NA": 6, "NB": 2, "Norb": 3}
    ledger = exchange_of(sdfg_ledger(sdfg, symbols, line_bytes=64, sector_bytes=64, strict=False))
    calls = [call for kernel in ledger.kernels for call in kernel.comm]
    assert len(calls) == 1
    assert calls[0].operation == "Alltoall"
    assert calls[0].messages == 2.0
    # Buffer P*Nkzl*NEl*NA*Norb^2 complex128, of which (P-1)/P is on the wire.
    buffer = 2 * 2 * 2 * 6 * 9 * 16
    assert calls[0].buffer_bytes == buffer
    assert calls[0].bytes_moved == buffer * (2 - 1) / 2
    messages, moved = ledger.totals()
    assert messages > calls[0].messages
    assert moved >= calls[0].bytes_moved


def test_local_kernel_has_no_communication() -> None:
    """The inner Norb reduction is a scalar loop in a nested SDFG: each of its iterations reads one element of both
    operands, and the result is written once."""
    sdfg = k19_omen_batched_gemm.batched_gemm.to_sdfg(simplify=True)
    ledger = sdfg_ledger(sdfg, {"Batch": 4, "Norb": 3}, line_bytes=16, sector_bytes=16)
    assert all(not kernel.comm for kernel in ledger.kernels)
    messages = {name: counts[0] for kernel in ledger.kernels for name, counts in kernel.arrays.items()}
    assert messages == {"Gb": 4 * 3**3, "Hb": 4 * 3**3, "out": 4 * 3**2}
    assert ledger.totals() == (252, 16 * (108 + 108 + 2 * 36))


def test_a_local_reduce_is_not_communication() -> None:
    """The standard library's ``Reduce`` shares its class name with the MPI one; it holds no buffer
    connector, so the ledger neither asks for a rank count nor prices it on the wire."""
    sdfg = dace.SDFG("local_reduce")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state("s")
    reduce = Reduce("r", "lambda a, b: a + b")
    state.add_node(reduce)
    state.add_edge(state.add_read("A"), None, reduce, None, dace.Memlet("A[0:8]"))
    state.add_edge(reduce, None, state.add_write("B"), None, dace.Memlet("B[0]"))
    ledger = sdfg_ledger(sdfg, {}, strict=False)
    assert all(not kernel.comm for kernel in ledger.kernels)


def test_indirect_access_raises_in_strict_mode() -> None:
    sdfg = e6_indirect_stencil.indirect_stencil.to_sdfg(simplify=True)
    symbols = {"NC": 8, "NV": 8, "NE": 12, "NL": 4}
    with pytest.raises(ValueError, match="unmodeled"):
        sdfg_ledger(sdfg, symbols)
    ledger = sdfg_ledger(sdfg, symbols, strict=False)
    assert any(kernel.unmodeled for kernel in ledger.kernels)
    with pytest.raises(ValueError, match="unmodeled"):
        ledger.totals()


def test_a_scalar_loop_counts_every_iteration() -> None:
    sdfg = scalar_loop.to_sdfg(simplify=True)
    assert sdfg_ledger(sdfg, {}, line_bytes=8, sector_bytes=8).totals() == (10, 2 * 8 * 10)


def test_barrier_needs_no_buffer() -> None:
    sdfg = dace.SDFG("barrier_only")
    state = sdfg.add_state("s")
    state.add_node(Barrier("b"))
    ledger = sdfg_ledger(sdfg, {}, ranks=2)
    assert ledger.kernels[0].comm[0].messages == 1.0
    assert ledger.totals() == (1.0, 0.0)


def test_unpriced_communication_is_unmodeled() -> None:
    sdfg = dace.SDFG("gather_only")
    state = sdfg.add_state("s")
    state.add_node(Gather("g"))
    with pytest.raises(ValueError, match="unmodeled"):
        sdfg_ledger(sdfg, {}, ranks=2)


def test_network_time_does_not_charge_latency_twice() -> None:
    sdfg = sse_mpi.to_sdfg(simplify=True)
    symbols = {"P": 2, "Nkzl": 1, "NEl": 1, "NE": 2, "Nqz": 1, "Nw": 1, "N3D": 1, "NA": 2, "NB": 1, "Norb": 1}
    ledger = exchange_of(sdfg_ledger(sdfg, symbols, strict=False))
    call = next(c for kernel in ledger.kernels for c in kernel.comm)
    latency, inverse_bandwidth = 1e-6, 1.0 / 1e9
    byte_time = call.bytes_moved * inverse_bandwidth
    assert ledger.network_time(latency, inverse_bandwidth, concurrency=float("inf")) == pytest.approx(byte_time)
    assert ledger.network_time(latency, inverse_bandwidth, concurrency=2.0) == pytest.approx(
        max(byte_time, call.messages * latency / 2.0)
    )
