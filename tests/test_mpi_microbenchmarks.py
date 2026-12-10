# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The MPI microbenchmark's payload sizing and its real two-leg ping-pong."""

import pathlib
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tests.conftest import load_example, mpi_or_skip

MICROBENCHMARKS = pathlib.Path(__file__).parents[1] / "examples" / "initial_experiments" / "mpi_microbenchmarks.py"


def microbenchmarks() -> ModuleType:
    """The measurement script as a module: examples/ is not an importable package."""
    mpi_or_skip()  # import guard: the script imports mpi4py at top level
    return load_example(MICROBENCHMARKS, "mpi_microbenchmarks")


def comm_or_skip() -> Any:  # an mpi4py communicator
    comm = mpi_or_skip().COMM_WORLD
    if comm.Get_size() < 2:
        pytest.skip("needs mpirun -n >= 2")
    return comm


def test_every_operation_receives_exactly_its_payload() -> None:
    module = microbenchmarks()
    rank, ranks = 1, 4
    send, receive = module.operation_buffers("allgather", 16, ranks, rank)
    assert send.nbytes == 16
    assert receive.nbytes == 16 * ranks
    send, receive = module.operation_buffers("alltoall", 64, ranks, rank)
    assert send.nbytes == receive.nbytes == 64
    send, receive = module.operation_buffers("reduce", 64, ranks, rank)
    assert send.nbytes == 64
    assert receive is None
    send, receive = module.operation_buffers("allreduce", 64, ranks, rank)
    assert receive is not None and receive.nbytes == 64


def test_impossible_payloads_are_refused() -> None:
    module = microbenchmarks()
    with pytest.raises(ValueError, match="multiple of 8"):
        module.operation_buffers("reduce", 12, 2, 0)
    with pytest.raises(ValueError, match="divisible by 2 ranks"):
        module.operation_buffers("alltoall", 15, 2, 0)
    with pytest.raises(ValueError, match="exceed 255"):
        module.operation_buffers("bcast", 8, 256, 0)


@pytest.mark.mpi
def test_a_real_ping_pong_carries_the_payload_back() -> None:
    comm = comm_or_skip()
    if comm.Get_size() != 2:
        pytest.skip("the ping-pong benchmark runs on exactly two ranks")
    module = microbenchmarks()
    send, receive = module.operation_buffers("pingpong", 64, 2, comm.Get_rank())
    for _ in range(2):
        module.call_operation("pingpong", comm, send, receive)
    assert module.check_result("pingpong", comm, send, receive, 64)
    expected = 1 if comm.Get_rank() == 0 else 0
    np.testing.assert_array_equal(receive.view(np.uint8), np.full(64, expected, dtype=np.uint8))


@pytest.mark.mpi
def test_a_corrupted_payload_fails_on_every_rank() -> None:
    comm = comm_or_skip()
    if comm.Get_size() != 2:
        pytest.skip("the ping-pong benchmark runs on exactly two ranks")
    module = microbenchmarks()
    send, receive = module.operation_buffers("pingpong", 64, 2, comm.Get_rank())
    module.call_operation("pingpong", comm, send, receive)
    if comm.Get_rank() == 1:
        receive[:] = 9
    assert not module.check_result("pingpong", comm, send, receive, 64)
