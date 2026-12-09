# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Measure blocking MPI operations for the cost-model experiment.

Run on at least two ranks:

    mpirun -n 2 python examples/initial_experiments/mpi_microbenchmarks.py --out measurements.json

The same run measures calibration (``train``) and held-out (``test``) message sizes, interleaved in a
seeded random order so drift cannot masquerade as held-out error. Every rank times every call; a
sample's time is the make-span, the largest elapsed time over the ranks, divided by the calls per
sample. Small messages are batched until a sample takes ``--sample-us``, so timer overhead does not
dominate. ``mpi_cost_models.py`` fits the analytical models only to the training records.

The operations use ``Send``/``Recv`` (a real ping-pong), ``Bcast``, ``Reduce``, ``Allreduce``,
``Allgather`` and ``Alltoall``. They are communication microbenchmarks, so a model that fails here
cannot be rescued by kernel details.
"""

import argparse
import json
import math
import os
import pathlib
import random
import socket
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np
from mpi4py import MPI

from relayout.search.measure import Timing

__all__ = ["OPERATIONS", "benchmark"]

OPERATIONS = ("pingpong", "bcast", "reduce", "allreduce", "allgather", "alltoall")

#: Interleaved logarithmic sizes make the held-out points interpolate within the fitted range.
DEFAULT_TRAIN_SIZES = (8, 128, 2048, 32768, 524288, 8388608)
DEFAULT_TEST_SIZES = (32, 512, 8192, 131072, 2097152, 33554432)


def operation_buffers(operation: str, message_bytes: int, ranks: int, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """The send and receive arrays of one operation; sizes are exact payload bytes."""
    if ranks > 255:
        raise ValueError(f"rank tags use uint8 payloads, {ranks} ranks exceed 255")
    if operation in ("reduce", "allreduce"):
        if message_bytes % 8:
            raise ValueError(f"{operation} payload {message_bytes} is not a multiple of 8 bytes")
        values = np.ones(message_bytes // 8, dtype=np.float64)
        receive = np.zeros_like(values) if rank == 0 or operation == "allreduce" else None
        return values, receive
    if operation == "allgather":
        send = np.full(message_bytes, rank, dtype=np.uint8)
        return send, np.empty(message_bytes * ranks, dtype=np.uint8)
    if operation == "alltoall":
        if message_bytes % ranks:
            raise ValueError(f"alltoall payload {message_bytes} is not divisible by {ranks} ranks")
        send = np.full(message_bytes, rank, dtype=np.uint8)
        return send, np.empty_like(send)
    return np.full(message_bytes, rank, dtype=np.uint8), np.empty(message_bytes, dtype=np.uint8)


def call_operation(operation: str, comm: MPI.Comm, send: np.ndarray, receive: np.ndarray) -> None:
    """One blocking invocation; every rank executes the same branch structure."""
    rank, ranks = comm.Get_rank(), comm.Get_size()
    if operation == "pingpong":
        if ranks != 2:
            raise ValueError("pingpong expects exactly two ranks")
        if rank == 0:
            comm.Send(send, dest=1, tag=0)
            comm.Recv(receive, source=1, tag=1)
        else:
            comm.Recv(receive, source=0, tag=0)
            comm.Send(send, dest=0, tag=1)
    elif operation == "bcast":
        comm.Bcast(send if rank == 0 else receive, root=0)
    elif operation == "reduce":
        comm.Reduce(send, receive, op=MPI.SUM, root=0)
    elif operation == "allreduce":
        comm.Allreduce(send, receive, op=MPI.SUM)
    elif operation == "allgather":
        comm.Allgather(send, receive)
    elif operation == "alltoall":
        comm.Alltoall(send, receive)
    else:
        raise ValueError(f"unknown MPI operation {operation!r}")


def check_result(operation: str, comm: MPI.Comm, send: np.ndarray, receive: np.ndarray, message_bytes: int) -> bool:
    """Whether every rank's communication was well-formed; the joint answer over all ranks.

    A collective check: every rank validates locally, then all ranks agree through one allreduce,
    so a malformed payload aborts every rank together instead of hanging the survivors in the
    next barrier. Broadcast delivery is verified receiver-side by construction (rank 0 only ever
    sees its own source buffer).
    """
    rank, ranks = comm.Get_rank(), comm.Get_size()
    valid = True
    if operation == "pingpong":
        expected = 1 if rank == 0 else 0
        valid = bool(np.all(receive == expected))
    elif operation == "bcast":
        payload = send if rank == 0 else receive
        valid = bool(np.all(payload.view(np.uint8) == 0))
    elif operation in ("reduce", "allreduce"):
        if rank == 0 or operation == "allreduce":
            valid = bool(np.all(receive == ranks))
    elif operation == "allgather":
        blocks = receive.reshape(ranks, message_bytes)
        valid = all(bool(np.all(blocks[source] == source)) for source in range(ranks))
    elif operation == "alltoall":
        valid = bool(np.all(receive == np.repeat(np.arange(ranks, dtype=np.uint8), message_bytes // ranks)))
    return bool(comm.allreduce(valid, MPI.LAND))


def sample_time(comm: MPI.Comm, calls: int, run) -> float:
    """The per-call make-span of ``calls`` back-to-back calls: the largest elapsed time over the ranks."""
    comm.Barrier()
    started = MPI.Wtime()
    for _ in range(calls):
        run()
    elapsed = MPI.Wtime() - started
    return max(comm.allgather(elapsed)) / calls


def measure_operation(
    operation: str,
    message_bytes: int,
    comm: MPI.Comm,
    repeats: int,
    warmup: int,
    sample_seconds: float,
    max_calls: int,
) -> dict:
    """Time one operation at one payload; the median make-span per call is the record's time."""
    rank, ranks = comm.Get_rank(), comm.Get_size()
    send, receive = operation_buffers(operation, message_bytes, ranks, rank)

    def run() -> None:
        call_operation(operation, comm, send, receive)

    for _ in range(warmup):
        comm.Barrier()
        run()
    if not check_result(operation, comm, send, receive, message_bytes):
        raise RuntimeError(f"{operation} at {message_bytes} bytes returned a malformed payload")
    comm.Barrier()

    one = sample_time(comm, 1, run)
    calls = 1 if one <= 0 else max(1, min(max_calls, math.ceil(sample_seconds / one)))
    comm.Barrier()

    # A coarse Wtime can quantize a fast batch to zero; grow the batch until the elapsed time
    # is positive (or the cap is hit) so no zero sample reaches the analysis.
    probed = 0.0
    while calls < max_calls:
        probed = sample_time(comm, calls, run) * calls
        if probed > 0:
            break
        calls = min(max_calls, calls * 10 + 1)
    comm.Barrier()

    samples = [sample_time(comm, calls, run) for _ in range(repeats)]
    timing = Timing(tuple(float(value) for value in samples))
    # Below the timer resolution the true time is unknowable; report the resolution itself so no
    # zero sample reaches the analysis (which requires positive times).
    median = max(timing.median, MPI.Wtick())
    return {
        "operation": operation,
        "message_bytes": message_bytes,
        "ranks": ranks,
        "time_seconds": median,
        "samples_seconds": list(timing.samples),
        "calls_per_sample": calls,
        "repeats": repeats,
        "contended": timing.contended,
    }


def benchmark(
    operations: Sequence[str],
    train_sizes: Sequence[int],
    test_sizes: Sequence[int],
    repeats: int,
    warmup: int,
    sample_seconds: float,
    max_calls: int,
    seed: int,
) -> list[dict]:
    """Measure every operation at both size sets, in one seeded interleaving of train and test."""
    if not MPI.Is_initialized():
        # The documented run prefix sets MPI4PY_RC_INITIALIZE=0; initialize explicitly then.
        MPI.Init()
    if repeats < 2:
        raise ValueError("benchmark needs at least two repetitions per size")
    comm = MPI.COMM_WORLD
    ranks = comm.Get_size()
    if ranks < 2:
        raise RuntimeError("run this script with mpirun -n 2 (or more)")
    if "pingpong" in operations and ranks != 2:
        print(f"skipping pingpong: a two-leg ping-pong needs exactly two ranks, not {ranks}", file=sys.stderr)
        operations = [operation for operation in operations if operation != "pingpong"]
    if len(set(operations)) != len(operations):
        raise ValueError(f"operations repeat: {operations}")
    for operation in operations:
        if operation not in OPERATIONS:
            raise ValueError(f"unknown operation {operation!r}")
    for message_bytes in (*train_sizes, *test_sizes):
        if message_bytes <= 0:
            raise ValueError(f"message sizes must be positive, got {message_bytes}")
    for operation in operations:
        for message_bytes in (*train_sizes, *test_sizes):
            operation_buffers(operation, message_bytes, ranks, 0)

    configurations = [
        (role, operation, message_bytes)
        for role, sizes in (("train", train_sizes), ("test", test_sizes))
        for message_bytes in sizes
        for operation in operations
    ]
    random.Random(seed).shuffle(configurations)

    records = []
    for role, operation, message_bytes in configurations:
        record = measure_operation(operation, message_bytes, comm, repeats, warmup, sample_seconds, max_calls)
        record["role"] = role
        if comm.Get_rank() == 0:
            records.append(record)
            ratio = record["time_seconds"] / message_bytes
            print(
                f"{role:5s} {operation:9s} {message_bytes:>10d} B "
                f"{record['time_seconds'] * 1e6:10.2f} us  {ratio * 1e9:8.2f} ns/B",
                flush=True,
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("mpi_measurements.json"))
    parser.add_argument("--operations", nargs="+", default=list(OPERATIONS), choices=list(OPERATIONS))
    parser.add_argument("--train-sizes", nargs="+", type=int, default=list(DEFAULT_TRAIN_SIZES))
    parser.add_argument("--test-sizes", nargs="+", type=int, default=list(DEFAULT_TEST_SIZES))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--sample-us", type=float, default=50.0, help="least time one timed sample may take")
    parser.add_argument("--max-calls", type=int, default=1000, help="most calls packed into one sample")
    parser.add_argument("--seed", type=int, default=0, help="the interleaving seed, shared by every rank")
    args = parser.parse_args()

    records = benchmark(
        args.operations,
        args.train_sizes,
        args.test_sizes,
        args.repeats,
        args.warmup,
        args.sample_us * 1e-6,
        args.max_calls,
        args.seed,
    )
    if MPI.COMM_WORLD.Get_rank() != 0:
        MPI.COMM_WORLD.Barrier()
        return
    document = {
        "format": 2,
        "kind": "measured",
        "created_utc": datetime.now(UTC).isoformat(),
        "host": socket.gethostname(),
        "mpi": MPI.Get_library_version().splitlines()[0],
        "wtick_seconds": MPI.Wtick(),
        "wtime_is_global": bool(MPI.WTIME_IS_GLOBAL),
        "processor": MPI.Get_processor_name(),
        "ranks": MPI.COMM_WORLD.Get_size(),
        "arguments": {
            "operations": sorted({record["operation"] for record in records}),
            "requested_operations": args.operations,
            "train_sizes": args.train_sizes,
            "test_sizes": args.test_sizes,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "sample_us": args.sample_us,
            "max_calls": args.max_calls,
            "seed": args.seed,
        },
        "environment": {"OMPI_MCA_pml": os.environ.get("OMPI_MCA_pml", ""), "python": sys.version.split()[0]},
        "records": records,
    }
    args.out.write_text(json.dumps(document, indent=1) + "\n")
    print(f"wrote {args.out}")
    MPI.COMM_WORLD.Barrier()


if __name__ == "__main__":
    main()
    MPI.Finalize()
