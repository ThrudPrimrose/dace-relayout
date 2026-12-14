# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""OMEN's scattering self-energy: is a local transpose before the Alltoall worth it?

The distributed SSE (``corpus/omen_sse/sse_mpi.py``) receives G energy-distributed and produces
Sigma momentum-distributed. Between the two phases one Alltoall redistributes G. The default layout
packs contiguous energy chunks but unpacks them strided; the ``phase2`` configuration instead stores
each gathered atom's energy window contiguously, and ``precomm`` additionally moves the matching
atom/energy transpose into the pack, before the communication, so the unpack writes contiguous
strips. The three configurations communicate the same bytes; only the local layouts differ.

No kernel in OMEN or relayout is named "ample": the word does not occur in the corpus, the plans, or
OMEN's SC19 paper (where the only occurrence is a line-wrapped "example"). This is the OMEN SSE
example kernel, the plan's K5.

Run on two ranks (two or more for ``identity`` and ``phase2``; ``precomm`` needs at least two):

    MPI4PY_RC_INITIALIZE=0 mpirun -n 2 python examples/initial_experiments/omen_transpose.py \
        --out omen_transpose.json

Every configuration is checked against ``omen_sse.reference`` before it is timed. A timed sample is
the make-span over the ranks of one whole call; the configuration order is shuffled per repetition
(one shared seed) and the median is reported.
"""

import argparse
import pathlib
import random
import socket
from collections.abc import Callable
from datetime import UTC, datetime

import dace
import numpy as np
from dace.sdfg.utils import distributed_compile
from mpi4py import MPI
from pydantic import JsonValue
from records import Frozen, RunHeader

from relayout.corpus import omen_sse
from relayout.corpus.omen_sse.sse_mpi import sse_mpi
from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.requests import parse_requests
from relayout.search.measure import Timing

__all__ = ["CONFIGS", "OmenArguments", "OmenDocument", "OmenRecord", "measure"]


class OmenRecord(Frozen):
    """One configuration: whether Sigma matched the reference, and its median make-span."""

    correct: bool
    max_error: float
    samples_seconds: list[float]
    time_seconds: float
    contended: bool


class OmenArguments(Frozen):
    size: str
    nkz: int | None
    ne: int | None
    scale: int
    requested_configs: list[str]
    repeats: int
    warmup: int
    seed: int


class OmenDocument(RunHeader):
    size: dict[str, int]
    payload_bytes_per_rank: int
    configs: dict[str, dict[str, JsonValue]]
    arguments: OmenArguments
    records: dict[str, OmenRecord]


#: The three layouts. ``phase2`` makes each atom's global energy window contiguous in ``Gk``;
#: ``precomm`` pays the corresponding transpose in the pack, before the Alltoall, and unpacks
#: contiguous local-energy strips.
CONFIGS = {
    "identity": {},
    "phase2": {
        "operations": [{"action": "permute", "array": "Gk", "order": ["i0", "i2", "i1", "i3", "i4"]}],
    },
    "precomm": {
        "operations": [
            {"action": "permute", "array": "send", "order": ["i0", "i1", "i3", "i2", "i4", "i5"]},
            {"action": "permute", "array": "recv", "order": ["i0", "i1", "i3", "i2", "i4", "i5"]},
            {"action": "permute", "array": "Gk", "order": ["i0", "i2", "i1", "i3", "i4"]},
        ],
    },
}


def size_for(preset: str, ranks: int, nkz: int | None, ne: int | None, scale: int) -> dict:
    """A preset whose momentum and energy axes split evenly over ``ranks``; ``scale`` grows both."""
    if scale < 1:
        raise ValueError(f"scale must be positive, got {scale}")
    size = dict(omen_sse.SIZES[preset])
    size["Nkz"] = nkz if nkz is not None else size["Nkz"] * scale
    size["NE"] = ne if ne is not None else size["NE"] * scale
    if size["Nkz"] % ranks or size["NE"] % ranks:
        raise ValueError(f"Nkz={size['Nkz']} and NE={size['NE']} must both divide by P={ranks}")
    return size


def local_problem(comm: MPI.Comm, size: dict) -> tuple[dict, np.ndarray, dict]:
    """Every rank builds the same global inputs and slices its own G energies and Sigma momenta."""
    rank, P = comm.Get_rank(), comm.Get_size()
    neigh_idx, dH, G, D, Sigma = omen_sse.initialize(**size)
    omen_sse.reference(neigh_idx, dH, G, D, Sigma)
    Nkzl, NEl = size["Nkz"] // P, size["NE"] // P
    Gl = G[:, rank * NEl : (rank + 1) * NEl].copy()
    expected = Sigma[rank * Nkzl : (rank + 1) * Nkzl]
    symbols = {
        "P": P,
        "Nkzl": Nkzl,
        "NEl": NEl,
        "Nqz": size["Nqz"],
        "Nw": size["Nw"],
        "N3D": size["N3D"],
        "NA": size["NA"],
        "NB": size["NB"],
        "Norb": size["Norb"],
    }
    return {"neigh_idx": neigh_idx, "dH": dH, "Gl": Gl, "D": D}, expected, symbols


def build(name: str) -> Callable[[], dace.SDFG]:
    """A distinct SDFG per configuration: a shared name would load the first compiled library."""

    def make() -> dace.SDFG:
        sdfg = sse_mpi.to_sdfg(simplify=True)
        sdfg.name = f"omen_sse_{name}"
        if CONFIGS[name]:
            apply_requests(sdfg, parse_requests(CONFIGS[name]))
        return sdfg

    return make


def compile_on_root(comm: MPI.Comm, make: Callable[[], dace.SDFG]):
    """Build on rank 0 only, broadcast a build error, then load the same artifact everywhere.

    Non-root ranks pass ``None``: ``distributed_compile`` compiles on root and loads the artifact on
    every rank, the same pattern as ``tests/test_omen_sse_mpi.py:build_on_root``.
    """
    sdfg, error = None, None
    if comm.Get_rank() == 0:
        try:
            sdfg = make()
        except Exception as failure:  # noqa: BLE001  # the other ranks must raise instead of waiting
            error = f"{type(failure).__name__}: {failure}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f"rank 0 failed to build the SDFG: {error}")
    return distributed_compile(sdfg, comm)


def measure(
    comm: MPI.Comm,
    functions: dict[str, Callable],
    args: dict,
    expected: np.ndarray,
    symbols: dict,
    ne: int,
    repeats: int,
    warmup: int,
    seed: int,
) -> dict[str, OmenRecord]:
    """Check then time every configuration, interleaving repetitions to expose drift."""
    checks: dict[str, tuple[bool, float]] = {}
    for name, function in functions.items():
        Sigmal = np.zeros_like(expected)
        function(**args, Sigmal=Sigmal, NE=ne, **symbols)
        checks[name] = (
            bool(np.allclose(Sigmal, expected, rtol=1e-12, atol=0.0)),
            float(np.max(np.abs(Sigmal - expected))),
        )
    # Agree before raising or timing: a rank-partition-dependent mismatch must abort every rank
    # together, never strand the healthy ranks in the barriers below.
    if not comm.allreduce(all(correct for correct, _ in checks.values()), MPI.LAND):
        bad = {name: error for name, (correct, error) in checks.items() if not correct}
        raise RuntimeError(f"wrong Sigma in {bad}")

    samples: dict[str, list[float]] = {name: [] for name in functions}
    generator = random.Random(seed)
    for _ in range(warmup):
        for function in functions.values():
            Sigmal = np.zeros_like(expected)
            function(**args, Sigmal=Sigmal, NE=ne, **symbols)
    comm.Barrier()

    for _ in range(repeats):
        order = list(functions)
        generator.shuffle(order)
        for name in order:
            Sigmal = np.zeros_like(expected)
            comm.Barrier()
            started = MPI.Wtime()
            functions[name](**args, Sigmal=Sigmal, NE=ne, **symbols)
            elapsed = MPI.Wtime() - started
            samples[name].append(max(comm.allgather(elapsed)))
    output = {}
    for name in functions:
        timing = Timing(tuple(samples[name]))
        correct, error = checks[name]
        output[name] = OmenRecord(
            correct=correct,
            max_error=error,
            samples_seconds=samples[name],
            time_seconds=timing.median,
            contended=timing.contended,
        )
    return output


def payload_bytes(symbols: dict) -> int:
    """Bytes one rank sends through the Alltoall: P chunks of its local k/E/atom block."""
    chunk = symbols["P"] * symbols["Nkzl"] * symbols["NEl"] * symbols["NA"] * symbols["Norb"] ** 2
    return int(chunk * 16)


def markdown(records: dict[str, OmenRecord], ranks: int, symbols: dict) -> str:
    """A small table: time, speedup over the default layout, and whether the result was checked."""
    baseline = "identity" if "identity" in records else next(iter(records))
    baseline_time = records[baseline].time_seconds
    lines = [
        f"OMEN SSE on {ranks} ranks; one Alltoall sends {payload_bytes(symbols) / 1e6:.1f} MB per rank.",
        "",
        f"| configuration | median (s) | vs {baseline} | max error | checked |",
        "|---|---:|---:|---:|---|",
    ]
    for name, record in records.items():
        speedup = baseline_time / record.time_seconds if record.time_seconds else float("nan")
        lines.append(
            f"| {name} | {record.time_seconds:.6f} | {speedup:.2f}x | "
            f"{record.max_error:.2e} | {'yes' if record.correct else 'no'} |"
        )
    lines += [
        "",
        (
            "``phase2`` leaves the Alltoall and the second phase's input distribution unchanged and only "
            "makes each atom's energy window contiguous. ``precomm`` also moves that transpose into the "
            "pack, so the unpack writes contiguous strips."
        ),
    ]
    return "\n".join(lines)


def main() -> None:
    if not MPI.Is_initialized():
        # The documented run prefix sets MPI4PY_RC_INITIALIZE=0; initialize explicitly then.
        MPI.Init()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("omen_transpose.json"))
    parser.add_argument("--size", default="S", choices=sorted(omen_sse.SIZES))
    parser.add_argument("--nkz", type=int, help="override Nkz (must divide by P)")
    parser.add_argument("--ne", type=int, help="override NE (must divide by P)")
    parser.add_argument("--scale", type=int, default=1, help="multiply the preset's Nkz and NE")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    if comm.Get_size() < 2:
        raise RuntimeError("run this script with mpirun -n 2 (or more)")
    size = size_for(args.size, comm.Get_size(), args.nkz, args.ne, args.scale)
    problem, expected, symbols = local_problem(comm, size)
    functions = {name: compile_on_root(comm, build(name)) for name in args.configs}
    records = measure(comm, functions, problem, expected, symbols, size["NE"], args.repeats, args.warmup, args.seed)
    if comm.Get_rank() != 0:
        comm.Barrier()
        return
    document = OmenDocument(
        format=2,
        kind="measured",
        created_utc=datetime.now(UTC),
        host=socket.gethostname(),
        mpi=MPI.Get_library_version().splitlines()[0],
        wtick_seconds=MPI.Wtick(),
        wtime_is_global=bool(MPI.WTIME_IS_GLOBAL),
        processor=MPI.Get_processor_name(),
        ranks=comm.Get_size(),
        size=size,
        payload_bytes_per_rank=payload_bytes(symbols),
        configs=CONFIGS,
        arguments=OmenArguments(
            size=args.size,
            nkz=args.nkz,
            ne=args.ne,
            scale=args.scale,
            requested_configs=args.configs,
            repeats=args.repeats,
            warmup=args.warmup,
            seed=args.seed,
        ),
        records=records,
    )
    args.out.write_text(document.model_dump_json(indent=1) + "\n")
    print(markdown(records, comm.Get_size(), symbols))
    print(f"wrote {args.out}")
    comm.Barrier()


if __name__ == "__main__":
    main()
    MPI.Finalize()
