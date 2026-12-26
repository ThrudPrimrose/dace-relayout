# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke experiment: gather/scatter halo exchange against a bulk contiguous exchange.

Two ranks exchange the same logical halo (``H`` cells x ``NL`` levels of float64) in three
ways, with the phases timed separately and the variants interleaved:

  * ``bulk``          the halo is a contiguous cell range in the level-major order, so the
                      sender copies a contiguous slice and the receiver writes it back
                      contiguously;
  * ``gather``        the halo is an arbitrary cell list, so each side packs with an index
                      gather and unpacks with an indexed scatter;
  * ``bulk-slow-axis`` the same contiguous range in the cell-major order, where the face is
                      strided and needs a transpose-like pack.

Run::

    mpiexec -n 2 python examples/smoke/gather_vs_bulk.py --cells 4096 --levels 90

The script prints one CSV row per variant and phase and a JSON line with medians.
"""

import argparse
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy
from mpi4py import MPI
from pydantic import BaseModel, ConfigDict


class Summary(BaseModel):
    """The medians line: immutable, no unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    cells: int
    levels: int
    halo: int
    medians: dict[str, dict[str, float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=4096, help="cells per rank; the halo H is a quarter of them")
    parser.add_argument("--levels", type=int, default=90, help="vertical levels NL")
    parser.add_argument("--reps", type=int, default=50, help="timed repetitions")
    parser.add_argument("--warmup", type=int, default=10, help="untimed repetitions")
    return parser.parse_args()


@dataclass(frozen=True, slots=True)
class Exchange:
    """The fields, the wire buffers and, per variant, how each side packs and unpacks."""

    send: numpy.ndarray
    recv: numpy.ndarray
    dest_k: numpy.ndarray  # level-major, what ``bulk`` and ``gather`` unpack into
    dest_c: numpy.ndarray  # cell-major, what ``bulk-slow-axis`` unpacks into
    variants: tuple[tuple[str, Callable[[], None], Callable[[], None]], ...]


def make_exchange(klev_first: numpy.ndarray, klon_first: numpy.ndarray, halo: numpy.ndarray) -> Exchange:
    """The three variants over a ``[level, cell]`` field and a ``[cell, level]`` one. ``gather`` moves the cells
    ``halo``, the others the first ``halo.size`` cells."""
    levels, width = klev_first.shape[0], halo.size
    span = slice(0, width)
    recv = numpy.empty((levels, width))
    dest_k = numpy.zeros_like(klev_first)
    dest_c = numpy.zeros_like(klon_first)
    send = numpy.empty((levels, width))

    def pack_bulk() -> None:
        send[...] = klev_first[:, span]

    def pack_gather() -> None:
        send[...] = klev_first[:, halo]

    def pack_slow() -> None:
        send[...] = klon_first[span, :].T

    def unpack_bulk() -> None:
        dest_k[:, span] = recv

    def unpack_gather() -> None:
        dest_k[:, halo] = recv

    def unpack_slow() -> None:
        dest_c[span, :] = recv.T

    variants = (
        ("bulk", pack_bulk, unpack_bulk),
        ("gather", pack_gather, unpack_gather),
        ("bulk-slow-axis", pack_slow, unpack_slow),
    )
    return Exchange(send, recv, dest_k, dest_c, variants)


def main() -> None:
    args = parse_args()
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()
    if size != 2:
        if rank == 0:
            print("this smoke experiment needs exactly 2 ranks")
        return

    cells, levels = args.cells, args.levels
    peer = 1 - rank
    rng = numpy.random.default_rng(rank)
    klev_first = numpy.ascontiguousarray(rng.random((levels, cells)))  # [k, c]: cells contiguous
    klon_first = numpy.ascontiguousarray(rng.random((cells, levels)))  # [c, k]: levels contiguous
    halo = numpy.sort(rng.choice(cells, size=max(1, cells // 4), replace=False)).astype(numpy.int64)
    payload = levels * halo.size * 8
    fields = make_exchange(klev_first, klon_first, halo)

    def exchange(tag: int) -> None:
        request = comm.Isend(fields.send, dest=peer, tag=tag)
        comm.Irecv(fields.recv, source=peer, tag=tag).Wait()
        request.Wait()

    variants = [(*variant, tag) for tag, variant in enumerate(fields.variants, start=11)]

    # One untimed pass per variant so pages are touched and the caches hold steady state.
    for _, pack, unpack, tag in variants:
        for _ in range(args.warmup):
            pack()
            exchange(tag)
            unpack()

    samples: dict[tuple[str, str], list[float]] = {}
    for _ in range(args.reps):
        for variant, pack, unpack, tag in variants:
            for phase, body in (("pack", pack), ("transport", lambda tag=tag: exchange(tag)), ("unpack", unpack)):
                comm.Barrier()
                start = time.perf_counter()
                body()
                elapsed = time.perf_counter() - start
                samples.setdefault((variant, phase), []).append(comm.allreduce(elapsed, op=MPI.MAX))
            comm.Barrier()
            start = time.perf_counter()
            pack()
            exchange(tag)
            unpack()
            elapsed = time.perf_counter() - start
            samples.setdefault((variant, "end-to-end"), []).append(comm.allreduce(elapsed, op=MPI.MAX))

    if rank == 0:
        print("variant,phase,bytes,seconds,gb_per_s")
        medians = {}
        for variant, _, _, _ in variants:
            medians[variant] = {}
            for phase in ("pack", "transport", "unpack", "end-to-end"):
                seconds = statistics.median(samples[(variant, phase)])
                medians[variant][phase] = seconds
                print(f"{variant},{phase},{payload},{seconds:.9f},{payload / seconds / 1e9:.3f}")
        print("JSON " + Summary(cells=cells, levels=levels, halo=int(halo.size), medians=medians).model_dump_json())


if __name__ == "__main__":
    main()
