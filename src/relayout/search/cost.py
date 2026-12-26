# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a map nest costs in a layout, by the LogGP model of one memory level.

A nest moves ``B`` bytes in ``M`` messages (cache lines, GPU 128 B lines): its time is
``max(B * G, M * L / C) + o * M`` (:func:`nest_memory_time`), bandwidth-bound or latency-bound by the
``C`` requests it keeps in flight. A layout changes ``B`` and ``M`` only: :func:`count_nest` counts the
blocks each array's accesses touch (:mod:`relayout.search.traffic`). A message is a request
(``line_bytes``), a transfer is a sector (``sector_bytes``, smaller on a GPU), and a written block moves
twice (fetched, written back).

The parameters come from a microbenchmark: :func:`fit_message_size` fits ``T(n) = alpha + beta * n``
over message sizes and :func:`validate` cross-checks the fit against the measured parameters.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import dace
import numpy
import sympy
from dace import data, nodes
from dace.sdfg.state import SDFGState

from relayout.passes.sdfg.common import as_expr
from relayout.search.traffic import Frame, Traffic, Uncountable

__all__ = [
    "Fit",
    "LogGP",
    "count_nest",
    "exposed_concurrency",
    "fit_message_size",
    "nest_memory_time",
    "relayout_time",
    "replayed_blocks",
    "validate",
]

GPU_SCHEDULES = frozenset(dace.dtypes.GPU_SCHEDULES)

#: Schedules whose iterations run concurrently.
PARALLEL_SCHEDULES = GPU_SCHEDULES | {dace.ScheduleType.CPU_Multicore, dace.ScheduleType.Default}


@dataclass(frozen=True, slots=True)
class LogGP:
    """The LogGP parameters of one memory level, in seconds and seconds per byte."""

    L: float  # unloaded round trip of one line
    o: float  # overhead per message
    g: float  # minimum interval between two requests of one core
    G: float  # gap per byte: 1 / bw_saturated
    line_bytes: int  # what one request covers (64 B x86, 128 B NVIDIA/AMD)
    sector_bytes: int  # what one transfer moves (the line on x86, a 32 B sector on a GPU)
    bw_saturated: float  # bytes/s of all cores
    bw_core: float  # bytes/s of one core
    c_core: float | None = None  # measured outstanding-miss knee of one core; L / g when unmeasured

    @property
    def core_mlp(self) -> float:
        """Demand misses one core keeps in flight."""
        return self.L / self.g if self.c_core is None else self.c_core

    @property
    def core_stream_mlp(self) -> float:
        """Requests one core keeps in flight on a prefetched stream (Little's law)."""
        return self.bw_core * self.L / self.line_bytes


def nest_memory_time(p: LogGP, bytes_moved: float, messages: float, concurrency: float) -> float:
    """``max(bytes_moved * G, messages * L / concurrency) + o * messages`` in seconds."""
    return max(bytes_moved * p.G, messages * p.L / concurrency) + p.o * messages


def relayout_time(desc: data.Array, p: LogGP) -> sympy.Expr:
    """A lower bound in seconds: ``desc`` streamed in and out at saturated bandwidth."""
    return 2 * as_expr(desc.total_size) * desc.dtype.bytes / p.bw_saturated


@dataclass(frozen=True, slots=True)
class Fit:
    """``T(n) = alpha + beta * n`` over a message-size sweep, with its relative RMS residual."""

    alpha: float  # s; identifies with L
    beta: float  # s/byte; identifies with 1 / bw_core
    residual: float


def fit_message_size(sizes: Sequence[int], times: Sequence[float]) -> Fit:
    """``T(n) = alpha + beta * n`` over ``sizes`` in bytes and ``times`` in seconds, by least squares of the relative
    errors, so small messages count as much as large ones."""
    if len(sizes) != len(times) or len(sizes) < 2:
        raise ValueError("fit_message_size needs at least two (size, time) points of equal length")
    x, y = numpy.asarray(sizes, dtype=float), numpy.asarray(times, dtype=float)
    if (y <= 0).any():
        raise ValueError(f"fit_message_size: a time is not positive: {list(times)}")
    w = 1.0 / y**2
    sw, swx, swy = w.sum(), (w * x).sum(), (w * y).sum()
    denominator = sw * (w * x * x).sum() - swx * swx
    if denominator == 0:
        raise ValueError("fit_message_size: all sizes are equal")
    beta = (sw * (w * x * y).sum() - swx * swy) / denominator
    alpha = (swy - beta * swx) / sw
    spread = (w * (y - swy / sw) ** 2).sum()
    error = (w * (y - alpha - beta * x) ** 2).sum()
    return Fit(float(alpha), float(beta), math.sqrt(error / spread) if spread > 0 else 0.0)


def relative_gap(a: float, b: float) -> float:
    scale = max(abs(a), abs(b))
    return abs(a - b) / scale if scale > 0 else 0.0


def validate(p: LogGP, fit: Fit, peak_bytes_per_s: float, knee: float, tolerance: float = 0.2) -> list[str]:
    """Why the calibrated ``p`` disagrees with the independent measurements (bytes/s, misses in flight) by more
    than the relative ``tolerance``; empty when it does not."""
    if min(p.L, p.G, p.g) <= 0:
        return ["L, G and g must be positive"]
    reasons = []
    if relative_gap(fit.alpha, p.L) > tolerance:
        reasons.append(f"the fit's intercept {fit.alpha:.3g} s is not the measured L {p.L:.3g} s")
    if relative_gap(fit.beta, 1.0 / p.bw_core) > tolerance:
        reasons.append(f"the fit's slope {fit.beta:.3g} s/B is not one core's 1 / bandwidth {1.0 / p.bw_core:.3g} s/B")
    if knee > p.L / p.g * (1 + tolerance):
        reasons.append(f"the outstanding-miss knee {knee:.3g} exceeds the issue cap L / g = {p.L / p.g:.3g}")
    if p.bw_saturated > peak_bytes_per_s:
        reasons.append(f"the saturated bandwidth {p.bw_saturated:.3g} B/s exceeds the peak {peak_bytes_per_s:.3g} B/s")
    return reasons


def count_nest(
    state: SDFGState,
    entry: nodes.MapEntry,
    line_bytes: int,
    sector_bytes: int,
    replayed: Mapping[str, tuple[float, float]] | None = None,
) -> Traffic:
    """The traffic of the nest under ``entry``. An array with a data-dependent or non-affine access needs its
    ``(messages, sectors)`` per iteration in ``replayed`` (:func:`replayed_blocks`), or the count is refused."""
    traffic = Traffic(line_bytes, sector_bytes, replayed or {})
    traffic.nest(state, entry, Frame(), state.scope_children())
    refused = traffic.refused + [f"{node} is a library node: expand it first" for _, node, _ in traffic.libraries]
    if refused:
        raise Uncountable("; ".join(refused))
    return traffic


def replayed_blocks(indices: numpy.ndarray, block_elements: int) -> tuple[float, float]:
    """The blocks per access of the trace ``indices`` (element offsets in traversal order): ``(streaming,
    distinct)``, the upper bound without reuse and the lower bound with full reuse."""
    if block_elements < 1:
        raise ValueError(f"block_elements must be positive, got {block_elements}")
    if indices.ndim != 1:
        raise ValueError(f"replay a 1-D access sequence in traversal order, got shape {indices.shape}")
    if indices.size == 0:
        return 0.0, 0.0
    blocks = indices // block_elements
    streaming = (1 + int(numpy.count_nonzero(blocks[1:] != blocks[:-1]))) / indices.size
    return streaming, int(numpy.unique(blocks).size) / indices.size


def exposed_concurrency(state: SDFGState, entry: nodes.MapEntry, p: LogGP, cores: int | None) -> float:
    """The requests a nest keeps in flight: demand misses on a GPU, prefetched streams on a CPU. ``cores`` None
    leaves a parallel nest unbounded."""
    nest = state.scope_subgraph(entry).all_nodes_recursive()
    schedules = {node.map.schedule for node, _ in nest if isinstance(node, nodes.MapEntry)}
    unit = p.core_mlp if schedules & GPU_SCHEDULES else p.core_stream_mlp
    if not schedules & PARALLEL_SCHEDULES:
        return unit
    return math.inf if cores is None else cores * unit
