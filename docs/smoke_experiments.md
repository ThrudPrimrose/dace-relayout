<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Smoke experiments: halo exchange and ICON-VT layout

**Status:** 10 December 2026. These are smoke measurements on one laptop (16 cores,
12 GB, shared-memory MPI over loopback). They are `measured` in the sense of the
research plan, but they are **not paper evidence**: one machine, one fabric, one
kernel shape, no confidence intervals across machines. Their purpose is to size the
effects and to calibrate the experiments that will be run on Alps/Ault.

Reproduce: `examples/smoke/gather_vs_bulk.py`, `examples/smoke/icon_vt_layout.c`.

## 1. Gather/scatter halo exchange against bulk send

Two ranks exchange a **halo of 1024 cells** (out of a 4096-cell field) x 90 levels of
float64: 737,280 bytes per message. Three variants, interleaved, 50 repetitions,
medians of the slowest rank:

| Variant | Pack (ms) | Transport (ms) | Unpack (ms) | End-to-end (ms) | End-to-end GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bulk` (contiguous face) | 0.074 | 0.077 | 0.067 | 0.157 | 4.71 |
| `gather` (arbitrary cells) | 0.870 | 0.084 | 0.969 | 1.726 | 0.43 |
| `bulk-slow-axis` (strided face) | 0.274 | 0.092 | 0.505 | 0.782 | 0.94 |

Observations:

- Transport is the same within noise (77-92 us): the wire does not know the layout.
- The arbitrary-cell gather costs **11.0x** the contiguous face end-to-end; the
  strided-face variant costs **5.0x**. Gather pack and unpack each exceed transport by
  about 10-11x (the end-to-end/transport ratio is about 20x); the slow-axis pack is
  about 3x transport.
- This is the pack-to-network ratio of `docs/initial_experiments.md` section 7 in
  miniature: at 737 KB on a loopback fabric, packing dominates. On a real fabric
  the transport term grows; the experiment must be repeated on Alps to find where
  the crossover sits.
- The gather/unpack cost is a property of the *local* layout and index list, not of
  MPI. A layout that makes the halo contiguous (or a derived datatype that describes
  it) removes it; that is the decision the paper is about.

## 2. ICON-VT sub-computation: fp16 bad against good layout

Kernel: for every edge and level 1..NL-1,
`out[e,k] = 0.5 vn[e,k] + 0.25 vn[e,k-1] + 0.125 (w[c0,k] - w[c1,k])`, with
`c0,c1` from an edge-to-cell table. NE=131072, NL=90, NC=131072, 8 OpenMP threads,
15 repetitions, medians.

- **good** = klev-first (levels contiguous per cell: `vn[e*NL+k]`);
- **bad** = klon-first (cells contiguous per level: `vn[k*NE+e]`);
- **staged** copies the contiguous line of the chosen axis into a local tile
  (64 edges x 16 levels) before the arithmetic: the shared-memory-style load the
  DaCe copy-lowering pass is meant to generate.

| Dtype | Copy GB/s | Good naive GB/s | Bad naive GB/s | Bad/good | Good staged GB/s | Bad staged GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fp64 | 26.2 | 34.8 | 5.27 | 6.6x | 31.4 | 11.6 |
| fp32 | 27.7 | 35.7 | 3.38 | 10.6x | 26.5 | 8.50 |
| fp16 | 34.8 | 18.8 | 2.45 | 7.7x | 12.8 | 4.81 |

End-to-end times for fp16: good naive 6.29 ms, bad naive 48.09 ms, good staged
9.24 ms, bad staged 24.51 ms.

Observations:

- The bad layout loses 6.6-10.6x across precisions in this sub-kernel; fp16 does not
  shrink the gap, because the working set is already line-granular and the bad order
  still touches one useful element per line. This is the precision-amplified
  overfetch the DOCX claims, measured on one shape.
- Staging recovers about half the gap on the bad layout (2.0-2.5x over bad naive) but
  never beats the good layout: the planner should first choose the layout, then stage
  the residual.
- On the good layout, staging is *slower* (12.8 vs 18.8 GB/s at fp16): the copy into
  the tile adds traffic that the already-coalesced access does not need. The copy
  planner must be allowed to answer "no staging".
- fp16 arithmetic is promoted to float on this x86 host, so the fp16 columns measure
  memory behavior, not tensor-core throughput. The layout ordering is what the
  experiment establishes; the absolute fp16 arithmetic rate is not. The good-layout
  fp16 column is 1.9x slower than fp64 at identical layout (18.8 vs 34.8 GB/s): that is
  a compute/instruction effect, not a copy effect, and it is why the copy planner
  predicts direction rather than magnitude.

A second size (NE=NC=65536, NL=90) reproduces the ordering: fp64 bad/good is 4.4x
(7.86 vs 34.75 GB/s), fp16 is 7.3x (2.74 vs 20.1 GB/s); staging recovers 1.6x (fp64)
and 1.9x (fp16) on the bad layout and still loses to the good layout. The effect is
not a single-shape artifact.

Memory-copy context: the pure copy reaches 26-35 GB/s, and the good-layout kernel
reaches 35 GB/s of counted bytes (five streams per element). The kernel is close to
the copy ceiling, so the remaining gap on the bad layout is a layout/overfetch
effect, not an arithmetic effect. This is the regime the paper needs: the layout
decision changes the memory path, not just the instruction schedule.

## 2b. Ault run (ault18, EPYC 7742, 8 threads, job 934342)

Raw outputs: `examples/smoke/results/ault-934342/`. Same sizes and 50 repetitions as the
laptop. Ault has no native FP16, so the fp16 rows are compute-bound and not
representative of a GPU.

Halo exchange (737,280 B):

| Variant | Pack ms | Transport ms | Unpack ms | End-to-end ms |
| --- | ---: | ---: | ---: | ---: |
| bulk | 0.075 | 0.083 | 0.086 | 0.174 |
| gather | 0.761 | 0.091 | 0.768 | 1.562 |
| slow axis | 0.400 | 0.096 | 0.592 | 0.938 |

Gather is **9.0x** bulk and the slow axis **5.4x**; transport stays layout-blind.

ICON-VT sub-kernel:

| Dtype | Good GB/s | Bad GB/s | Bad/good | Bad staged GB/s | Good staged GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp64 | 27.8 | 1.04 | 26.6x | 1.46 | 11.5 |
| fp32 | 22.1 | 0.467 | 47.3x | 0.859 | 12.0 |
| fp16 | 4.10 | 0.422 | 9.7x | 1.11 | 3.68 |

The direction is the same as the laptop, the **magnitude is much larger** (26-47x versus
6.6-10.6x): on this CPU the bad order is also a vectorization cliff (the inner loop has a
large stride and does not vectorize), not only an overfetch. Staging recovers 1.4-2.6x on
the bad layout and is 2.4x slower on the good layout. That is the strongest evidence yet
that the copy planner must consider **whether the chosen axis is vectorizable**, not just
line granularity; the planner's `axis is None`/gather outcome already refuses the
non-vectorizable case.

## 3. What to run on the cluster next

1. Repeat the halo exchange on Alps (GH200) with 2 and 4 ranks, 1 KiB to 16 MiB, and add
   the MPI derived-datatype path; report pack, transport, unpack, and the crossover
   message size. The Ault CPU run is done.
2. Repeat the VT sub-kernel with the real ICON connectivity and the `(nproma,nlev)`
   NVIDIA/AMD line sizes (32 B sector, 128 B line), at fp64/fp32/fp16, and with the
   staged variant generated by DaCe rather than hand-written C.
3. Report per-rank elapsed time, medians with bootstrap CIs, and the exact revision;
   these smoke numbers do not go into the paper.
