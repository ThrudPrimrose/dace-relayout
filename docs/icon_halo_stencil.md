<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# ICON-inspired typed halo-stencil control

## Source ledger

The control was audited against the official ICON repository, tag `release-2026.10-public`, commit
[`7de853356c97db40d9f57105c58e72c3bf822cb0`](https://gitlab.dkrz.de/icon/icon-model/-/tree/7de853356c97db40d9f57105c58e72c3bf822cb0).
The load-bearing mechanisms are:

- [`src/grid/mo_model_domain.f90`, lines 183–187](https://gitlab.dkrz.de/icon/icon-model/-/blob/7de853356c97db40d9f57105c58e72c3bf822cb0/src/grid/mo_model_domain.f90#L183-187):
  cell connectivity carries three neighboring-cell entries.
- [`src/parallel_infrastructure/mo_sync.f90`, lines 241–257](https://gitlab.dkrz.de/icon/icon-model/-/blob/7de853356c97db40d9f57105c58e72c3bf822cb0/src/parallel_infrastructure/mo_sync.f90#L241-257):
  three-dimensional arrays are synchronized by exchange routines before their halos are consumed.

These sources identify a mechanism, not the equation or synthetic grid below. They do not establish a universal
halo ordering for every ICON domain: global-domain and limited-area specializations differ. The control therefore
constructs explicit reciprocal peer maps and never infers contiguity from an ICON synchronization label.

## Numerical control

The periodic synthetic mesh has the same number of cell, edge, and vertex identifiers and multiple vertical levels.
Each owned cell reads its center and three neighboring cells, three incident edges, and three incident vertices at
its level. Six fixed level-dependent coefficients combine those values:

```text
out[c,k] = coeff[0,k] * cell[c,k]
         + sum(coeff[j+1,k] * cell[cell_neighbors[c,j],k] for j in 0..2)
         + coeff[4,k] * sum(edge[cell_edges[c,j],k] for j in 0..2)
         + coeff[5,k] * sum(vertex[cell_vertices[c,j],k] for j in 0..2)
```

The coefficients, connectivity, and initial values are deterministic and non-symmetric. The equation is deliberately
smaller than an ICON dynamical-core stencil; neither the grid nor the values are ICON measurements. Evidence generated
by this artifact is **`ICON-inspired`**, not `ICON-derived` and not a full-application performance result.

The runtime constructs the three entity decompositions independently, deduplicates repeated remote sources, exchanges
typed nonblocking peer messages, and consumes local connectivity over owned-plus-halo arrays. Horizontal, vertical,
and padded-horizontal candidates reuse relayout's existing `IndexMap` conversion. Inverse maps address physical slots;
padding remains poisoned throughout correctness checks.

## Checks and interpretation

The test gates include uneven four-rank ownership replay, reciprocal payload maps, repeated halo refresh, independent
single-rank and two-step global references, untouched padding, all three physical layouts, an SDFG consumer, and a real
multi-rank MPI run. Each layout starts its correctness sequence from the same initial fields. The SDFG comparison is
bitwise and disables compiler FP contraction for that check rather than introducing a numerical tolerance.

Timing records separate conversion, prepacked transport, packing, communication, unpacking, stencil, and total phases.
These are small synthetic measurements, not predictions of another machine or calibrated ICON performance. Use
`examples/icon_halo_stencil.py` to regenerate them; avoid concurrent benchmarks and record the full launch environment.
