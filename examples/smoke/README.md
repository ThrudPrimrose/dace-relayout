<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Smoke experiments

Two single-machine experiments that size the effects the paper cares about. They are
**not paper evidence**: one laptop, loopback MPI, hand-written C. The measured tables and
caveats are in [`../../docs/smoke_experiments.md`](../../docs/smoke_experiments.md).

## Halo exchange: gather/scatter against bulk send

```bash
mpiexec -n 2 .venv/bin/python examples/smoke/gather_vs_bulk.py \
    --cells 4096 --levels 90 --reps 50 --warmup 10
```

`mpiexec` is the working launcher here; `mpirun`'s PRRTE help files are missing on this
machine. The script prints a CSV of pack/transport/unpack/end-to-end medians and a JSON
summary. Two ranks exchange 1024 cells x 90 levels of float64 in three layouts:
contiguous face, arbitrary-cell gather, and the strided face of the other storage order.

## ICON-VT sub-computation: fp16/fp32/fp64 layout and staging

```bash
mkdir -p /tmp/vt
cc -O3 -march=native -fopenmp -DREAL=double examples/smoke/icon_vt_layout.c -o /tmp/vt/fp64
cc -O3 -march=native -fopenmp -DREAL=float  examples/smoke/icon_vt_layout.c -o /tmp/vt/fp32
cc -O3 -march=native -fopenmp -DREAL=_Float16 examples/smoke/icon_vt_layout.c -o /tmp/vt/fp16
OMP_NUM_THREADS=8 /tmp/vt/fp64 131072 90 131072 15
```

The kernel is the vertical+edge ICON-VT sub-computation; `good` is level-major
(klev-first), `bad` is cell-major (klon-first), and `staged` copies the contiguous line
into a local tile (the shared-memory style the copy planner is meant to generate).
The output is CSV: `dtype,variant,phase,ms,gb_per_s`.

## What they established

- Transport is layout-blind (77-92 us, equal within noise); pack/unpack vary 5-11x at
  equal bytes. The lever is the local copy, not the wire.
- The bad layout loses 6.6-10.6x across fp64/fp32/fp16; staging recovers 2.0-2.5x on
  the bad layout but never beats the good layout, and is slower on the good layout.
- The copy planner (`~/Work/dace/dace/sdfg/analysis/copy_planner.py`) predicts the
  direction (stage iff the run is line-amplified) but not the magnitude.
