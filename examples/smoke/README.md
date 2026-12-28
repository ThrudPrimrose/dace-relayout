<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Smoke experiments

Two single-node scripts isolate layout effects.

## Halo exchange: gather/scatter vs. bulk send

```bash
mpiexec -n 2 python examples/smoke/gather_vs_bulk.py \
    --cells 4096 --levels 90 --reps 50 --warmup 10
```

Two ranks exchange a cell-by-level halo in three ways: a contiguous cell range, a list of cells and a strided
range. The script prints CSV medians of pack, transport, unpack and end-to-end time, then a JSON summary.
The `bulk-slow-axis` rows under `results/` predate a fix. They gathered a list of cells.

## ICON-VT sub-computation: layout and staging

```bash
mkdir -p /tmp/vt
cc -O3 -march=native -fopenmp -DREAL=double examples/smoke/icon_vt_layout.c -o /tmp/vt/fp64
cc -O3 -march=native -fopenmp -DREAL=float  examples/smoke/icon_vt_layout.c -o /tmp/vt/fp32
cc -O3 -march=native -fopenmp -DREAL=_Float16 examples/smoke/icon_vt_layout.c -o /tmp/vt/fp16
OMP_NUM_THREADS=8 /tmp/vt/fp64 131072 90 131072 15
```

The program compares a level-major (`good`) and a cell-major (`bad`) layout of one ICON kernel, each with
and without tiled staging. It prints CSV rows `dtype,variant,phase,ms,gb_per_s`.
