<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Smoke experiments

Two standalone single-node scripts that isolate the layout effects studied in this repository:

## Halo exchange: gather/scatter vs. bulk send

```bash
mpiexec -n 2 python examples/smoke/gather_vs_bulk.py \
    --cells 4096 --levels 90 --reps 50 --warmup 10
```

Exchanges a cell-by-level halo between two ranks across three layouts (contiguous face,
arbitrary-cell gather, and strided face) and prints CSV medians (pack, transport, unpack,
end-to-end) plus a JSON summary. Transport time is layout-independent at equal wire bytes;
differences come from local pack and unpack. In `results/ault-934342` the `bulk-slow-axis` rows still
gathered the arbitrary cells instead of the contiguous range.

## ICON-VT sub-computation: layout and staging

```bash
mkdir -p /tmp/vt
cc -O3 -march=native -fopenmp -DREAL=double examples/smoke/icon_vt_layout.c -o /tmp/vt/fp64
cc -O3 -march=native -fopenmp -DREAL=float  examples/smoke/icon_vt_layout.c -o /tmp/vt/fp32
cc -O3 -march=native -fopenmp -DREAL=_Float16 examples/smoke/icon_vt_layout.c -o /tmp/vt/fp16
OMP_NUM_THREADS=8 /tmp/vt/fp64 131072 90 131072 15
```

Compares level-major (`good`), cell-major (`bad`), and tile-staged (`staged`) variants of the
vertical+edge ICON-VT kernel across precisions, emitting CSV (`dtype,variant,phase,ms,gb_per_s`).
Staging recovers part of the strided penalty on the cell-major layout but does not beat the
level-major layout.
