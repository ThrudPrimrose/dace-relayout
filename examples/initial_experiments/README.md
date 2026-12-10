<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Initial experiments

Standalone drivers for the first experimental slice, plus `icon_halo_exchange.py`, a pure library
(no CLI, no JSON) with the single-rank reference and the ownership-to-peer derivation the
communication experiments build on. Each driver prints a Markdown summary and writes JSON
with the raw repetitions; driver JSON records carry `"kind": "measured"` or `"kind": "fitted"`.
The analysis and measurement protocol are in [docs/initial_experiments.md](../../docs/initial_experiments.md).

## ICON velocity tendencies: layout x precision

```bash
python examples/initial_experiments/icon_vt_layout_precision.py --target cpu   # validate, no GPU
python examples/initial_experiments/icon_vt_layout_precision.py --target gpu --out icon_vt.json
```

Compares `klon`, `klev`, and `vn-klev` at fp64/fp32/fp16. Every point is checked against the numpy oracle
before it is timed. The GPU path lowers through FP-Arena (install the `fparena` group); CPU timings are only
a smoke test.

## OMEN: transpose before communication

```bash
MPI4PY_RC_INITIALIZE=0 mpirun -n 2 python examples/initial_experiments/omen_transpose.py \
    --scale 8 --out omen_transpose.json
```

Compares the default layout with `phase2` (contiguous atom energy windows) and `precomm` (the same transpose
moved into the pack before the Alltoall). All configurations communicate the same bytes and are checked
against `omen_sse.reference`. `Nkz` and `NE` must both divide by the rank count.

## MPI microbenchmarks

```bash
MPI4PY_RC_INITIALIZE=0 mpirun -n 2 python examples/initial_experiments/mpi_microbenchmarks.py \
    --out measurements.json
```

Measures a real ping-pong, broadcast, reduce, allreduce, allgather, and alltoall over interleaved train and
held-out message sizes. Every rank times every call; a sample's time is the make-span. Larger rank counts
skip ping-pong and can be merged into one fit.

## MPI cost models

```bash
python examples/initial_experiments/mpi_cost_models.py measurements-*.json --out fits.json
python examples/initial_experiments/mpi_cost_models.py measurements-*.json \
    --test-ranks 8 --out fits-held-out-ranks.json
```

Fits `bytes`, `hockney-global`, `hockney-per-op`, `postal`, and `logp` on training records only and reports
held-out error, rank correlation, and a per-operation breakdown. `hockney-per-op` cannot predict an operation
with no calibration records.

## ICON-inspired cell exchange

```bash
mpirun -n 2 python examples/initial_experiments/icon_cell_exchange.py --out icon_cell_exchange.json
```

A synthetic three-cell-neighbor exchange plus consuming stencil in three physical layouts, with equal message
entries and wire bytes. It is a control, not an ICON application result (sources in
[docs/icon_halo_stencil.md](../../docs/icon_halo_stencil.md)).

## Tests

The pure tests run without MPI:

```bash
pytest -q tests/test_icon_vt_layout.py tests/test_mpi_cost_models.py tests/test_icon_halo_exchange.py \
    tests/test_omen_transpose.py tests/test_icon_cell_exchange.py
```

The MPI tests need two ranks (the pure sizing tests in `test_mpi_microbenchmarks.py` also run
without mpirun wherever `mpi4py` is importable):

```bash
mpirun -n 2 python -m pytest -q -m mpi tests/test_mpi_microbenchmarks.py
```

MPI drivers need the MPI launch prefix even for `--help` (top-level `mpi4py` import):

```bash
MPI4PY_RC_INITIALIZE=0 mpirun -n 2 python examples/initial_experiments/mpi_microbenchmarks.py --help
```
