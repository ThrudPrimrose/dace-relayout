<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Initial experiments

Four standalone drivers for the first experimental slice. Each prints a Markdown summary and writes JSON
with the raw repetitions; JSON records carry `"kind": "measured"` or `"kind": "fitted"`. The analysis and
measurement protocol are in [docs/initial_experiments.md](../../docs/initial_experiments.md).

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

## Tests

The pure tests run without MPI:

```bash
pytest -q tests/test_icon_vt_layout.py tests/test_mpi_cost_models.py
```

The MPI tests need two ranks and `--with-mpi`:

```bash
mpirun -n 2 python -m pytest -q -m mpi --with-mpi tests/test_mpi_microbenchmarks.py
```
