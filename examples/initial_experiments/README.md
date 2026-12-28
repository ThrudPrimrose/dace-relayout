<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Initial experiments

Each driver prints a Markdown summary and writes JSON with all repetitions. The JSON says whether a number is
`measured` or `fitted`. [docs/mpi_cost_models.rst](../../docs/mpi_cost_models.rst) gives the protocol.

## OMEN: transpose before communication

```bash
MPI4PY_RC_INITIALIZE=0 mpirun -n 2 python examples/initial_experiments/omen_transpose.py \
    --scale 8 --out omen_transpose.json
```

The driver compares three layouts. `identity` is the default. `phase2` keeps each atom's energy window
contiguous. `precomm` also transposes in the pack, before the Alltoall. All three send the same bytes. Each is
checked against `omen_sse.reference`. The rank count must divide `Nkz` and `NE`.

## MPI microbenchmarks

```bash
MPI4PY_RC_INITIALIZE=0 mpirun -n 2 python examples/initial_experiments/mpi_microbenchmarks.py \
    --out measurements.json
```

The driver measures ping-pong, broadcast, reduce, allreduce, allgather and alltoall at `train` and `test`
message sizes. A sample takes the time of the slowest rank. Ping-pong needs exactly two ranks. You can merge
files from several rank counts into one fit.

## MPI cost models

```bash
python examples/initial_experiments/mpi_cost_models.py measurements-*.json --out fits.json
python examples/initial_experiments/mpi_cost_models.py measurements-*.json \
    --test-ranks 8 --out fits-held-out-ranks.json
```

The script fits `bytes`, `hockney-global`, `hockney-per-op`, `postal` and `logp` on the `train` records. It
reports the error and rank correlation on the `test` records. `hockney-per-op` cannot predict an operation
without `train` records.

## ICON-inspired cell exchange

```bash
mpirun -n 2 python examples/initial_experiments/icon_cell_exchange.py --out icon_cell_exchange.json
```

A synthetic exchange over three cell neighbors, with a stencil that reads the halo, in three layouts. All
layouts send the same bytes. It is a control experiment and no ICON result.

## Tests

These tests run without MPI:

```bash
pytest -q tests/test_mpi_cost_models.py tests/test_omen_transpose.py tests/test_icon_cell_exchange.py
```

The MPI tests need two ranks:

```bash
mpirun -n 2 python -m pytest -q -m mpi tests/test_mpi_microbenchmarks.py
```

The MPI drivers import `mpi4py` at the top, so even `--help` needs `mpirun`:

```bash
MPI4PY_RC_INITIALIZE=0 mpirun -n 2 python examples/initial_experiments/mpi_microbenchmarks.py --help
```
