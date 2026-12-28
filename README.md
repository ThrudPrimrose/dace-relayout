<!-- Copyright 2026 ETH Zurich and the relayout authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# DaCe Relayout

`dace-relayout` (imported as `relayout`) changes how a program stores its arrays.
You write one request.
The request can permute, block and pad arrays, zip and unzip them, cast them, pick sparse formats and
distribute them over ranks.
`relayout` then rewrites a DaCe SDFG or a Python function to match.
Callers keep passing arrays in their original layout.
The package lives outside DaCe.

## Install

Pick exactly one DaCe flavor:

```bash
pip install "dace-relayout[dace]"               # upstream DaCe
pip install "dace-relayout[dace-extended]"      # all features
pip install "dace-relayout[dace-extended,mpi]"  # MPI support
```

Upstream DaCe lacks schedule cleanup, SDFG preparation and SoftHier placement.
Those features raise an error that names `dace-extended`.

From a checkout:

```bash
uv sync --extra dace-extended --extra mpi --group dev
```

Add `--group fortran` for the Fortran kernels. They need LLVM flang.

## Quickstart

Store `B` of a DaCe program column-major:

```python
import dace
import numpy as np

from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.requests import parse_requests


@dace.program
def add(A: dace.float64[4, 6], B: dace.float64[4, 6]):
    A += B


request = parse_requests({"operations": [{"action": "permute", "array": "B", "order": ["i1", "i0"]}]})
sdfg = add.to_sdfg()
apply_requests(sdfg, request)

A, B = np.zeros((4, 6)), np.ones((4, 6))
sdfg(A=A, B=B)  # B stays row-major for the caller
```

[`examples/omen_quickstart.py`](examples/omen_quickstart.py) lays out the OMEN scattering self-energy kernel on a node
and over ranks.
It runs from a checkout.

## Modules

| Module | What it does |
|---|---|
| `relayout.ops`, `relayout.requests` | The request operations, their JSON form and JSON Schema |
| `relayout.layout` | `IndexMap`, the symbolic index arithmetic of a layout |
| `relayout.convert` | Conversion kernels for host (OpenMP C), CUDA/HIP and NumPy |
| `relayout.sparse` | Conversion between `csr`, `csc`, `coo`, `bsr`, `dia` and `ell` |
| `relayout.rules` | How library calls absorb a permuted operand |
| `relayout.passes.sdfg`, `relayout.passes.py` | The rewrites of SDFGs and Python functions |
| `relayout.search` | Layout selection and a per-state cost ledger |
| `relayout.softhier` | Block-cyclic placement on SoftHier memory nodes |

## Documentation

Build the pages in `docs/` with:

```bash
uv run --extra dace-extended --group docs sphinx-build -b html docs docs/_build/html
```

Pages: [requests](docs/layout.rst), [cost ledger](docs/sdfg_cost_analysis.rst),
[MPI cost models](docs/mpi_cost_models.rst), [corpus](docs/corpus.rst), [API](docs/api.rst).

## Tests

```bash
pytest
mpirun -n 2 pytest -m mpi tests
```
