<!-- Copyright 2026 ETH Zurich and the relayout authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# DaCe Relayout

Composable data-layout, struct zip/unzip, sparse-format, and distributed-ownership transformations for NumPy and DaCe
SDFGs, maintained outside DaCe core. A single validated request specifies how a kernel's arrays are laid out, cast,
and distributed; `relayout` rewrites the SDFG or Python AST and generates fused CPU/GPU conversion kernels.

## Install

`dace-relayout` (imported as `relayout`) requires selecting exactly one DaCe flavor extra (`dace` for upstream DaCe or
`dace-extended` for DaCe extended), plus optional `mpi`:

```bash
pip install "dace-relayout[dace]"               # upstream DaCe (core layout passes)
pip install "dace-relayout[dace-extended]"      # dace-extended (all features: schedule cleanup, search, SoftHier)
pip install "dace-relayout[dace-extended,mpi]"  # add MPI passes
```

From a checkout:

```bash
uv sync --extra dace-extended --extra mpi --group dev   # add --group fortran for Fortran kernels (needs LLVM flang)
```

SDFG precision casts accept a caller-injected callback on `apply_requests`; cast requests without one are refused.

## Quickstart

[`examples/omen_quickstart.py`](examples/omen_quickstart.py) applies local and distributed layouts to the OMEN
scattering self-energy kernel:

```python
from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.corpus.omen_sse.sse import sse
from relayout.ops import ArraySpec, lower
from relayout.requests import parse_requests

local = parse_requests(
    {
        "operations": [
            {"action": "permute", "array": "G", "order": ["i2", "i0", "i1", "i3", "i4"]},
            {"action": "permute", "array": "dH", "order": ["i0", "i1", "i3", "i4", "i2"]},
        ]
    }
)
sdfg = sse.to_sdfg(simplify=True)
apply_requests(sdfg, local)
sdfg(**arrays, **sizes)

distributed = parse_requests(
    {
        "startup": {"grid": ["P"]},
        "operations": [
            {"action": "distribute", "array": "G", "grid_dim": 0, "dim": 1, "scheme": "block"},
            {"action": "distribute", "array": "Sigma", "grid_dim": 0, "dim": 0, "scheme": "block"},
            *({"action": "replicate", "array": a} for a in ("neigh_idx", "dH", "D")),
        ],
    }
)
lower(distributed.run([ArraySpec(name, 5) for name in ...], ranks=4))
```

## Package overview

| Module | Role |
|---|---|
| `relayout.ops` / `relayout.requests` | Request algebra (`startup`, `cast`, `format`, `zip`/`unzip`, `unzip_complex`/`zip_complex`, digit ops, `distribute`, `replicate`, `place`), JSON serialization, and Pydantic JSON Schema |
| `relayout.layout` | `IndexMap` symbolic logical-to-physical and inverse index arithmetic |
| `relayout.convert` | Fused single-pass cast + layout + sparse gather kernels (OpenMP C, CUDA/HIP, NumPy) |
| `relayout.sparse` | Canonical CSR-based planning and conversion across `csr`, `csc`, `coo`, `bsr`, `dia`, `ell` |
| `relayout.rules` | Library-node absorption rules for permuted operands (transpose, einsum, BLAS flags) |
| `relayout.passes.sdfg` / `relayout.passes.py` | Parallel SDFG and Python-AST passes (`prepare`, `relayout_array`, `zip_arrays`, `unzip_array`, `split_complex`, `zip_complex`, `pack_mpi_buffers`, `unblock_dimensions`, `untile_blocked_loops`, `canonicalize_schedule`, `apply_requests`) |
| `relayout.search` | Global layout selection (Viterbi DP over LogGP/measured costs) and per-state SDFG cost ledger |
| `relayout.softhier` | Block-cyclic `dace.placement.Placement` mapping onto SoftHier HBM nodes |

## Documentation

Sphinx reStructuredText documentation lives in `docs/` (configured for Read the Docs via `.readthedocs.yaml`):

```bash
uv run --extra dace-extended --group docs sphinx-build -b html docs docs/_build/html
```

Key pages: [Requests & Algebra](docs/layout.rst) · [SDFG Cost Analysis](docs/sdfg_cost_analysis.rst) ·
[MPI Cost Models](docs/mpi_cost_models.rst) · [Corpus](docs/corpus.rst) · [API Reference](docs/api.rst).

## Tests

```bash
pytest
mpirun -n 2 pytest -m mpi tests
```
