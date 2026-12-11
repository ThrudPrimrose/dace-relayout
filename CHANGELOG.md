# Changelog

## 0.2.0 (2026-12-11)

- `lower_with_layout` returns each laid-out array's ownership and rank-local `IndexMap` (`LoweredArray`): local permutation, padding and ragged cuts need no row-major check, and composing shuffle, zip or unzip with ownership is refused by name. An unzip after a cast splits the cast working array, not the input buffer
- `relayout.softhier.placement_for`: a block-cyclic `dace.placement.Placement` of a laid-out array over SoftHier HBM nodes (symbolic extents are refused)
- `relayout.search.ledger`: a per-state SDFG cost ledger. Nested SDFGs are counted recursively, write-conflict memlets charge their other subset, and a state with scalar code but no top-level map nest is reported unmodeled (strict mode raises instead of reporting zero)
- Corpus and examples: K1-K7 layout isolates, an ICON-inspired halo exchange (single-rank oracle, connectivity-derived peers and send/receive indices), a typed three-entity halo stencil, and initial ICON, OMEN and MPI-model experiments
- Strict mypy and pyright (standard) over `src/` and `tests/` in `pyproject.toml`, pre-commit and CI; the package ships `py.typed`; `relayout.ops` exports `Bit`, and its `Annotated` field aliases (`ArrayName`, `Dim`, ...) are types only, no longer called

## 0.1.2 (2026-11-23)

- fortran and fparena are checkout groups, not published extras: dace-fortran and FP-Arena are not on PyPI, so an extra naming them could resolve to whatever someone registers there (39f662f)

## 0.1.1 (2026-11-23)

- test_search_assign: C reads B transposed and reversed (one affine access), which no interchange aligns with B's writer; reading B both ways gave a Min() index and dropped A from the middle kernel (f51eea7)
- DaCe extended 1.0.0: subsets.union takes the SDFG's facts; the assignment test's C reads B both ways, since canonicalize now interchanges a lone transposed reader into its writer's map and fuses the two (7feae24)
- Depend on dace-extended (DaCe extended on PyPI, import dace) in place of plain dace; upstream dace is never installed (0dd868e)
- Wheel from a checkout: exclude the corpus symlink so relayout/corpus is added once (uv's git builds failed on a duplicate __init__.py) (0b0e7c7)
- release_patch.sh: no commits since the last tag is nothing to release, not an error (8e110f3)
- helpers/release_patch.sh: patch release vX.Y.Z -> vX.Y.(Z+1) with tag, GitHub release and PyPI upload (b2d2744)

## 0.1.0 (2026-11-23)

The first release, published on PyPI as `dace-relayout` (import `relayout`).

- **Requests.** One request schema (`relayout.requests`, `relayout.ops`) says how a kernel's arrays are laid out,
  cast and distributed: permutations, blockings, casts and MPI / NCCL / RCCL distributions, checked before any
  rewrite.
- **Rewrites.** The same request lowers a numpy / mpi4py program or a DaCe SDFG (`relayout.passes`) and generates the
  kernels that convert the data between layouts (`relayout.convert`).
- **Corpus.** Reference kernels from stream, transpose and sparse kernels to ICON, CLOUDSC and OMEN (`relayout.corpus`),
  with an OMEN quickstart (`examples/omen_quickstart.py`).
- **Python.** 3.12 and later, no upper bound. DaCe follows the `extended` branch, installed from GitHub (see the
  README); the `fortran` and `fparena` extras need a checkout.
- **License.** GPL-3.0-or-later.
