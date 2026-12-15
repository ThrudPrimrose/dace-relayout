# Changelog

## 0.4.1 (2026-12-15)

- Device conversion kernels: compile under NVRTC, keep NaN bits, round once as ml-dtypes 0.7 (2d9fd30)

## 0.4.0 (2026-12-14)

- Build empty OrderedSets from an empty list (727e8cc)
- Lock dace-extended 1.1.7 (046bf67)
- Drop the last dace.sdfg.narrowing imports, require dace-extended 1.1.7 (48da989)
- Tile sequential loops with dace's LoopTiling instead of a hand-built tile loop (4134df4)
- Use ordered_set.OrderedSet directly and drop the local copy (e3a3380)
- Hide the DaCe distributions, not the dace module, in the no-DaCe import test (32ce844)
- Spell the tile block index py_floor, following dace-extended 1.1.6 (366b63a)
- Detect the DaCe flavour by distribution and keep cost.py importable on spcl's dace (286b7f1)
- Ship two exclusive DaCe flavours: extras main and extended, no default (5ef27ea)
- Run the schedule cleanup as one optional pass after the layout (e4ec5b2)
- Raise dependency floors to the latest releases and fix a stale comment (727f2af)
- Require dace-extended 1.1.5 (6c77b28)
- Per-array residency and keep-layout boundaries for SDFG requests (f77b0a5)
- Fit the nonnegative cost model with scipy.optimize.nnls (6f10498)
- Declare sympy, drop unused islpy and z3-solver, OrderedSet for indirect accesses (a13fdca)
- Compute the cost models' rank correlations with scipy.stats (0782584)
- Port the example scripts' JSON documents to pydantic models (db52e8c)
- Follow dace-extended 1.1.4: MinimizeAccessStrides and diff_is_zero (e633a4a)
- Move the SC27 paper plans out of the package docs (17ab02f)

## 0.3.0 (2026-12-12)

- Type-check the unsupported record subset regression (ad08680)
- Make record zip and unzip FP-independent (a67d9b8)
- icon halo stencil: point-to-point docstring wording, drop the unused synchronize return (451800c)
- release_patch.sh: a capped pin is left alone; hpcagent-bench moves by hand (same script as dace-alloy) (a743a07)

## Unreleased

- relayout installs no DaCe by default: choose one extra, `dace-relayout[main]` (spcl's `dace>=2.0.0b2`) or `dace-relayout[extended]` (`dace-extended>=1.1.7`), declared exclusive to uv. `import relayout` with neither raises one `ImportError` naming both. On spcl's dace the features built on modules only dace-extended has (`prepare`, `untile_blocked_loops`, `canonicalize_schedule` and so the schedule cleanup, the layout search, `relayout.softhier`) raise an `ImportError` naming `dace-relayout[extended]` at use (`relayout.flavour.extended_only`); the Syrk and Symm rules load on dace-extended only. `ordered_set.OrderedSet` (imported directly, a declared dependency) and the narrowing helpers (`as_expr`, `as_basic`, `simplified`, `SymbolicLike`, in `relayout.passes.sdfg.common`) replace `dace.ordered` and `dace.sdfg.narrowing` (gone in dace-extended 1.1.7) in every module, so both flavours run the same code. CI runs the tests on both flavours; tests marked `extended` skip on spcl's dace
- `canonicalize_schedule` tiles sequential loops (`LoopRegion`) like maps, tiles and orders the maps in one worklist (no rescan per tiling), and a request's `schedule_cleanup` runs it after the layout (default off); `apply_requests` propagates memlets once, not once per laid-out array (7x faster at 20 arrays)
- The SDFG cast is injected: `apply_requests` takes an optional keyword-only `cast` callback
  (`SdfgCast = Callable[[dace.SDFG, str, Precision, bool], str]`) instead of calling FP-Arena itself; a
  request containing `cast` without a callback is refused before any request operation mutates the SDFG.
  The `fparena` checkout group, the FP-Arena typing override, the FP-Arena-backed examples
  (`icon_vt_layout_precision.py`, `zekin_staging`) and their numerical tests are gone; the relocated
  cast adapter is tactics' now. An `outer_rank` on `zip_arrays` / `zip_struct` fuses a block record
  (a `ContainerArray` of `Structure`) that `unzip_array` splits into independent arrays.

## 0.2.0 (2026-12-11)

- `lower_with_layout` returns each laid-out array's ownership and rank-local `IndexMap` (`LoweredArray`): local permutation, padding and ragged cuts need no row-major check, and composing shuffle, zip or unzip with ownership is refused by name. An unzip after a cast splits the cast working array, not the input buffer
- `relayout.softhier.placement_for`: a block-cyclic `dace.placement.Placement` of a laid-out array over SoftHier HBM nodes (symbolic extents are refused)
- `relayout.search.ledger`: a per-state SDFG cost ledger. Nested SDFGs are counted recursively, write-conflict memlets charge their other subset, and a state with scalar code but no top-level map nest is reported unmodeled (strict mode raises instead of reporting zero)
- Corpus and examples: K1-K7 layout isolates, an ICON-inspired halo exchange (single-rank oracle, connectivity-derived peers and send/receive indices), a typed three-entity halo stencil, and initial ICON, OMEN and MPI-model experiments
- Strict mypy and pyright (standard) over `src/` and `tests/` in `pyproject.toml`, pre-commit and CI; the package ships `py.typed`; `relayout.ops` exports `Bit`, and its `Annotated` field aliases (`ArrayName`, `Dim`, ...) are types only, no longer called

## 0.1.2 (2026-11-23)

- fortran is a checkout group, not a published extra: dace-fortran is not on PyPI, so an extra naming it
  could resolve to whatever someone registers there (39f662f)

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
  README); the `fortran` extra needs a checkout.
- **License.** GPL-3.0-or-later.
