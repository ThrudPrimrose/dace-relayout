<!-- Copyright 2026 ETH Zurich and the relayout authors. SPDX-License-Identifier: GPL-3.0-or-later -->

# Changelog

## 0.8.0 (2026-12-30)

Every fix below is for a request that changed what a program computes, or that was ignored without a word.

- `dace-relayout[dace-extended]` needs dace-extended 1.2.1 or newer. Version 1.2.0 can compute wrong values in two forms of
  loops on the CPU.
- SDFG layouts keep the cells a program does not write. An argument now skips the conversion at the start only if every
  cell is provably written on every path. Early returns, loops and maps that may run zero times, views, partial writes and
  MPI receives on the root rank count as partial. Before, such cells came back as uninitialized memory.
- An accumulating copy, a view named by its own memlet, a view of a view, and a slice passed to a nested SDFG keep their
  meaning. `schedule_cleanup` leaves a loop with a `break` untiled, and unblocking rewrites conditions too.
- `resident` and `convert=False` are refused for an argument that `zip` or `unzip` regroups. Both were ignored.
- Python passes fill the receive buffer of an MPI call before it is packed, and refuse a permuted array in an mpi4py call
  they do not know. They read masks, negative indices and `np.newaxis` right on padded and blocked arrays, count tiles of
  loops with composite bounds right, and take array sizes as they were at the call when the function reassigns them.
- An MPI call moves both sides in one element type when a cast covers only one of them, and sends a result computed from a
  permuted array in the program's order. Writes and receives through `A.reshape(-1)` or `A.ravel()` reach the array.
- SDFG `zip` keeps a write before the reads that follow it. Conditional writes work in struct `zip`, `unzip` and
  `unzip_complex`, and `unzip` takes stencils that it refused as an isolated node.
- A receive is unpacked after the wait on its own request, and nonblocking collectives after theirs. Ranks that receive
  nothing keep their buffer.
- The search converts an argument before a loop that may run zero times, and refuses an array that a condition reads.
- `Requests.named` includes the arrays of `unzip_complex` and `zip_complex`.
- Python code passes a function a row-major copy of a permuted or padded array, and the function's writes come
  back, also out of branches, loops and `return`. A function that keeps the copy while the program writes the array
  later raises a `ValueError` at run time. An array and its alias in one call, `np.diag(A)`, `np.nditer(A)` and an array
  kept in a list and written later are refused.
- The search counts memory traffic in one place for its cost model and its ledger. It counts loops, copies, views and
  nested SDFGs, where a kernel in a loop used to cost one iteration. It refuses what has no static count by name: a
  branch that touches memory, a while loop, and a library node that computes (expand it first). `Traffic` replaces
  `NestCounts` and `ArrayTraffic`, and `AssignmentCosts.untrusted` is gone.
- Measured times add up state timers only. Timers of the copies inside a state were added a second time.
- Complex arrays: a cast of a complex array that is split later runs on its parts, in any order of the operations.
  `unzip_complex` also splits the complex temporaries of the products it touches. `zip_complex` joins products with real
  coefficients, transposes and sums again, and refuses complex coefficients, write conflicts, batched products, Gemv and
  Dot before it changes anything. A split with `compute=complex` no longer computes wrong values for copies in a map.
- `unzip` keeps a loop with a `break` and the order of writes. Prior values of Syrk, slices of TensorDot and
  TensorTranspose, and fills of a row are laid out right.
- New refusals, since the layout cannot be proven: a permuted Gemm or Syrk whose prior value is another array, C++ tasklets
  over a range whose strides change, a range combined with an `unzip` index read from data, and TensorDot with explicit
  `*_dims`.
- `split_complex(compute=)` takes `ComplexCompute`, `part_pairs` takes the arrays, and kernel parameters are named
  `relayout_*`. The result of `apply_requests` also names arrays of `zip_complex` and cast parts. `UnblockDimensions.verbose` is gone.
- Removed: `zip_struct`, `indirect_accesses`, `IndirectAccess`, `conflict_report`, `ConflictRow`,
  `brute_force_trajectories`, and the option `pending` of the Python `zip_arrays`.
- `rules.contracted_axes` is gone. Use `transpose_axes`. `passes.py.cast_array.PRECISION_TYPES` is now
  `NUMPY_PRECISIONS`, and `search.ledger.CollectiveKind` is an enum.

## 0.7.0 (2026-12-26)

- SDFG layouts no longer change results for copies between two access nodes, strided slices and views of views,
  nested SDFGs inside nested SDFGs, arrays read by a condition or a loop, slices of zipped or unzipped arrays, and
  programs that return early.
- Python `keep_layout` refuses a call that takes a slice, a transpose or a reshape of a requested array, which got
  the laid-out cells. A local that may view another array is refused, not copied. A write through an array held in a
  dict now comes back.
- The `zip_complex` pass refuses parts whose complex name is an array the program uses, which it overwrote. It keeps
  real code that it wrongly turned into complex code where a name is assigned twice or a part of a local value is
  taken.
- SDFG `keep_layout` is honoured by `zip`, which ignored it. A request that splits an array a kept node takes is
  refused.
- An MPI broadcast of a laid-out or zipped array that needs packing reaches every rank. Only the root had the data.
- `unzip_complex` splits `Bcast`, `Send` and `Recv`, which it refused. It refuses `Isend` and `Irecv` of a split array
  by name, since the two parts cannot share a request.
- `zip_complex` joins the two halves of a split `Bcast`, `Send` or `Recv` again and keeps the order of the exchanges.
- A refused request names the array and says what to pass: a factor, part count, pad amount or grid extent that
  names an array size, a `linear_shuffle` of a digit of unknown or other extent, and a mismatched `unblock` or
  `unsplit`.

## 0.6.1 (2026-12-26)

- `dace-relayout[dace-extended]` needs dace-extended 1.2.0 or newer.
- A pass that needs an array names the container and refuses any other kind.

## 0.6.0 (2026-12-25)

- The extras carry the PyPI name of the DaCe they install: `dace-relayout[dace]` (was `main`) and
  `dace-relayout[dace-extended]` (was `extended`). The old names are gone.
- `unzip_complex` stores complex arrays (default: all) as real and imaginary part arrays on an SDFG, so a cast can
  store them below complex64. Tasklets compute in real arithmetic on the parts (`compute: real`, typed per
  operation by a precision pass) or keep complex arithmetic (`compute: complex`, a storage-only cast). MPI exchanges
  run once per part, and a complex `MatMul` becomes four real ones (BLAS at the parts' precision).
- `zip_complex` stores real and imaginary part arrays (default: every `<name>_re`/`<name>_im` pair) as one complex
  array again. The tasklets computing one element's parts are gathered into one (fused through scalars, siblings
  merged), split matrix products merge back into one complex `MatMul`, and real arithmetic that is the real form of a
  complex operation (`+ - * /`, conjugate, real operands) is recognized and written as complex again.
- A default `zip_complex` takes only the `_re`/`_im` pairs a complex type can hold, and leaves others alone.
- Python requests honour `resident` (no conversion), `keep_layout` (a called function gets a row-major copy in
  the original element type) and `schedule_cleanup`, as SDFG requests do.
  The calls in one statement share one copy of an array; an array the statement also uses beside them is refused.
- Complex products split for `Gemm`, `BatchedMatMul`, `Gemv` and `Dot` besides `MatMul`, with real or complex
  `alpha` and `beta`, accumulation, a sum into the result and one real operand. `unzip_complex` refuses every complex
  value without a split form before it changes anything, and takes complex `exp`, `abs`, `real()` and `imag()`.
  Fixes: a product reduction ran once per part, a partly written argument lost its other elements, an in-place `beta`
  was dropped, `zip_complex` turned a real product on a part into a complex one or failed on an unrelated integer
  `_re`/`_im` pair, a real start value of a sum also started its imaginary part, and a tasklet assigning a complex
  name from its own parts read an overwritten one.
- An argument keeps the elements a nested SDFG does not write, and the old values that a `Reduce` without identity or
  a library node with `beta` adds to, in every pass that converts arguments.
- Runs on dace-extended 1.2.0 as well as 1.1.13: block indices are recognized where DaCe moves them out of a floor, and
  `UntileBlockedLoops` no longer relies on hooks that 1.2.0 removed.

## 0.5.0 (2026-12-15)

- Allow `keep_layout` together with precision casts; zip arguments through one state; read bf16/fp8 widths from
  `ml_dtypes`.
- Exclude `corpus/` from the published wheel; move research notes to the workspace; make the test suite xdist-safe and
  warning-free; lock `dace-extended>=1.1.13`.

## 0.4.1 (2026-12-15)

- Compile device conversion kernels under NVRTC, preserving NaN payloads and matching `ml-dtypes` single rounding.

## 0.4.0 (2026-12-14)

- Split DaCe dependency into mutually exclusive `main` and `extended` extras with flavor detection.
- Add per-array `resident` and `keep_layout` boundaries plus optional `schedule_cleanup` on SDFG requests.
- Use DaCe's `LoopTiling`, `MinimizeAccessStrides`, `py_floor`, `ordered_set.OrderedSet`, `scipy.optimize.nnls`,
  `scipy.stats`, and Pydantic models for experiment JSON; require `dace-extended>=1.1.7`.

## 0.3.0 (2026-12-12)

- Decouple record `zip`/`unzip` from FP precision tooling and add unsupported record-subset regression tests.

## 0.2.0 (2026-12-11)

- Add `lower_with_layout` (`LoweredArray`), `relayout.softhier.placement_for`, and `relayout.search.ledger` (per-state
  SDFG local + MPI cost ledger).
- Add K1–K7 layout witness kernels, ICON-inspired halo stencil, and initial ICON/OMEN/MPI experiments.
- Enable strict `mypy` and `pyright` across `src/` and `tests/` and ship `py.typed`.

## 0.1.2 (2026-11-23)

- Move `fortran` to a checkout-only dependency group (`dace-fortran` is not published under that extra).

## 0.1.1 (2026-11-23)

- Depend on `dace-extended` from PyPI, fix wheel corpus symlink deduplication, and add `helpers/release_patch.sh`.

## 0.1.0 (2026-11-23)

Initial PyPI release (`dace-relayout`, imported as `relayout`): unified request algebra (`relayout.ops`,
`relayout.requests`), SDFG and Python-AST layout passes (`relayout.passes`), fused conversion kernels
(`relayout.convert`), and benchmark corpus (`relayout.corpus`).
