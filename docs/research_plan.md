<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Relayout research and SC27 submission plan

**Status:** canonical plan, 9 December 2026  
**Positioning and sources:** [related_work.md](related_work.md)  
**Primary artifact:** rank ownership composed with rank-local physical layout, evaluated on an
ICON-inspired communicated stencil

## 1. Research question and thesis

Can a single layout request preserve distributed stencil semantics while changing both data ownership and
the physical layout inside each rank, and when does that composition improve the complete exchange plus
computation path after conversion costs?

The working thesis is deliberately testable: **composing ownership with rank-local layout exposes
communication costs that a local-layout-only or distribution-only decision cannot represent.** The ICON-like
experiment will test this thesis with identical logical arrays, connectivity, messages, arithmetic, and MPI
transport across layouts. The paper will report the measured result even when the best layout depends on the
regime or relayout does not pay for itself.

The first paper needs one complete vertical slice. It does not need seven kernels, FP8 coverage, a universal
cost model, or a direct full-ICON integration. Those extensions belong after the vertical slice passes every
correctness and measurement gate.

## 2. Evidence classes and claim discipline

Every figure, table, and result record carries one of these labels:

| Label | Meaning | Permitted use |
| --- | --- | --- |
| `analytical` | Arithmetic from declared parameters | Derive hypotheses and inspect model behavior |
| `fitted-demonstration` | Synthetic data generated from a known timing law | Test fitting and ranking implementations |
| `measured` | Timings from an independently executable artifact | Support performance and selection claims |
| `ICON-derived` | Connectivity or values extracted from an identified ICON release and grid | Describe ICON behavior within the recorded artifact scope |
| `ICON-inspired` | Synthetic arrays and explicit connectivity shaped by documented ICON mechanisms | Evaluate relayout without calling the result a full-application measurement |
| `unstructured-control` | Reordered or randomized connectivity | Test sensitivity beyond one mesh ordering |

Analytical calculations cannot validate a performance model. Fitted demonstrations test software, not hardware
prediction. ICON-inspired results must retain that qualifier in captions and prose. Numerical claims from the
two DOCX files remain hypotheses until their scripts and raw outputs are archived and independently reproduced.

## 3. Work package A: complete the representation and lowering

### A1. Preserve the existing contract

Legacy `lower()` behavior must remain unchanged for existing requests. The new API should add the smallest
complete composition of:

- global ownership and exchange information;
- rank-local permutation, padding, blocking, shuffling, and zip/unzip operations;
- logical-to-local and local-to-logical index mappings needed by generated communication; and
- explicit diagnostics for unsupported combinations.

A refused transformation must explain which ownership or layout invariant failed. A supported transformation
must preserve values at every logical index, including padding that never escapes as logical data.

### A2. Prove composition before searching

Focused tests must cover:

1. no local layout, reproducing the legacy lowering and values;
2. local layout without distribution, reproducing the existing single-process behavior;
3. distribution without local layout, reproducing existing ownership and halo behavior;
4. distribution plus each supported local primitive;
5. nontrivial compositions, including padding and an indirect access whose source array is relaid out;
6. uneven ownership, empty local partitions, repeated halo sources, and multiple destination ranks; and
7. transformation refusal cases, with no partially mutated SDFG.

Each correctness repair needs a reproducer that fails on the original code. Tests must retain their original
numerical assertions and tolerances. Equality against a single-rank reference is preferred where the operation
is exact; otherwise the existing documented tolerance remains unchanged.

### A3. Close known rewrite defects before adding candidates

The SDFG cast-to-unzip path must use the same working-array mapping as the Python lowering. Its test must force
the cast path, execute the transformed graph, and compare all logical outputs against the unmodified reference.
Inspection alone is insufficient. Related read/write, nested-access, and temporary-lifetime cases belong in the
same focused regression group.

### A4. Exit criteria

Work package A is complete when:

- old and new API tests pass;
- legacy behavior has an explicit regression test;
- the cast-to-unzip reproducer fails before its fix and passes afterward;
- changed-file pre-commit and `git diff --check` pass;
- no core finding remains classified only as “reported”; and
- an unsupported request has a deterministic diagnostic rather than wrong code or an incidental exception.

## 4. Work package B: build the ICON-like communication microbenchmark

### B1. Scope the first benchmark to documented cell communication

The first benchmark is a three-dimensional cell-centered field with horizontal blocking and multiple vertical
levels. Documented ICON fields use `(nproma, nlev, nblocks)` ordering, and a triangular cell has explicit
connections to three neighboring cells. The benchmark stores horizontal cell identity as `(block, lane)` and
uses an explicit cell-neighbor table. It must not substitute a Cartesian six-neighbor halo.

The first stencil reads the center and its three cell neighbors at the same vertical level and combines them
with fixed level-dependent coefficients. This is an **ICON-inspired control kernel**, chosen to isolate layout
and communication rather than reproduce an ICON dynamical-core equation. Its name, equations, and coefficients
must state that scope.

The source audit will record the exact ICON revision, file paths, structure fields, and communication-pattern
identifiers behind the cell mapping. The initial implementation may use synthetic connectivity, but its
ownership and halo construction must support connectivity replay from an identified ICON grid later.

### B2. Define one logical decomposition

Each rank owns a contiguous or explicitly supplied set of global cells, with ownership independent of local
physical order. Each owned cell has a global identifier, and each neighbor entry resolves to a global source
cell. Owned and halo entries remain distinct.

The runtime constructs the following from the same connectivity used by the reference:

- a deduplicated peer list;
- per-peer send indices in owned source cells;
- per-peer receive indices in local halo slots;
- the logical count and byte payload of every message; and
- a direct check that every nonlocal read receives exactly one valid source value.

Self-owned neighbors use local reads and generate no message. Duplicate neighbors, repeated halo cells,
periodic wraps, uneven rank counts, and a final partial `nproma` block require explicit tests. Ghost storage
follows the benchmark's declared interior-plus-halo ordering; it does not infer global halo contiguity from a
limited-area ICON specialization.

### B3. Compare physical layouts without changing the problem

The initial candidate set is small:

| Candidate | Purpose |
| --- | --- |
| horizontal-contiguous | Match the documented GPU-friendly ICON storage direction |
| vertical-contiguous | Test the conflicting access and packing preference |
| horizontal-contiguous plus padding | Separate alignment effects from permutation effects |
| explicit halo packing with each candidate | Measure gather/scatter cost independently of transport |

Every candidate retains the same global cell IDs, neighbor table, halo membership, per-peer payload, arithmetic,
and output. A prepacked contiguous-buffer exchange supplies the transport baseline. A manually written packing
loop supplies the implementation baseline before automatic lowering is evaluated. Later candidates may add
blocking, mesh permutation, or zip/unzip only if they answer a measured conflict.

Equal wire-byte counts across layouts are a requirement of the core comparison. A separate experiment may vary
ownership or message aggregation, but it must be labeled as a distribution experiment rather than a pure local
layout comparison.

### B4. Measure the consuming path

The primary measured region is:

1. optional one-time conversion into the candidate;
2. gather and pack for each peer;
3. nonblocking sends and receives;
4. completion and unpack into ghost slots; and
5. the cell-neighbor stencil consuming owned and ghost values.

The benchmark reports two primary totals: steady-state exchange plus stencil, and conversion-amortized execution
over a declared iteration count. It also records pack, unpack, communication wait, and stencil phases. An
overlapped variant reports elapsed critical-path time; overlapped components are never summed and presented as
total time.

A packed-message-only measurement diagnoses transport, but it cannot support an end-to-end speedup claim.
An exchange-only result without the consuming stencil can show packing differences but cannot establish that a
layout benefits the application phase.

### B5. Correctness gates

Run correctness before timing on every new candidate:

- one-, two-, and four-rank configurations where the runtime supports them;
- unique global ownership and complete local index coverage;
- all received values equal to a full-array single-rank reference;
- complete stencil output comparison after repeated iterations, not only after initialization;
- sentinels in untouched padding and unused halo slots;
- exact send and receive counts per peer;
- noncontiguous, repeated, and cross-level control accesses where supported;
- CUDA or HIP device-memory checks when the GPU path is added; and
- sanitizer or bounds checks for generated host packing code.

Use deterministic, nontrivial input values so permuted indices cannot pass accidentally. Include affine ramps,
cell and level hashes, and a control whose neighbor order is reversed. Preserve the reference arithmetic order
in the initial correctness comparison.

### B6. Required negative controls

Negative controls guard against a benchmark that always favors the new implementation:

- reverse the neighbor table while preserving its multiset;
- assign several neighbors from the same remote rank;
- use a mesh sized below and above relevant cache capacities;
- compare against a handwritten pack/exchange/unpack implementation;
- compare MPI transport on identical contiguous buffers; and
- run an A/A configuration in which both sides use the same layout and implementation.

A failure of the A/A control to produce comparable timings invalidates the affected measurement session until
its cause is resolved.

## 5. Work package C: measure and explain the interaction

### C1. Experiment stages

| Stage | Question | Minimum variables | Required result |
| --- | --- | --- | --- |
| C0 | Does lowering preserve semantics? | layouts, uneven meshes, rank counts | All numerical and communication gates pass |
| C1 | Does layout change local work? | two axis orders, mesh sizes, levels | Pack and stencil timings with counters |
| C2 | Does that change survive communication? | 2+ ranks, payload sizes, peers | Complete-path and transport-baseline timings |
| C3 | Does conversion amortize? | 1, 10, 100, and workload-relevant iteration counts | Measured crossover or a bounded non-crossover result |
| C4 | Does GPU locality change the ranking? | available GPU, host-staged and GPU-aware paths | Same correctness gates and phase accounting |
| C5 | Does connectivity ordering matter? | blocked, reversed, and unstructured-control tables | Sensitivity results with identical logical reads |
| C6 | Can a model select the layout? | held-out sizes, connectivity, ranks | Selection regret and calibration cost |

C0–C2 form the submission critical path. C3 is required for any amortization claim. C4–C6 strengthen the paper
but cannot displace correctness or the complete CPU/MPI vertical slice.

### C2. Measurement protocol

Every performance record includes:

- repository and DaCe revisions, compiler, MPI, dependency, and driver versions;
- host and device model, node and rank placement, network path, clocks, and power state where exposed;
- mesh, block size, vertical levels, owned and halo counts, peers, messages, and logical payload;
- layout, conversion count, pack implementation, transport, and iteration count;
- warm-ups, timed repetitions, randomization or interleaving order, and raw per-repetition values; and
- correctness status and a cryptographic hash of the input connectivity artifact.

Measure paired candidates in an interleaved order to reduce drift. Use rank-synchronized iteration boundaries,
record the slowest rank's elapsed time for the primary total, and retain per-rank values. Report medians with
bootstrap confidence intervals and the number of independent runs. Show all candidate points used for a ranking
claim and identify any warm-up or outlier rule before inspecting treatment effects.

Profiler counters must support an explanation rather than replace timing. Useful counters include memory
requests, transferred sectors or bytes, cache hits, pack-kernel time, and achieved payload bandwidth. Hardware
counter names and collection settings belong in the result metadata.

### C3. Baselines and fair comparison

The default layout must have the same freedom for schedule optimization as each relayout candidate. If tiling,
vectorization, asynchronous exchange, or MPI datatypes improve the baseline, include the best functioning
variant and report its configuration. Relayout must lower to the same arithmetic and transport rather than win
through a weaker reference.

Compare at least:

1. handwritten natural-layout pack/exchange/unpack/stencil;
2. the logical layout storage-order control with the same optimized schedule;
3. relayout-generated code for each legal candidate;
4. contiguous prepacked MPI transport; and
5. an appropriate MPI derived-datatype path when it supports the same index pattern and memory space.

The derived-datatype comparison attributes generated packing gains against an established mechanism. It does
not stand in for whole-program layout selection.

## 6. Work package D: validate or reject a cost model

The existing `relayout.search.cost` implementation is the baseline. Keep the DOCX's equivalent-byte and
hierarchical three-parameter proposals as alternative models until experiments select a winner. Do not merge
their terminology or equations into a fictional implementation.

### D1. Share one cost ledger

For each candidate, record separable quantities:

- local requested elements, unique cache lines or sectors, transfer bytes, and requests;
- pack and unpack element counts and actual working-buffer traffic;
- per-peer message counts and payload bytes;
- measured or modeled critical-path communication time;
- stencil time;
- one-time conversion cost and invocation frequency; and
- overlap assumptions explicit enough to prevent double counting.

Indirect connectivity uses exact replay or hardware counters. A single global bandwidth ratio cannot replace
message-size, concurrency, staging, or cache measurements where those effects alter candidate order.

### D2. Calibrate and test on disjoint cases

Declare training and test partitions before fitting. Hold out at least one dimension that matters to deployment:
mesh size, vertical levels, connectivity, rank count, or hardware. Rotate the held-out family in sensitivity
analysis.

Evaluate models on the same legal candidates using:

- top-1 selection regret against measured candidates;
- pairwise direction accuracy and rank correlation with confidence intervals;
- conversion-amortization decision accuracy;
- absolute error only as a secondary diagnostic;
- calibration runs and fitting cost; and
- failure cases with their measured counter evidence.

Synthetic Hockney or LogGP records belong in unit tests that verify the fitter recovers a known law. They cannot
enter the hardware-validation sample or inflate its number of points.

### D3. Decision rule

The paper may claim model-guided selection only if the selected model reduces regret on held-out measured cases
against naive byte counting and the existing baseline. If the measured candidates are too easy to distinguish,
add legal intermediate candidates that trade packing, locality, message sizes, and conversion costs. Do not
manufacture noisy synthetic competitors to create a ranking problem.

If no model consistently improves selection, report the measured interaction and retain the model as a negative
or regime-dependent result. Correct lowering and a reproducible communicated-stencil artifact remain useful
contributions without a universal predictor.

## 7. Artifact layout and reproducibility

Keep source DOCX files unchanged as archival research inputs. New executable experiments should live under
`examples/initial_experiments/` or a dedicated benchmark module with focused tests under `tests/`. Promote a
script into a maintained package interface only when another component reuses it.

Each experiment entry point needs:

- a `--help` interface and a small correctness mode;
- deterministic input generation or a referenced immutable input artifact;
- machine-readable JSON or CSV output plus raw repetitions;
- explicit MPI launch instructions and supported rank constraints;
- no network access, GitHub authentication, or cluster submission during ordinary tests;
- optional MPI and GPU imports isolated from CPU-only test collection; and
- a result manifest that separates analytical, fitted, and measured records.

Record an exact command and raw output for every paper figure. Do not commit generated caches, credentials,
large raw traces, or copied ICON source. Store only the necessary connectivity artifact and its provenance,
subject to the source license.

## 8. Paper argument and figures

The paper follows one argument from representation to evidence:

1. **Example:** two consumers of one distributed field prefer different local layouts, while ownership and halo
   values remain fixed.
2. **Method:** ownership and rank-local layout compose in one request, with legal lowering independent of cost
   heuristics.
3. **Correctness:** the ICON-like exchange and consuming stencil preserve single-rank semantics across the
   supported layouts and decompositions.
4. **Measurement:** physical layout changes packing and consuming-stencil costs even with equal MPI payload;
   complete-path results determine whether the change matters.
5. **Decision:** conversion frequency and, if validated, the cost ledger explain candidate selection and its
   failure regimes.
6. **Scope:** the evidence identifies what comes from synthetic ICON-like patterns and what, if anything, comes
   from replayed ICON connectivity.

Plan the evidence around four figures:

| Figure | Story carried by the figure | Dependency |
| --- | --- | --- |
| F1 | Ownership and local layout remain distinct but compose into one lowered exchange | A and B1–B3 |
| F2 | Correctness covers local ownership, halos, and the consuming stencil | A and B5 |
| F3 | Layout changes local packing, stencil, and total time while transport bytes stay controlled | C0–C3 |
| F4 | Conversion frequency or a held-out model decides when a candidate wins | C3 and D |

F4 becomes a conversion-amortization plot if the model does not pass D2. A result-free draft may contain
explicit `pending` placeholders tied to output scripts, never anticipated speedups.

### Refutable contributions

The final contribution list should select only claims supported by the completed experiments:

1. The composed request lowers ownership plus rank-local layout while preserving legacy behavior and numerical
   semantics, tested by A and B5.
2. The ICON-inspired artifact exposes the effect of local layout on packing, exchange, and consuming-stencil
   execution under controlled logical communication, tested by C0–C2.
3. Conversion accounting predicts the measured amortization regimes, or a validated cost model reduces held-out
   selection regret, tested by C3 or D2.

A generic claim to invent joint layout–distribution optimization is excluded by prior work. See
[related_work.md](related_work.md) for the closest systems and required comparisons.

## 9. SC27 schedule and decision gates

The official SC27 schedule states that submissions open on **25 February 2027**. Abstracts are due on
**25 March 2027**, and papers are due on **1 April 2027**, with no extensions. The mandatory artifact-description
appendix is due on **28 April 2027**. Recheck the official call before each submission action.

| Checkpoint | Target | Exit gate |
| --- | --- | --- |
| P0 | 16 December 2026 | Distribution/local-layout API, cast-to-unzip repair, focused regressions, B1 source mapping |
| P1 | 13 January 2027 | C0–C2 CPU/MPI vertical slice, raw records, handwritten and prepacked baselines |
| P2 | 3 February 2027 | Conversion amortization, negative controls, first complete result figures |
| P3 | 17 February 2027 | GPU path and cost-model evaluation included only if their gates pass |
| P4 | 3 March 2027 | Main experiments frozen, all paper numbers trace to raw outputs, artifact commands documented |
| P5 | 17 March 2027 | Complete internal draft, primary-source related-work pass, limitations and cold review |
| P6 | 24 March 2027 | Final abstract and paper validation; submit abstract by the official 25 March deadline |
| P7 | 31 March 2027 | Final paper validation; submit paper by the official 1 April deadline |
| P8 | 27 April 2027 | Reproduce artifact on clean resources and submit the mandatory appendix by 28 April |

### Go/no-go review on 3 March 2027

Proceed with SC27 only if the draft has:

- correct legacy and composed lowering;
- an executed, communicated, numerically checked ICON-like vertical slice;
- fair manual and transport baselines;
- raw measurements with uncertainty and complete metadata;
- a scoped claim against TCE, DISTAL, datatype compilation, and related work; and
- one coherent result beyond API plumbing.

Missing GPU measurements or a successful cost model does not block an otherwise strong artifact and measured
interaction. Missing correctness, an end-to-end communication result, or independently checked positioning does
block submission. If those gates fail, continue the same work packages toward a later venue rather than submit
projected numbers.

## 10. Immediate execution queue

1. Finish A1–A4 and independently inspect every regression against the pre-fix implementation.
2. Write the B1 provenance note from the official ICON revision, then freeze the logical cell-neighbor schema.
3. Implement the single-rank reference and connectivity-derived peer/halo map before any timing loop.
4. Add the one-, two-, and four-rank correctness controls, including uneven blocks, repeated sources, and
   untouched sentinels.
5. Add handwritten packing and prepacked transport baselines; check equal logical payload and output.
6. Run the two-axis-order C0–C2 matrix and archive raw interleaved repetitions.
7. Add conversion-frequency measurements and decide whether the first figure supports an interaction thesis.
8. Add GPU, connectivity replay, and model selection only in that dependency order.

The immediate definition of success is an executable, correct vertical slice with trustworthy raw records. A
speedup is an experimental outcome, not an acceptance criterion for the implementation.
