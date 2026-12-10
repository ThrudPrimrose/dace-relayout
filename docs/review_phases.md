<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Review phases: red-team findings and dispositions

**Status:** 10 December 2026. Reviewers are DeepSeek V4.1 Flash agents with different
lenses (claims/evidence, technical design, paper foundation). Each phase ends with a
revision and a re-review. This file records what was found and what changed.

## Phase 1 — three independent red teams

| Lens | Agent | Main verdict |
| --- | --- | --- |
| Claims and evidence | claims reviewer | 12 findings; first reject on "80 SUCCESS presented as layout evidence", the Fortran-mirror tautology, and a 2x wire-byte error in the ledger. |
| Paper foundation | SC reviewer | strongest contribution is the equal-wire-byte controlled comparison; the model is the weakest and cannot be contribution 4 yet; cut the 40-kernel table from the paper, keep it as an artifact appendix; smoke tests are not evidence. |
| Technical design | technical reviewer | (see phase 2; the findings below also cover its ground) |

### Dispositions

| Finding | Action taken |
| --- | --- |
| R1 "80 SUCCESS" reads as layout evidence | `kernel_designs.md` now states these are numerical equivalence checks, not performance evidence; the measured smoke numbers live in `smoke_experiments.md`. |
| R2 a third of the kernels have no layout candidates | `kernel_designs.md` adds a per-module status: 24 swept, 6 candidate-defined, 6 analysis-only. No claim that every kernel is swept. |
| R3 Alltoall wire bytes off by 2x | `ledger.py` now reports buffer bytes and wire bytes separately; `Alltoall` wire is `(P-1)/P` of the buffer (3456 B, not 6912 B); test pins it. |
| R4 "the ledger supplies the costs assign consumes" | corrected: the ledger is a reporting prototype, shares `count_nest`, and is not yet the selector's cost source. |
| R5 replay promised but absent; silent zeros | `sdfg_ledger(..., replay=..., strict=True)`: strict mode raises on an indirect access; a test on e6 pins it; all top-level nests are summed. |
| R6 Fortran mirror is a tautology; shapes contradict | section renamed to a convention check; says explicitly it cannot fail and is not a Fortran result; the contradictory shapes are fixed (k20, k21, k22, k23). |
| R7 unsourced numbers, no bibliography | unsourced percentages removed or attributed; a Sources section with primary papers added. |
| R8 "measured model" overclaim | `cost_models.md` now says calibrated on microbenchmarks, never validated on a measured candidate set. |
| R9 network_time double-charges latency | fixed to `max(bytes*G, messages*L/concurrency)`; test added. |
| R10 `phi` formula wrong, tiers unimplemented | formula corrected to `max(1, B_granule/(rho*run))`; tiers/placement moved to roadmap and marked not implemented. |
| R11 silent comm guesses | unknown operations raise; missing rank symbol with communication raises; buffer bytes are read from `_inbuffer`/`_outbuffer`/`_buffer` edges. |
| R12 "every candidate" subset | stated that k02/k13 sweep a representative subset. |
| Paper: cut scope | the paper plan keeps the ICON vertical slice; the 40-kernel corpus is positioned as the artifact regression suite. |
| Paper: missing experiment | the two-consumer conflict is named in `cost_models.md` and the smoke plan. |

## Phase 2 — after revision

Re-review of the revised documents, the smoke reports, the DaCe copy-planner design,
and the MPI token-ordering review.

**Paper-lens reviewer.** Foundation is stronger ("claims were downgraded rather than
defended"); the single weakest claim remains model-guided selection, which has no
held-out measured point. The smoke experiments establish direction and effect size but
no transferable GB/s. The minimal paper experiment is one kernel, 6-8 legal candidates,
one GPU node, with the ledger scoring the same candidates (bytes-only vs LogGP vs
gate+LogGP). The copy planner answers direction but not magnitude; it needs a reuse
term, and the fp16-good slowdown is a compute effect outside the planner.

Dispositions: added `Pattern.reuse` and the reuse-aware amplification; the planner doc
now states it predicts direction, not magnitude, and names MLP/prefetch as the missing
magnitude term; the fp16 compute caveat is in `smoke_experiments.md`; the minimal
experiment is in section 3 of that file. The paper keeps only the ICON vertical slice
and the two-consumer conflict; `kernel_designs.md` is the artifact appendix.

**Technical re-review (phase 3).** Found remaining conventions and edge cases: the
Alltoall message count is bidirectional while its bytes are unidirectional; `Barrier`
has no buffer edge, so the price path raised; `Gather`/`Scatter`/`Redistribute` were
skipped instead of marked unmodeled; `local_time`/`network_time` did not consult
`unmodeled`; `phi` was stated three different ways; the k21 "transpose" story was
false (both packs are contiguous block copies; only unpack granularity differs); the
smoke payload was not reproducible from the command; one shared token scalar would
create a two-cycle; and an integer request is still a host output.

Dispositions: the message/byte convention is documented in `ledger.py` and the design
doc; `Barrier` is priced without a buffer; unpriced communication nodes are marked
unmodeled; every time accessor raises in strict mode; `phi` is
`lines*line_bytes/(reuse*run_bytes)` with a 1.5 staging threshold in
`copy_planner.py`; k21's comments and `sse_mpi.f90` say block granularity, not a
transpose; the smoke report states the 4096-cell field and 1024-cell halo; the token
design uses one transient per link and no longer claims an integer request avoids the
host wait.

**Final simplification pass.** Counts are generated from the sweep files (24 swept, 6
candidate, 6 analysis-only); the per-kernel Fortran shapes are one table plus one
footnote; the cost models keep the acceptance contract and drop the fair-review prose;
the SDFG analysis reports only what the prototype does and moves tiers, placement and
GVSoC to the roadmap; `review_phases.md` is an internal log.

## Phase 4 — cluster evidence and local PRs

Ault came back; job 934342 on `ault18` (EPYC 7742, 8 threads) ran the MPI halo and
ICON-VT smokes. Raw outputs in `examples/smoke/results/ault-934342/`: gather is 9.0x
bulk at equal bytes, and the bad VT layout loses 26.6x (fp64), 47.3x (fp32) and 9.7x
(fp16) to the good one. The larger CPU ratios than the laptop show the bad order is
also a vectorization cliff. The remaining roadmap work is written up as proposals:
[ledger_coverage.md](ledger_coverage.md), dace `doc/design/copy_transpose_lowering.md` and
hpcagent-bench `docs/distributed-mpi-kernels.md`.

## Simplification passes

1. **Kernel designs:** replaced per-kernel Fortran prose with one convention section and
   a status column; the shapes now appear once, in the table.
2. **Cost models:** the two DOCX models are compressed; the acceptance contract is kept.
3. **SDFG analysis:** tiers, placement and GVSoC are explicitly roadmap; the API section
   describes only what `ledger.py` does.
4. **Smoke report:** separates measured numbers from paper evidence and states the
   single-machine caveat once.

## Added artifacts from the reviews

- `src/relayout/search/ledger.py` + `tests/test_sdfg_ledger.py` (8 tests): strict,
  replay-aware, wire bytes, no latency double count.
- `examples/smoke/gather_vs_bulk.py` (MPI gather vs bulk) and
  `examples/smoke/icon_vt_layout.c` (fp16/fp32/fp64 layout + staging).
- `docs/smoke_experiments.md` with the measured tables.
- In `~/Work/dace`: `dace/sdfg/analysis/copy_planner.py` + 13 tests, the
  `CopyLoweringPlan` and `TokenizeCommOrder` passes + 4 tests, `comm_ordering.py` + 5 tests,
  and the two design docs.
