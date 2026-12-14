<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Cost models: what exists, what the DOCX proposals are worth, what to do

**Status:** 10 December 2026. Scope:
`docs/initial_experiments.md` (measurement protocol), `src/relayout/search/cost.py`
(the implemented model).

## 1. The implemented model

`relayout.search.cost` prices one memory level with a LogGP-style law:

```text
T_nest = max(B * G, M * L / C) + o * M
```

- `B` bytes moved at transfer granularity (sectors), `M` requests at line granularity;
- `L`, `o`, `g`, `G`, `line_bytes`, `sector_bytes`, `bw_saturated`, `bw_core`, and a
  measured outstanding-miss knee `C`;
- a written block is fetched and written back (factor 2);
- `count_nest` derives `B` and `M` from the SDFG: memlets give the accessed ranges,
  the loop ranges give the iteration structure, and the laid-out `IndexMap` strides
  give how many new lines/sectors each step touches;
- a data-dependent access has no static count and must be replayed
  (`replayed_blocks`), otherwise it is refused rather than guessed;
- `assign.py` runs a per-array Viterbi over kernel layouts, charging
  `relayout_time` (a streaming lower bound) at every change, and `validate` checks the fitted parameters against a second supplied measurement; that is a
  consistency check, not a validation of a layout decision.

It is implemented and calibrated on microbenchmarks, but it has **never been validated
against a measured candidate set**: no layout decision has yet been compared with the
measured winner. Its weak points are equally concrete: one tier at a time, no cross-kernel
cache reuse, no congestion, and a conversion cost that is a lower bound.

## 2. The two DOCX proposals

### 2.1 “2-Stage Gate + Equivalent-Byte Model”

Stage 1 is a zero-parameter feasibility gate: library/TC alignment, bank-conflict-free
shared memory, contiguous blocks for zero-copy RDMA. Stage 2 scores feasible layouts by

```text
S = B_hbm + lambda * B_net,  lambda = beta_net / beta_hbm
```

plus a one-line latency guard when the per-message payload is below the
bandwidth-delay product.

**What is right.** The gate is the most robust part: a layout that cannot feed the
library is not a candidate at any byte count. The dimensional argument is sound — one
bandwidth ratio and one exact transfer granularity are cheap to obtain and do not
drift with schedule changes. Small-message latency is a genuine failure mode of pure
byte counting.

**What is not established.** The DOCX's own stress test shows pure byte counting
picks the wrong OMEN layout without the gate; with the gate the decision is restored,
but that is a feasibility rule, not a cost model. The model has no reuse term beyond a
static neighbourhood count, no concurrency, and no protocol transition. The “0%
calibration” claim applies to the datasheet granularity, not to `lambda` or to achieved
bandwidth. The rank-correlation numbers in the DOCX come from a handful of synthetic
or same-design points, so they are hypotheses, not validation (too few
independent points, no held-out cases, and datasheet granularity presented as validation).

### 2.2 “Hierarchical 3-Parameter Model”

Every tier (SMEM/TCDM, HBM, NVLink, Slingshot, SoftHier edge-HBM/NoC) has

```text
(L_tier, G_tier, B_tier)
```

with one dimensionless granularity amplification `phi` turning an access pattern and
element width into effective bytes, and a Roofline-postal sum across tiers, with
`max(compute, transfer)` under demonstrated overlap.

**What is right.** It separates physically orthogonal quantities, anchors `B_tier` in
datasheet constants, and makes precision enter through one explicit multiplier. That
is the right shape for a compiler model: three constants per tier, all measurable.

**What is not established.** `phi` is doing all the work. For affine strides it is
derivable; for indirect accesses (ICON connectivity, OMEN neighbour gather) it is a
replay statistic, not a closed form. The shared-channel conservation rule is a
zeroth-order contention model. The “Roofline-postal sum” is only correct when overlap
is demonstrated; otherwise it double-counts latency. And the DOCX's validation is
analytical/synthetic, with no held-out measured points.

## 3. What I think

1. **Keep the gate.** Implement it as a hard filter on candidates, with explicit
   diagnostics. It is cheap, explainable, and prevents the failure mode both DOCX
   files document.
2. **Keep the existing LogGP ledger as the baseline.** It is SDFG-derived and calibrated; replacing it with a byte counter would lose the concurrency and sector
   terms that matter on GPUs. The DOCX's most defensible contribution is not “fewer
   parameters” but “separate feasibility from scoring” and “price the tier ratio”.
3. **Add the 3-parameter tier model as a competing scorer, not as the model.** Feed it
   from the same SDFG ledger (`docs/sdfg_cost_analysis.md`) and compare it with LogGP
   and bytes-only on held-out cases. Report top-1 regret, direction accuracy with
   confidence intervals, and conversion-amortization accuracy, not just correlation.
4. **Do not sum overlapped phases.** Use `max(compute, transfer)` only where the code
   demonstrates overlap (non-blocking MPI with a compute interval, TMA double
   buffering, iDMA double buffering). Otherwise serialize.
5. **Treat small-message latency as a guard, not a term.** The existing
   `initial_experiments.md` already warns that charging both postal latency and
   equivalent bytes double-counts; pick one per message regime and declare it.
6. **A negative result is publishable.** If neither the 3-parameter model nor LogGP
   reduces held-out regret on the ICON slice, report the measured interaction and the
   failure regimes. The artifact and the correctness results stand without a universal
   predictor.

## 4. Acceptance tests for any replacement model

| Test | Pass condition |
| --- | --- |
| Held-out top-1 regret | lower than bytes-only and no worse than LogGP on ≥ 2 held-out axes (size, connectivity, ranks, hardware) |
| Direction accuracy | pairwise ordering with bootstrap CI, not pooled Spearman alone |
| Conversion decision | predicts amortize/not-amortize on the 1/10/100-iteration sweep |
| Calibration cost | parameters measurable by one ping-pong and one STREAM run per tier |
| Failure exposure | names the regimes where it loses (small messages, indirect reuse, contention) |

Any model that cannot be measured on the same candidates as the baseline does not
enter the comparison.

## 5. Concrete next experiment

1. Build the SDFG ledger for the ICON-like vertical slice and for the OMEN isolates
   (`docs/sdfg_cost_analysis.md`).
2. Score every legal candidate with: bytes-only, LogGP (existing), 3-parameter tier
   model, and the feasibility gate + each.
3. Measure the same candidates with the protocol of `initial_experiments.md`.
4. Pre-register the held-out split; report regret and all points.
5. Freeze the winner for the paper; keep the others as the ablation.
