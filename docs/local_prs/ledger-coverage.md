<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Local PR: ledger coverage (loop trips, library nodes, selector)

**Branch:** `local-pr/ledger-coverage` (based on `initial-experiments`)
**Status:** proposal, no code yet.

## Goal

Close the three ledger gaps that keep it from being a complete attribution layer:

1. **Control-flow loop trip counts.** A state inside a `LoopRegion` is counted once.
   Parse `LoopRegion.loop_condition`/`init_statement`/`update_statement` for the common
   `i = a; i < b; i += s` form, multiply `iterations`, local traffic and communication
   calls by the trip count; mark a loop unmodeled when the condition is not static.
2. **Library-node bodies.** `MatMul`, `Gemm`, `Reduce` and `Copy` are currently priced
   from their connector memlets. Consult `relayout.passes.sdfg.library_rules` for the
   operation's real traffic (and at least mark unimplemented rules unmodeled).
3. **Selector connection.** `assign.model_costs` cuts each kernel out per candidate and
   calls `count_nest`. Add a `cost_source` switch so the comparison experiment can score
   the same candidates with `sdfg_ledger` and with `count_nest`, without changing the
   production selection path.

## Files

- `src/relayout/search/ledger.py`: `loop_trips(region, symbols)`, loop multiplier,
  library-node branch, `KernelLedger.time`.
- `src/relayout/search/assign.py`: optional `cost_source="ledger"`.
- `tests/test_sdfg_ledger.py`: a 10-iteration loop, a nested loop, a `MatMul` state, and
  an assign/ledger agreement test on one kernel.

## Acceptance

- Loop SDFG report exactly 10x the single-iteration local bytes and messages.
- A symbolic loop bound raises in strict mode.
- A `MatMul` state is either priced by its rule or unmodeled, never zero.
- `assign` with `cost_source="ledger"` selects the same candidate as `count_nest` on a
  case where both are modeled; the difference is reported on a held-out case.

## Risks

- Loop condition parsing is a restricted parser, not a symbolic solver; refuse anything
  unusual instead of guessing.
- Library rules may not exist for every node; unmodeled is the correct fallback.
