<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Ledger coverage: loop trips, library nodes, selector (proposal)

**Status:** proposal, no code yet.

`relayout.search.ledger.sdfg_ledger` prices top-level map nests with `count_nest` and MPI
library nodes with the message formula. Three gaps keep it from being a complete
attribution layer.

## Goal

1. **Loop trip counts.** A state inside a `LoopRegion` is counted once. Read
   `init_statement`, `loop_condition` and `update_statement` for the form
   `i = a; i < b; i += s`, and multiply the state's iterations, local traffic and
   communication calls by the trip count. A non-static bound marks the loop unmodeled.
2. **Library-node traffic.** A state whose only code is a non-MPI library node (`MatMul`,
   `Gemm`, `Reduce`) is marked unmodeled today. Price each from its operand shapes and
   strides: every operand read once and the output written once, in cache blocks of the
   laid-out array. Nodes without a rule stay unmodeled. (`passes/sdfg/library_rules.py`
   holds layout-permutation rules, not traffic; the new rules go in `ledger.py`.)
3. **Selector switch.** `assign.model_costs` scores each candidate with `count_nest`.
   A `cost_source="ledger"` option scores the same candidates with `sdfg_ledger`, so the
   comparison experiment runs both without touching the default path.

## Files

- `src/relayout/search/ledger.py`: `loop_trips(region, symbols)`, the loop multiplier,
  the library-node rules.
- `src/relayout/search/assign.py`: `cost_source` on `model_costs`.
- `tests/test_sdfg_ledger.py`: a 10-iteration loop, a nested loop, a `MatMul` state,
  and one kernel scored by both cost sources.

## Acceptance

- A 10-iteration loop reports exactly 10x the single-iteration bytes and messages.
- A symbolic loop bound raises in strict mode.
- A `MatMul` state is priced by its rule, never zero.
- Both cost sources select the same candidate on a case both model; the difference on a
  held-out case is reported.

## Risks

- The loop parser accepts one form and refuses the rest rather than guessing.
- A library rule counts compulsory traffic only; tiling reuse inside the library call is
  not modeled.
