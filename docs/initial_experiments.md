<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# MPI cost models: analysis and measurement protocol

This note accompanies the initial experiments in
[`examples/initial_experiments/`](../examples/initial_experiments). It states what the candidate models
assume, which predictions would falsify them, and how the measurements are taken. All numbers produced so
far are functional smoke tests, not evidence for or against the research plan.

## 1. Quantities and units

All times are seconds and all sizes are bytes. For one operation at `P` ranks:

| symbol | meaning |
| --- | --- |
| `n` | payload bytes per rank or per contribution, as named per operation below |
| `B` | modeled critical-path bytes |
| `H` | modeled sequential communication steps |
| `M` | modeled messages on the critical path |
| `L` | modeled latency per sequential step, seconds |
| `o` | modeled per-message overhead, seconds |
| `G` | modeled inverse bandwidth, seconds per critical-path byte |

`L` and `o` are separate only in `postal` and `logp`. In a Hockney model the fitted intercept absorbs both
one message's latency and its overhead; it must not be interpreted as a hardware ping-pong latency without
declaring the convention. For ping-pong, the measured quantity is a round trip, so a one-way latency is
`L/2` only if the two legs are assumed symmetric.

## 2. Candidate models

The fitted models are:

| model | prediction |
| --- | --- |
| `bytes` | `G B` |
| `hockney-global` | `L + G B` |
| `hockney-per-op` | `L_op + G_op B` |
| `postal` | `L H + G B` |
| `logp` | `L H + o M + G B` |

`hockney-per-op` fits one `(L, G)` pair per operation and therefore cannot predict an operation with no
calibration records. The other models share coefficients across operations and can be tested on a held-out
operation.

The coefficients are fitted by relative-error nonnegative least squares:

```text
minimize  sum_i ((prediction_i - time_i) / time_i)^2   subject to every coefficient >= 0.
```

The fit sees only records marked `train`. Errors are reported only on records marked `test`.

## 3. Feature derivations

The features are algorithmic hypotheses, not properties guaranteed by the installed MPI library.

| operation | `B` | `H` | `M` |
| --- | ---: | ---: | ---: |
| ping-pong | `2 n` | 2 | 2 |
| broadcast | `h n` | `h` | `h` |
| reduce | `h n` | `h` | `h` |
| allreduce | `h n` | `h` | `2 h` |
| allgather | `(P - 1) n` | `h` | `h` |
| alltoall | `(P - 1) n / P` | `P - 1` | `2 (P - 1)` |

Here `h = ceil(log2 P)` and, for all-to-all, `n` is the total bytes one rank sends, so `n / P` is the
bytes per destination. The remote-send term is `(P - 1) n / P`; it is neither `P n`, `2 P n`, nor
`(P - 1) n`.

Derivations:

- **Ping-pong.** `Send` then `Recv` puts two sequential legs and `2 n` bytes on the critical path.
- **Tree broadcast / reduce.** A binomial tree has `h` steps; each step carries at most `n` bytes on the
  path from the root, and one message per step is on the critical path. The current feature table counts
  `h` messages, not the `P - 1` messages the whole tree sends, because the model prices a critical path.
- **Recursive-doubling allreduce.** `h` reduce-scatter and `h` allgather steps; each step moves `n` bytes
  on the critical path, and every step has a send and a receive, hence `2 h` messages.
- **Ring allgather.** `P - 1` contributions cross the critical path, in `h` pipelined rounds; `h` messages
  are charged, one per round. This is a hypothesis: a ring needs `P - 1` steps, and the installed
  library may use a different algorithm; `H` sensitivity is tested, not assumed.
- **All-to-all.** Every rank sends to and receives from `P - 1` peers, giving `P - 1` sequential
  destination steps and two messages per step. Only the bytes to the other ranks count, `(P - 1) n / P`.

These choices matter. A model that uses total tree messages for broadcast or reduce is a different model,
not a harmless normalization.

## 4. What the models omit

- **Protocol switching.** OpenMPI changes between eager and rendezvous protocols as `n` grows. A single
  straight line through both regimes is expected to fail at the transition; that is model
  misspecification, not necessarily a bad fitter.
- **Reduction arithmetic.** Broadcast and reduce have identical global features, so every global model
  predicts them identically at equal `n` and `P`. Any measured difference is unmodeled computation or a
  different collective algorithm.
- **Topology and placement.** Shared-memory, socket, and network paths have different `L` and `G`. Mixing
  intra-node and inter-node measurements in one fit produces coefficients that describe neither.
- **Congestion and overlap.** The models price an isolated operation's critical path. They do not predict
  a kernel where packing, communication, unpacking, and compute overlap or contend.

A reduction term `gamma * n_reduced` is the first justified extension if broadcast/reduce residuals show
a systematic size-dependent gap. For large allreduce, a Rabenseifner-style candidate

```text
T ~ 2 h L + 2 ((P - 1) / P) n G + ((P - 1) / P) n gamma
```

is structurally different from the recursive-doubling `h n` feature. It should be treated as a competing
hypothesis, not as an assumption about the algorithm OpenMPI selected.

## 5. Falsifiable predictions

These are the predictions the measurements should test. A negative result is a result.

1. **P1: bytes alone is insufficient.** Across operations at one rank count and a wide size range,
   `bytes` has held-out MAPE above 20% and a worst error ratio above 2x. If it fits, the operations are
   too similar or the size range is dominated by one bandwidth term.
2. **P2: message count matters at small sizes.** `logp` has a lower held-out MAPE than
   `hockney-global` on the small-message half of the test set, especially for allreduce and all-to-all.
   If it does not, per-message overhead is below this machine's timing noise or the feature count is
   wrong.
3. **P3: interpolation is easier than extrapolation.** `hockney-per-op` reaches MAPE below 10% on
   held-out sizes that lie inside the training range, but its error grows when a whole rank count is held
   out. If a per-operation fit transfers across `P`, the `L` and `G` are not rank-dependent on this
   fabric.
4. **P4: one line cannot cover both protocols.** The largest residuals for every global model occur at
   the smallest and largest messages, not in the middle. A U-shaped residual pattern is evidence for a
   protocol transition; a monotone pattern is evidence for a missing term.
5. **P5: operation-specific bandwidth is real.** Per-operation `G` values differ by more than the
   bootstrap variation of the fit. All-to-all should show the largest effective `G` because every rank
   talks to every peer. If all `G` agree, a single bandwidth model is adequate and the per-operation
   machinery is unnecessary.
6. **P6: rank correlation is not enough.** Spearman and Kendall computed over pooled operations and
   sizes can be high merely because large messages are slower than small ones. A model must also report
   error within each `(operation, P)` group and regret for the decision it would make.

## 6. Measurement protocol

`mpi_microbenchmarks.py`:

- runs a real two-leg ping-pong on exactly two ranks; larger jobs skip it instead of failing;
- measures `Bcast`, `Reduce`, `Allreduce`, `Allgather`, and `Alltoall` on any rank count of at least two;
- validates every payload after warmup;
- interleaves `train` and `test` sizes in one seeded order, so drift cannot look like held-out error;
- batches calls until one sample reaches a target duration, then divides by the call count;
- times on every rank with `MPI.Wtime` and records the make-span, the maximum elapsed time over ranks;
- keeps every raw repetition in the JSON and flags a sample set as contended when its spread exceeds the
  shared `relayout.search.measure.Timing` threshold;

`mpi_cost_models.py`:

- fits only `train` records and scores only `test` records;
- can merge several measurement files, for example separate jobs at different rank counts;
- `--test-ranks` and `--test-operations` relabel whole axes as held out;
- reports MAPE, median absolute percentage error, log-ratio RMSE, worst error ratio, Spearman, Kendall
  tau-b, and a per-operation breakdown.

Before using a result in a paper:

- freeze the coefficients on training data before looking at test predictions;
- report calibration residuals as well as held-out errors;
- cluster bootstrap by configuration block, not by individual rank or timer sample;
- keep intra-node and inter-node runs separate;
- record the MPI library version, `MPI.Wtick`, `MPI.WTIME_IS_GLOBAL`, rank placement, and the repository
  revision;
- report decision regret, not only prediction error:

```text
regret = time(measured, model-chosen candidate) / time(measured, best candidate).
```

## 7. From MPI time to a layout decision

The MPI microbenchmarks price communication alone. A laid-out kernel's serialized path is

```text
T_total = T_pack + T_MPI + T_unpack + T_compute.
```

Use `max(T_compute, T_MPI)` only where asynchronous overlap is demonstrated, not by assumption.

For a bandwidth-limited comparison, the plan's equivalent-byte ledger is

```text
S = B_mem + (beta_net / beta_mem) B_net,
T_bw = beta_mem S.
```

The network bandwidth-delay product is `V_lat = alpha_net / beta_net`. For a message below `V_lat`,
charging `M alpha_net` seconds is equivalent to charging `M alpha_net / beta_mem` equivalent bytes; do
not also charge the same latency as a postal term. That would double count it.

The pack and unpack terms are local-memory nests. They can be priced with the existing
`relayout.search.cost` helpers (`nest_memory_time`, `count_nest`, `relayout_time`) or measured directly;
they should not be folded into the fitted `G` of the MPI model.

## 8. Current status and limits

- The scripts have passed two-rank smoke runs and correctness checks on this laptop.
- The reported smoke-fit errors are from tiny messages, few repetitions, one rank count, and an
  oversubscribed shared-memory run. They are not evidence about any real fabric.
- No GPU is available here; GPU layout and precision timings are deferred to a GPU node.
- The layout benchmarks (`omen_transpose.py`, `icon_vt_layout_precision.py`, plus the separately
  maintained `icon_cell_exchange.py` complete path) report measured phases and
  oracle-checked outputs; their current numbers are smoke tests, not paper results.
- `icon_vt_layout_precision.py` writes `rows` with `median_seconds` per configuration while
  `mpi_microbenchmarks.py` writes `records` with `time_seconds` per call: the names differ because
  one times whole configurations and the other times single calls; both keep raw repetitions.
