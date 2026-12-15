<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Implementing the cost model as SDFG analysis

**Status:** 10 December 2026. Companion to `docs/cost_models.md`.
Prototype: `src/relayout/search/ledger.py`; tests `tests/test_sdfg_ledger.py`.

## 1. Answer

Yes. The SDFG already holds everything a tier ledger needs: symbolic shapes, memlet
subsets, array strides, schedules, storage types, nested SDFGs, library nodes, MPI
nodes, and (after lowering) the `IndexMap` of every array. The local half is already
analyzed by `relayout.search.cost.count_nest`; the missing pieces are a single pass
that keeps the numbers per kernel/tier, communication nodes priced from their buffers,
and ownership-aware redistribution. `ledger.py` is the prototype of that pass.

What cannot be read off statically: data-dependent (indirect) accesses, cache reuse
across kernels, congestion, and protocol transitions. Those are replay, measurement,
or declared assumptions, and the design marks them as such instead of guessing.

## 2. What the SDFG provides

| Need | SDFG source |
| --- | --- |
| Iteration space | map entries' `range`, `params`, nesting via `scope_dict` |
| Access footprint | memlets' `subset` (Range), `dynamic` flag, `volume` |
| Element width, layout | `sdfg.arrays[name].dtype`, `.strides`, `.shape`, `.total_size` |
| After lowering: physical map | `IndexMap.physical/logical/live/extents` |
| Memory tier | `storage` (`CPU_Heap`, `GPU_Global`, `GPU_Shared`, `Snitch_TCDM`, ...) |
| Placement (SoftHier) | `desc.placement`: `node_of`, `offset_of`, `local_shape` |
| Library calls | library nodes (`MatMul`, `Gemm`, `Copy`, `Reduce`, ...), their rules |
| Communication | MPI nodes (`Isend`, `Irecv`, `Alltoall`, `Allgather`, ...), buffer memlets |
| Program order | states, control flow, `kernel_per_state` / `line_graph` |
| Symbols | `sdfg.facts()`, `sdfg.constants`, caller-supplied values |

## 3. Design of the pass

### 3.1 Pipeline

```text
canonicalize (prepare, kernel_per_state)
        |
for each kernel (state with one top-level map nest):
        local  = count_nest(state, entry, line_bytes, sector_bytes)
        comm   = price_comm(state, ranks)
        conv   = conversion kernel at every layout change
        |
ledger[kernel] = {iterations, arrays{msgs,bytes}, comm[], unmodeled[]}
        |
tier evaluation: local LogGP or (L, G, B, phi) per tier
        |
selection: Viterbi per array over kernel layouts (existing assign.py)
```

### 3.2 Local traffic

`count_nest` is the local analyzer. It unions each array's memlet subsets over the
nest, computes the per-iteration new blocks from the address expression
`sum_d index_d * stride_d` and the loop steps, and multiplies by the iteration count.
Changing a candidate layout changes the strides the pass reads, so the same analysis
scores every layout without special cases. Written arrays move twice.

Indirect accesses: the memlet is `dynamic`, so the pass refuses a static count. The
caller supplies `replayed_blocks(indices, block_elements)` in traversal order, which
returns `(streaming, distinct)` per access; the design keeps both bounds and reports
which one the selection used.

### 3.3 Communication

Each MPI node is priced from its buffer (`_inbuffer`/`_outbuffer` or the incoming
memlet) and a critical-path message formula, with `h = ceil(log2 P)` tree steps:

| Operation | Messages per rank | Bytes |
| --- | --- | --- |
| `Alltoall` | `2(P-1)` | `(P-1)/P * n_buffer` |
| `Allgather` | `h` | `(P-1) n` |
| `Allreduce` | `2h` | `h n` |
| `ReduceScatter` | `h` | `(P-1)/P n` |
| `Reduce`, `Bcast` | `h` | `h n` |
| `Barrier` | 1 | 0 |
| `Send`/`Recv`/`Isend`/`Irecv` | 1 | memlet bytes |

A node counts as communication only when it is a library node with a buffer connector (or
the barrier): the standard library's local `Reduce` shares its class name with the MPI one.

The formulas are hypotheses about the installed algorithm, exactly as declared in
`initial_experiments.md`; the ledger names the operation and reports the numbers, so a
measurement can refute them. The prototype prices `sse_mpi`'s `Alltoall` as
`2(P-1)` messages, a buffer of `6912` bytes for `P=2, Nkzl=2, NEl=2, NA=6, Norb=3`
complex128, and `3456` wire bytes (`(P-1)/P` of the buffer, excluding the self chunk).

### 3.4 Halo and redistribution

Halo storage is not injective and is outside `AxisSplit`; the SDFG already contains
the pack and unpack copies, so their memlets give the send/recv indices. Two ways to
get the volume:

1. **Static:** when the pack/unpack subsets are affine, count them like any other
   nest; the halo map is then just another array in the ledger.
2. **Replay:** for connectivity-driven halos (ICON), replay the send index list and
   use `replayed_blocks`. The relayout `icon_halo_stencil` control carries exactly
   these lists.

A redistribution (energy→momentum) is the pair of pack/unpack copies plus the MPI
node; the ledger reports three lines, so the conversion is attributable.

### 3.5 What is reported now, and what is roadmap

Reported today: local LogGP traffic per state (all top-level nests), MPI message counts
and wire bytes from the nodes' buffers, `unmodeled` diagnostics, and a network time that
never charges latency twice. Not implemented: tier parameters, `phi`, placement/SoftHier
channel accounting, and recursion into nested SDFGs. Those are the roadmap below, in
value order.

## 4. The prototype

`src/relayout/search/ledger.py`:

```python
ledger = sdfg_ledger(sdfg, symbols, line_bytes=128, sector_bytes=32)
ledger.kernels        # one KernelLedger per state
ledger.totals()       # (messages, bytes)
ledger.local_time(p, concurrency)
ledger.network_time(latency, inverse_bandwidth, concurrency)
```

- `KernelLedger`: `iterations`, `messages`, `bytes_moved`, per-array `(messages, bytes)`,
  `comm: list[CommTraffic]`, `unmodeled` diagnostics.
- `CommTraffic`: operation, critical-path messages, wire bytes, buffer bytes.
- `comm_messages` / `wire_bytes`: the table above; an unknown node raises.
- `sdfg_ledger(..., replay=..., strict=True)`: a data-dependent access needs a replay
  entry; without one strict mode raises instead of reporting zero. All top-level nests
  of a state are summed.
- Local traffic comes from `count_nest`; communication from MPI nodes.

Tests (`tests/test_sdfg_ledger.py`, 8 passed):

- `sse_mpi`: one `Alltoall`, 2 messages at `P=2`, buffer 6912 B, wire 3456 B.
- `k19 batched_gemm`: positive local traffic, no communication.
- formulas for Alltoall/Allgather/Allreduce/Isend, and an unknown operation raises.
- an indirect SDFG (`e6_indirect_stencil`) raises in strict mode and reports
  `unmodeled` in diagnostic mode.
- `network_time` never charges latency twice, and its per-message overhead is explicit.
- a `Barrier` needs no buffer and costs one message; a `Gather` (no price rule) is
  unmodeled and strict mode raises.
- a scalar loop with no top-level map nest is unmodeled (strict raises), not silent zero.

## 5. Limitations and roadmap

| Limitation | Consequence | Next step |
| --- | --- | --- |
| Library nodes are priced by their connector memlets | a `MatMul`/`Copy` ignores its internal loops and library rules | use the per-op rules in `passes/sdfg/library_rules.py` |
| A state inside a `LoopRegion` is counted once | the trip count is missing from `iterations` | multiply by `program.loop_spans` |
| Inner tasklet/scalar loops are not priced | an inner-product depth (k19) is unmodeled, not zero | charge the non-map subset extents |
| Indirect accesses refused | ICON/OMEM gathers need replay | pass `replayed_blocks` from the connectivity artifact |
| No cross-kernel cache reuse | L2/L3 reuse is over-charged | add a per-array reuse window from consecutive kernels |
| MPI formulas are algorithmic hypotheses | wrong for a different installed algorithm | record the measured algorithm and refit |
| No congestion/noise | shared-fabric regimes are optimistic | keep the latency/guard terms and report the regime |
| Placement is static (`relayout.softhier.placement_for`), not costed | SoftHier channel conflicts need the map | run the stride/channel sweep from the plan |

The intended use is not a replacement for measurement. It is the attribution layer:
every paper number is `measured`; the ledger explains which term moved and gives the
model comparison (`docs/cost_models.md`, section 4) its inputs.
