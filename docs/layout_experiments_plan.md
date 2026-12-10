<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Layout experiments plan: DOCX benchmarks to HPCAgent-Bench corpus

**Status:** draft v0, 9 December 2026. Archival inputs unchanged.
**Inputs:**

- `GPU_MPI Layout Models and Benchmarks.docx` -> markdown
  `/home/primrose/.cache/tmp/opencode/relayout_extract/gpu_mpi.md` (1093 lines),
  images `media_gpu/` (43 files).
- `Minimal Distributed Layout Cost Models.docx` -> markdown
  `/home/primrose/.cache/tmp/opencode/relayout_extract/minimal_dist.md` (1863 lines),
  images `media_min/` (208 files).
- Canonical scope: `docs/related_work.md`, `docs/research_plan.md`,
  `docs/initial_experiments.md`, `docs/layout.md`.

Claim discipline from `related_work.md` applies: DOCX numbers are hypotheses
(`analytical`), not `measured` evidence. No "first / no existing / non-hideable"
claims. One communicated ICON-like vertical slice first (research plan P0-P2);
K2-K7 and precision sweeps only after that gate passes.

## 1. DOCX benchmark extraction (K1-K7 + K8)

| ID | Name (lineage) | Local primitives | Distributed primitives |
| --- | --- | --- | --- |
| K1 | SemiStruct-Halo (ICON/LFRic) | unzip, permute klon-klev, shuffle SFC | halo 1st/2nd-ring MPI |
| K2 | Halo4D-DDT (QUDA/MILC/WRF) | unzip + block AoSoA-32, permute face dim, pad 128B | halo zero-copy GPUDirect RDMA |
| K3 | FFT3D-Reshape (heFFTe/cuFFTMp/AccFFT) | permute slab/pencil pack, pad SMEM/radix | partition slab-vs-pencil, redistribute Alltoall, local relayout |
| K4 | PIC-SortMigrate (WarpX/PIConGPU/Cabana/SPH) | unzip/block SoA/AoSoA-32, shuffle cell/SFC sort | partition SFC boxes, redistribute migration, halo guard cells |
| K5 | LocalTrans-BatchedGEMM (SC19 OMEN/QuaTrEx) | localized permute+block b x b | partition energy -> atom-slab+energy, redistribute, local relayout + library node |
| K6 | SparseTC-DistSpMM (SMaT/DTC-SpMM) | shuffle Jaccard/LSH row permute, block BCSR 16x8 | partition 1D/2D nonzero-balanced grid |
| K7 | MoE-PermuteA2A (DeepEP/MegaBlocks) | shuffle token routing permute, pad 16B/128B | partition expert placement, redistribute Alltoallv, local relayout |
| K8 | EdgeHBM-NoCMcast (SoftHier, optional) | partition, block | edge-HBM unicast vs hardware NoC multicast |

K1-K7 cover all five local ops (pad, permute, block, shuffle, zip/unzip) and all
four distributed ops (partition, halo, redistribute, localized relayout).

## 2. Relayout corpus vs HPCAgent-Bench (audit 9 Dec 2026)

HB root: `/home/primrose/Work/hpcagent-bench/hpcagent_bench/benchmarks/`.
HB has 741 yaml manifests. Existing tag: `hpcagent_bench/tags/relayout.txt`
(20 kernels, header explicitly excludes computations HB already carries).

| Relayout | HB match | yaml |
| --- | --- | --- |
| k01_stream_triad | `loop_level_reasoning/stream_triad/` | yes |
| e1_matrix_add | `scientific_computing/dense_linear_algebra/matrix_add/` | yes |
| k02_transpose_blocked | `.../dense_linear_algebra/transpose_blocked/` | yes |
| k03_complex_conjugate_zip | `loop_level_reasoning/complex_conjugate_zip/` | yes |
| k04_mvt | `.../dense_linear_algebra/mvt/` | yes |
| atax | `.../dense_linear_algebra/atax/` | yes |
| bicg | `.../dense_linear_algebra/bicg/` | yes |
| k12_dlt_stencil | `.../structured_grids/dlt_stencil/` | yes |
| k11_thomas | `loop_level_reasoning/thomas_solve/` | yes |
| k16_nbody_force | `.../n_body_methods/nbody/` | yes |
| k17_knn_bruteforce | `.../n_body_methods/knn_bruteforce/` | yes |
| k14_eytzinger_search | `loop_level_reasoning/eytzinger_search/` | yes |
| k07_icon_stencil | `.../structured_grids/icon_stencil/` | yes |
| icon_one_loop | `.../structured_grids/icon_one_loop/` | yes |
| k05_spmv | `.../sparse_linear_algebra/spmv/` | yes |
| k06_gather_accumulate_scatter | `.../dense_linear_algebra/gather_accumulate_scatter/` | yes |
| k08_mesh_scatter | `.../unstructured_grids/mesh_scatter/` | yes |
| icon_zekinh | `.../unstructured_grids/icon_zekinh_interpolation/` | yes |
| k10_omen_windowed_contraction | `.../dense_linear_algebra/omen_windowed_contraction/` | yes |
| k18_scattering_self_energies | `.../dense_linear_algebra/scattering_self_energies/` | yes |
| k15_colstore | `.../dense_linear_algebra/column_sum/` (provenance: k15) | yes |
| k09_particle_field_affinity | MISSING (nearest `particle_drift_kick`, warpx trio) | no |
| k13_conv1x1_channel_layouts | MISSING stub (`conv1x1_channel/` holds only `__pycache__`) | no |
| e6_indirect_stencil | MISSING (nearest `icon_velocity_tendencies`, `icon_edge_grad_w`) | no |
| icon_halo_stencil | MISSING (only `halo_broadcast`, `dist_conv2d_halo`) | no |
| omen_sse/ distributed | MISSING as unit (split across `scattering_self_energies`, `omen_windowed_contraction`, `quatrex_rgf`) | partial |

K1-K7 to HB: K1 compute-covered, K3 local-covered, K4/K5/K6 partial,
K7 mostly covered (routing/dispatch), K2 gap. All seven lack the distributed-MPI
dimension (halo/RDMA, Alltoall/v, migration, repartitioning).

## 3. User tag `layout-experiments`

Create `hpcagent_bench/tags/layout-experiments.txt` (user tag, one stem per line).
Selection rule: every kernel whose layout decision the paper can score, existing
plus to-be-added.Resolve with `python -m hpcagent_bench.tags resolve layout-experiments`.

Proposed v0 (existing HB stems only; missing appended after their manifests land):

```text
# Layout experiments: single-rank layout decisions with a distributed path.
# Existing HB stems:
atax
bicg
column_sum
complex_conjugate_zip
dlt_stencil
eytzinger_search
gather_accumulate_scatter
icon_one_loop
icon_stencil
icon_zekinh_interpolation
icon_velocity_tendencies
knn_bruteforce
mesh_scatter
matrix_add
mvt
nbody
omen_windowed_contraction
scattering_self_energies
spmv
stream_triad
thomas_solve
transpose_blocked
fft_3d
spmm
quatrex_rgf
# To append (section 4 manifests):
# particle_field_affinity
# conv1x1_channel
# indirect_stencil
# icon_halo_stencil
# halo4d_ddt
# pic_sort_migrate
# omen_distributed
# sparse_tc_dist_spmm
# moe_permute_a2a
```

Do not edit `relayout.txt` semantics (it lists only newly ported kernels).
The new tag is the paper's experiment list.

## 4. Corpus additions (each needs `<kernel>.py`, `<kernel>.yaml`, `<kernel>_numpy.py`, test)

Per `docs/extending/benchmark.md`: folder = track/dwarf/kernel, stem unique,
`args` declares every argument, `out: true` graded outputs, `level` 1-3,
`parameters` S/M/L/XL, initializer fallback only if declarative shapes fail.

1. `particle_field_affinity` (k09): 8-field SoA drift/kick/decay. New folder
   `scientific_computing/n_body_methods/particle_field_affinity/`.
2. `conv1x1_channel` (k13): HB deliberately removed this as duplicate of
   `machine_learning/pwconv2d` (`d6ce5080`); do NOT re-add `.py`/`.yaml`/test.
   Canonical home is `pwconv2d` (pointwise 1x1). Relayout keeps
   `corpus/k13_conv1x1_channel_layouts.py` as the NCHW/NHWC/nChw16c witness:
   `X[N,C,H,W]`, `Wt[K,C]`, `out[N,K,H,W]`; logical NCHW preserved, physical
   Fortran `X(C,H,W,N)` col-major mirrors numpy `X[N,C,H,W]` row-major.
   Restored HB numpy (from `d1c425afaa`) matches the relayout oracle to
   4.44e-16 with F-mirror roundtrip 0.0; HB M/L/XL `C=32` keeps `C%16==0`.
3. `indirect_stencil` (e6): edge velocity tendency with `cell_idx`/`vert_idx`
   `[NE,2]` AoS/SoA + `w`/`z_w_v` `[N,NL]`/`[NL,N]` orientation.
   Nearest HB pattern: `icon_velocity_tendencies`.
4. `icon_halo_stencil`: promote `relayout/corpus/icon_halo_stencil.py` control
   (owned/halo packing + indirect access) to `unstructured_grids/icon_halo_stencil/`
   with 1/2/4-rank correctness gates per research plan B5.
5. `omen_distributed` (K5 distributed half): `sse_mpi.py` energy->momentum
   Alltoall redistribution + atom-slab+energy partitioning. Keep
   `omen_windowed_contraction` (local transpose) separate; this kernel prices the
   global repartitioning amortization (Law 3).
6. K2 `halo4d_ddt`: 4D Wilson-Dirac spinor + face-halo pack/RDMA decision.
   No HB equivalent; new `structured_grids` kernel.
7. K3-dist `fft3d_reshape`: slab-vs-pencil + Alltoall + local repack on top of
   existing `fft_3d` (local). New kernel, do not modify `fft_3d`.
8. K4 `pic_sort_migrate`: cell/SFC sort + MPI migration over existing
   warpx push/gather/deposit pieces.
9. K6 `sparse_tc_dist_spmm`: BCSR 16x8 + Jaccard row permute + 1D/2D exchange
   over existing `spmm`.
10. K7 `moe_permute_a2a`: token permute + Alltoallv + grouped GEMM alignment
    over existing `dist_moe_*`.

Priority: items 1-5 (relayout corpus closure + OMEN distributed) before 6-10
(research plan: vertical slice first, no seven-kernel prerequisite).

## 5. SC19 OMEN optimization (grounded)

Primary sources: Ziogas et al. SC19, DOI `10.1145/3295500.3357156`,
preprint `https://arxiv.org/pdf/1912.10024`; SDFG method Ben-Nun et al. SC19,
DOI `10.1145/3295500.3356173`, `https://arxiv.org/html/1902.10345v3` Sec. 6.4;
QuaTrEx SC25, DOI `10.1145/3712285.3771784`,
preprint `https://arxiv.org/html/2508.19138v1`; Ozaki-II CRT
`https://arxiv.org/html/2504.08009v4`.

Physics: GF phase solves `E.S-H-SigmaR.GR=I`, `G<=GR.Sigma<.GA` per `(E,kz)`;
`D` per `(omega,qz)`; SSE computes `Sigma(E,kz) ~ sum G(E+-hw).D` and `Pi ~ G.G`.
Natural physics loop order is energy/momentum-outer, which stalls past 25% Summit
when parallelized that way.

SC19 fix, kept in `relayout/corpus/omen_sse/sse.py` (8-deep `k,E,q,w,i,j,a,b`
nest, `if E-w>=0`) and `sse_mpi.py` (pack contiguous `Gl[d*Nkzl+kl,...]`,
Alltoall, strided unpack into `Gk`):

- Two-phase distribution with one global transpose: GF/RGF phase holds all
  `(i,j)` atom entries for few energies `E`; SSE/FFT phase holds all energies
  for few `(i,j)` entries. Tensor-free communication-avoiding: never
  materializes the full `G x D` product tensor.
- Atom-slab + energy, not energy/momentum-only. `G[Nkz,NE,NA,Norb,Norb]`,
  `D[Nqz,Nw,NA,NB,N3D,N3D]`, `Sigma[Nkz,NE,NA,Norb,Norb]`; `G` on `E`, `Sigma`
  on `kz`, `dH/D/neighbors` replicated. RGF `O(NE.NB.NBS^3)` stays local.
- `examples/omen_quickstart.py`: node-local optimum is `G` atom-major
  `permute [i2,i0,i1,i3,i4]`, `dH` direction-innermost `[i0,i1,i3,i4,i2]`;
  `distribute G grid_dim=0 dim=1 block` (energies),
  `distribute Sigma dim=0 block` (momenta). `initial_experiments/omen_transpose.py`
  `phase2` makes each atom's energy window contiguous; `precomm` moves the
  transpose into pack so unpack writes contiguous strips (same bytes, layout only).
- Localized transpose to batched cuBLAS: SDFG Sec. 6.4 splits maps, builds
  transient 5D/6D arrays, reorganizes so thousands of `Norb x Norb` (~10-100)
  `@` + Hadamard + sum become one `cublasStridedBatched` GEMM, then a custom
  nested-SDFG SBSMM. Headlines (P100/V100, 4864-atom SSE): OMEN baseline
  `63.6 Tflop, 965.45 s, 1.3% peak` -> DaCe `31.8 Tflop useful, 29.93 s,
  20.4% peak` (32.26x over hand-tuned OMEN, 1021x over Python);
  SBSMM `6.73->4.03 ms` P100, `4.62->0.97 ms` V100 (to 4.76x).
- MPI collapse: full-Summit 10,240 atoms on 27,360 V100s, 56 Pflop/s with I/O
  (~28% peak), ~100x on 25% Summit. Per-SCBA-iteration traffic 12 PB -> 87 TB
  (~138x volume); 417x comm-time cut on Piz Daint (SPCL SC19 decks).
- HB mirrors: `omen_windowed_contraction` (`G[a,e]=H[a,e]@X[a,e]`,
  batch-axis order is the optimization), `scattering_self_energies`
  (`Norb=10` pinned), `quatrex_rgf` (RGF producer). `omen_distributed`
  (plan Sec. 4.5) is the missing global-repartitioning half.
- QuaTrEx SC25 successor: `G->P->W->Sigma` cycle, upper-triangular store
  (halves transpose volume), OBC memoization (>90% of 100s SCBA iters),
  nested-dissection distributed RGF to 84,480 atoms; NR-40 42,240 atoms
  1.146 Eflop/s FP64 on Frontier (85% Rmax), 343 Pflop/s on Alps, 82% weak scaling.
  Ozaki INT8/FP8 emulation (Ozaki-II, ~16 GEMMs for FP64 on GH200) is
  opportunity only for SSE/RGF batched GEMMs, not yet in QuaTrEx strict-FP64
  results; preserve `Xij=-Xji*` symmetrization if tried.

### 5.1 OMEN nice kernels to extract (minimal, layout-isolated)

Existing `k10` (windowed contraction, transient `G` order), `k18`
(+ neighbor gather), `corpus/omen_sse/{sse,sse_mpi}.py` stay. Add three small
siblings so each layout decision prices alone (each: numpy oracle,
`make_inputs`/`run_closure`, HB yaml S/M/L/XL):

1. `omen_batched_gemm`: one SSE inner step `dHG = G[e-w,neigh] @ dH[i]`
   over `(batch, Norb, Norb)` with `Norb in {8,10,32}`; candidates
   strided-batch vs localized-transposed contiguous batch (cuBLAS/SBSMM gate,
   Law 3 AI threshold). Isolates the 4.76x local transpose from global MPI.
2. `omen_window`: consumer-only `Sigma[a,eo] += G[a,eo+W-1-w] @ D[w]`
   (k10 without producer); candidates `(NA,NE)` vs `(NE,NA)` `G` order.
   Isolates cross-phase Permute from GEMM micro-kernel.
3. `omen_redistribute`: `sse_mpi.py` pack-Alltoall-unpack alone
   (`Gl[P*Nkzl,NEl,...]` -> `Gk[Nkzl,NE,...]`), no contractions; candidates
   k-outer (contiguous pack / strided unpack) vs transposed variants with
   equal wire bytes. Isolates the 12PB->87TB global repartitioning
   amortization (Law 3 iteration break-even) from compute.

## 6. Other production layout optimizations (measured)

| System | Baseline -> optimized | Mechanism | Speedup + HW |
| --- | --- | --- | --- |
| ICON `(nproma,nlev,nblocks)` | small nproma + nblocks -> nproma~20k whole domain, nblocks=1, collapse(nproma x nlev) unit-stride VECTOR | horizontal coalescing, 256B align, ecRad subblocking | 4.2x dycore+physics 8xA100 vs 8x Milan (GMD 2026); 16x 64xA100 vs P100 |
| LFRic/GungHo | k-first `a(k,i)` -> i-first `a(i,k)` whole-column + `48x1` tiling | unit-stride SIMD, LLC reuse | 1.27x microphysics, Xeon Gold 6148 |
| QUDA 4D even-odd + AoSoA | lexicographic + host map -> red-black `cb2`, SoA, 12-real reconstruct | halves working set, coalesced HBM, NVSHMEM/GDR overlap | >4 TFLOPS 32 GPUs IB; 1.11 TFLOPS V100 Wilson-Dslash FP32 |
| Grid | AoS `Spinor[4][3]` -> `Spinor[4][3][N]` SIMT + virtual-node overdecompose | 1x128B transaction vs strided | 90% of QUDA 1xVolta; 47% on A64FX RRII vs RIRI |
| heFFTe | strided pencils + Alltoallv -> slab-vs-pencil phase diagram + local pack, `a2a/a2av/p2p`, overlap | contiguous 32B/128B, fewer/larger messages | 2x SWFFT/FFTMPI, 6144xV100 Summit 1024^3; 5.6x OpenMPI 64-node H100 |
| WarpX/AMReX PIC | unsorted AoS -> periodic counting-sort by cell + SoA + fused gather-push | L1/L2 reuse, fewer atomics | to 8x sorted vs unsorted V100; 30x GPU vs CPU Summit |
| FUN3D | AoS + atomics -> RCM reorder + sorted edges + warp-agg (1 atomic/warp) | coalesced 32B/L2, tight-banded Jacobian | lstgs 6.01x MI100, 2.94x A100, 2.20x V100 (SC21) |
| SMaT (SC24) | CSR -> BCSR 16x8 FP16 M16N8K16 + Jaccard row permute | TC-shape dense MMA, 128B align, 13->7 blocks | to 125x cuSPARSE A100, ~2.6-7.7x geomean; faster than cuBLAS at >=78-96% sparsity |
| DTC-SpMM | CSR -> ME-TCF + reorder + double-buffer | TC-align + latency hiding | 2.16x cuSPARSE RTX4090 geomean; 1.91x GNN end-to-end |
| MegaBlocks | dense `[E,C,H]` padded + capacity drop -> argsort permute + BCSR-COO grouped GEMM dropless | no pad/drop FLOPs/HBM, 1 RDMA msg/peer | 1.40x Tutel, 2.40x Megatron-LM A100 |
| DeepEP | NCCL alltoall FP32 -> fused permute+alltoall FP8/BF16 + NVLink->RDMA forwarding | halves bytes, topology overlap | 153/158 GB/s NVLink, 43-58 GB/s RDMA H800; 4.6x latency cut NVLink-P2P |
| Triton/XLA | row-major + converts in loop -> propagated blocked + linear-layout + TMA descriptor | 32B coalescing, no shared round-trips | 40% kernels PR5219; to 5x anchor fix; 9x Stable-Diffusion fusion fix |
| DISTAL/SpDISTAL/Chapel | fixed block-cyclic -> Machine(Grid) + format + schedule; CSR-row -> level-format + nonzero partition | owner-computes, systolic vs broadcast, balance | 1.25x ScaLAPACK/CTF 256-node MM, 0.95x COSMA; 10-100x vs CTF sparse |
| DaCe SDFG | naive maps + copies -> fusion/tiling/LocalStorage/Persistent/Streaming + explicit memlets | 1 kernel, register/shared/L2 tiling, no transients | SSE 32.26x OMEN; SBSMM 4.76x cuBLAS; Jacobi persistent 23.1x cuNumeric |

All numbers measured (see worker logs for primary-source URLs); use as
candidate mechanisms for K1-K7, not as relayout speedups.

## 7. Related work (scoped by `docs/related_work.md`)

Mandatory prior art stays as `related_work.md` frames it: TCE
layout-distribution pairs (Lu LCPC04/JPDC12) for the representation claim;
DISTAL/SpDISTAL for separation of placement/format/schedule; PartIR for
propagation-vs-scoring split (not "no performance estimates"); CuTe/LEGO/ALT
for hierarchical index maps; DDTBench + runtime-compiled datatypes for
generated packing (not "fixed-layout wire only"); LogGP/Postal/Max-Rate/
Ridgeline/Roofline as different questions. No universal-negative or
"non-hideable" claims; capability comparison only (what each system can
represent, lower, and generate communication for). DOCX Trainium/AWS-2608 and
blog/slide citations remain discovery aids until primary-source pass per
R12. Citation ledger lives in `related_work.md`; do not fork it here.

## 8. SoftHier HBM-channel mapping + microbenchmarks (via Alloy)

Backend lives in Alloy, not upstream DaCe: `alloy/targets/softhier/lower/`
(`docs/softhiergen.md`, status 2026-11-19). Importing
`alloy.targets.softhier.lower` registers `SoftHier_TCDM` / `SoftHier_HBM` /
`SoftHier_Device`, `SoftHierCodeGen` (`softhier` target), and expansions for
copy/tile/sync/collectives. Entry points: `passes.lower(sdfg, tile=256)`,
`program.generate(sdfg)` (lowers in place, returns C++ unit),
`program.write_folder(folder, sdfg, kernels, inputs)` (kernels.cpp, main.c
with `.hbm` preload data, arch.py, runtime, build_run.sh for GVSoC),
`program.read_results(folder)` (arrays + `DSH-CYCLES`). Verified:
`alloy/.venv` imports `alloy.targets.softhier.lower` clean.

Config (v1, `lower/arch.py:V1`, 2x2 mesh in checked rows): 2-4 clusters in tests,
each N Snitch cores + TCDM (`cluster_tcdm_size` 1 MiB), iDMA, RedMulE, Spatz on
core 0; side HBM at `0xC0000000`, `NODE_SPACE = hbm_node_addr_space` (64 MiB),
`hbm_chan_placement = (2,0,0,2)` -> west0 `0xC0000000`, west1 `0xC4000000`,
south0 `0xD8000000`, south1 `0xDC000000` (`arch.node_bases()` order west,
north, east, south). `gate/hbm_probe.py` (ault 920009): all four nodes preload
from own ELF section/segment, every cluster DMAs every node, 4 KiB read
99-122 cycles. Unplaced arrays go to `.hbm` (west0); `write_folder` refuses use
past west capacity. Placed array (`dace.placement.Placement(nodes,
SymbolicLambda)`, `lower/hbm.py`): node k share `__dsh_<name>_node<k>` in
`.hbm` (k=0) or `.dsh_hbm<k>` at node base, 64B-aligned, `node_of(idx)` /
`offset_of(idx)`, `meta.json` keeps `node*share+offset` for gather-back.
`gate/programs.py:placed()` + `placement_cases()` are the usage pattern:
block-cyclic `(4, lambda i: (i//512)%4)`, 2D `(4, lambda i,j: ...)`.

Relayout use (no DaCe fork, no Alloy pin edit in this repo): relayout keeps its
`IndexMap`/layout algebra; Alloy is an optional checkout dependency (same
pattern as `dace-fortran`: git group, never PyPI name-squat). Concrete steps:
1. relayout `lower_with_layout` emits local `IndexMap` + ownership; a thin
`relayout-to-softhier` mapper turns the map into `placement.Placement`
(block-cyclic/page-cyclic `node_of`/`offset_of`) and sets
`sdfg.arrays[name].placement`, globals to `SoftHier_HBM`.
2. Reuse `alloy.targets.softhier.lower` passes + `generate`/`write_folder` for
GVSoC runs; relayout contributes layout candidates, Alloy contributes
HBM-channel placement + codegen. 3. HBM-channel influence experiments run
through placed shares: vary `node_of` (channel interleave), base alignment,
tile-to-channel assignment; measure with `hbm_probe` + `placement_cases`
harness on Ault (allowed submit target). Reverse-engineering as before:
stride sweep, k-tile channel-conflict, burst-align sweep, GVSoC/DRAMSys5
counters, FlooNoC `alpha+(n+c-1).beta` fit.

Microbenchmarks (bare-metal C, `-O3`, 1 GHz, >=25 reps; cycles, bytes,
cycles/byte, GB/s, BW util, row-hit + per-channel occupancy, NoC hops/beats):

1. `hb_stride_sweep`; 2. `hb_burst_align`; 3. `hb_channel_conflict`;
4. `tile_unicast_vs_multicast` (64x64 FP16 8 KiB to 8-tile row: 8x unicast vs
   1 read + store-forward vs HW multicast; HBM bytes 8x vs 1x);
5. `qkt_softmax_slice` (Br/Gy x Bc/Gx QK^T + rowmax, G=4,8,16,32, S=512/4096,
   D=128; RedMulE util, over-flattening); 6. `contig_vs_strided_dma` (64x256
   FP16 32 KiB 1D vs iDMA 2D 128B rows vs per-row loop);
7. `summa_collective_gemm` (2x2 SUMMA row/col multicast vs unicast; TFLOPS,
   overlap %). Fail lens: HBM util >60% with RedMulE <50% = memory-bound
   mapping, re-place preload or shrink group scale.

MPI stays the paper's primary regime; SoftHier is the cacheless-DMA second
regime (K8 optional).

## 9. Verification (9 December 2026)

Full pass over the corpus and the `layout-experiments` tag:

- Three OMEN isolates landed in HPCAgent-Bench with manifests, NumPy references,
  provenance and reference tests: `omen_batched_gemm`, `omen_window`,
  `omen_redistribute` (folders under `scientific_computing/dense_linear_algebra/`).
  Each `test_*_reference.py` passes (3 cases each) and each validates in the harness.
- Fifteen layout kernels with no prior HPCAgent-Bench counterpart landed the same
  way: `halo4d_ddt` (K2), `fft3d_reshape` (K3 slab repack + `fft_3d` transform),
  `pic_sort_migrate` (K4), `sparse_tc_dist_spmm` (K6 BCSR 16x8),
  `moe_permute_a2a` (K7), `ecrad_subblock`, `tracer_advection`, `evp_subcycle`
  (ICON ecRad/ocean/ice), the three OMEN isolates above, and the four relayout
  corpus closers: `particle_field_affinity` (k09), `indirect_stencil` (e6),
  `icon_halo_stencil`, `omen_distributed` (full SSE single-rank pack/unpack).
  `moe_permute_a2a` also ships its `*_torch.py` baseline and a
  `kernelbench_map.yaml` entry, since the ML track requires one.
- HPCAgent-Bench manifest load: 40/40 tag kernels (`BenchSpec.load` +
  `expand_layouts`); every one carries `provenance:` and every relayout-derived
  one a `REFERENCES.md`.
- HPCAgent-Bench NumPy run (`run-framework -f numpy -p S`) validates each kernel
  against the compiled reference: 40 kernels tested, 80 `validation: SUCCESS`
  (initial and later-call), 0 failures. One real defect found and fixed:
  `knn_bruteforce.yaml` put its compile-time `D` under `init.constants`, which the
  declarative shape namespace does not read; moved to `config: {D: {value: 3}}`
  (same form as `omen_windowed_contraction`'s `M`/`W`).
- Metadata tests: `test_kernel_discovery.py` 659 passed,
  `test_levels.py` 746 passed, `test_display_names.py` 14 passed.
- Relayout independent-reference checks: `tests/test_layout_experiment_kernels.py`
  11 passed (k19-k26, e7-e9, each against a second naive loop plus a
  Fortran-mirror round trip); pre-existing k05/k08/icon_one_loop/icon_zekinh/
  k11/k16/k18 also checked against explicit loops (max diff <= 5.6e-17).
- Relayout oracle vs HPCAgent-Bench NumPy reference: 20 kernels
  (column_sum, matrix_add, transpose, mvt, atax, bicg, gather-accumulate,
  stream_triad, complex-conjugate, dlt, icon_stencil, eytzinger, knn,
  omen_window, and siblings) agree to <= 4.4e-16.
- DaCe layout sweep, end to end:
  `tests/test_benchmarks_kernel_ports.py` + `tests/test_benchmarks_kernel_sweep.py`
  with `MPI4PY_RC_INITIALIZE=0` -> **24 passed in 576.69 s**. Every candidate of
  every ported kernel (k01-k18, e1, e6, atax, bicg, icon_one_loop, icon_zekinh,
  k04, k11, k12, k15) compiles, runs, and reproduces its NumPy oracle; the sweep
  also names a correct best candidate for each.
- `hpcagent_bench/tags/layout-experiments.txt` resolves 40 stems.
- Environment note: `mpi4py` bootstraps MPI on import and wedges here (UCX
  inotify failure); run DaCe sweeps with `MPI4PY_RC_INITIALIZE=0`.

## 10. Execution queue (research plan P0-P8)

1. Land tag file with existing stems; CI `tags resolve layout-experiments`.
2. Restore `conv1x1_channel` sources; add `particle_field_affinity`,
   `indirect_stencil`, `icon_halo_stencil` manifests + refs + tests.
3. Add `omen_distributed` + K2-K7 manifests only after B1-B5 + C0-C2 gates pass.
4. Measurement protocol per `initial_experiments.md`: interleaved pairs,
   slowest-rank elapsed, medians + bootstrap CI, pack/unpack/wait/compute split,
   transport baseline, derived-datatype baseline, A/A control.
5. Model selection per work package D: held-out sizes/connectivity/ranks/HW,
   regret + direction accuracy, never synthetic-only ranking.
6. SC27 gates 3 Mar 2027: correct lowering, communicated checked slice, fair
   baselines, raw+metadata, scoped claims. GPU + model only if gates pass.
