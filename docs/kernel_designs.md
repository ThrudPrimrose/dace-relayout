<!-- Copyright 2026 ETH Zurich and the relayout authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Kernel designs: the implemented layout experiments

**Status:** 10 December 2026. Every module named here is implemented in NumPy
(row-major) with an oracle, `make_inputs` and, where an SDFG exists, `run_closure`.
The SDFG programs are dace-numpy; the oracles are plain NumPy.

Module status: **swept** = a candidate family is exercised by the DaCe layout sweep
(k01-k18, e1, e6, atax, bicg, icon_one_loop, icon_zekinh); **candidate** = the lever is
defined and a family is expressible, but it is not yet in `tests/layout_candidates.py`
(k19, k20, k22, e7, e8, icon_halo_stencil); **analysis-only** = a NumPy/SDFG analysis
kernel with no transparent layout program to sweep (k21, k23, k24, k25, k26, e9).
Performance claims in this document are hypotheses; the measured smoke numbers are in
[smoke_experiments.md](smoke_experiments.md).

The row-major/Fortran rule is a convention check, not a Fortran compile: a Fortran caller
declares the same logical indices with reversed extents and column-major storage (numpy
`A[M, N]` is Fortran `A(N, M)`).

## 1. Inventory

Legend: **Prim** = layout primitives exercised (P permute, B block, Z zip/unzip,
S shuffle, Pd pad, D distribute); **HB** = HPCAgent-Bench manifest name.

| Module | Computes | Layout lever | Prim | HB |
| --- | --- | --- | --- | --- |
| `k01_stream_triad` | `a = b + Q c` | read-operand tiles | B | `stream_triad` |
| `e1_matrix_add` | `C = A + B` | row vs column panels | P B | `matrix_add` |
| `k02_transpose_blocked` | blocked transpose | tile shape | P B | `transpose_blocked` |
| `k15_colstore` | `out[c] = sum_i T[i,c]` | row vs column store | P | `column_sum` |
| `k03_complex_conjugate_zip` | `(re, im) -> (s re, -s im)` | AoS/SoA/AoSoA | Z B | `complex_conjugate_zip` |
| `k09_particle_field_affinity` | 8-field drift/kick/decay | SoA/AoS/AoSoA-V | Z B | `particle_field_affinity` |
| `k13_conv1x1_channel_layouts` | 1x1 conv | NCHW/NHWC/nChw16c | P B | (`pwconv2d`) |
| `k04_mvt`, `atax`, `bicg` | two-nest reductions | one order for both nests | P | `mvt`, `atax`, `bicg` |
| `k12_dlt_stencil` | 1D stencil | dimension-lifted transposition | P | `dlt_stencil` |
| `k11_thomas` | batched tridiagonal solve | interleaved vs system-major | P | `thomas_solve` |
| `k16_nbody_force` | all-pairs force | AoS/SoA + tiling | Z B | `nbody` |
| `k17_knn_bruteforce` | 1-NN argmin | point-major vs coord-major | P | `knn_bruteforce` |
| `k14_eytzinger_search` | BFS-heap search | value permutation | S | `eytzinger_search` |
| `k07_icon_stencil` | vertical+horizontal stencil | vertical-first vs horizontal-first | P | `icon_stencil` |
| `icon_one_loop` | ICON vertical stencil | vertical-first | P | `icon_one_loop` |
| `k05_spmv` | ELL SpMV | SELL slab, pad, tiles | P B Pd | `spmv` |
| `k06_gather_accumulate_scatter` | QE scatter | XOR/cyclic renumber | S | `gather_accumulate_scatter` |
| `k08_mesh_scatter` | OP2 edge residual | AoS/SoA table, mesh reorder | P B Pd S | `mesh_scatter` |
| `e6_indirect_stencil` | ICON E6 edge tendency | `[N,NL]`/`[NL,N]`, `[NE,2]`/`[2,NE]` | P | `indirect_stencil` |
| `icon_zekinh` | double-indirect interpolation | gathered block order + table order | P | `icon_zekinh_interpolation` |
| `icon_halo_stencil` | three-entity ICON control | owned/halo + indirect tables | P | `icon_halo_stencil` |
| `k10_omen_windowed_contraction` | `G=HX`, window `Sigma` | batch-axis order of `G` | P | `omen_windowed_contraction` |
| `k18_scattering_self_energies` | OMEN SSE + gather | batch order through indirection | P | `scattering_self_energies` |
| `omen_sse/sse` | OMEN SSE 8-deep nest | local batch order | P | `scattering_self_energies` |
| `omen_sse/sse_mpi` | energy→momentum redistribution + SSE | global repartition | D | `omen_distributed` |
| `k19_omen_batched_gemm` | `out[b]=Gb[b]@Hb[b]` | strided vs transposed batch | P | `omen_batched_gemm` |
| `k20_omen_window` | `Sigma[a,eo]+=G@D` window | `(NA,NE)` vs `(NE,NA)` | P | `omen_window` |
| `k21_omen_redistribute` | pack→Alltoall→unpack | pack contiguity vs unpack stride | D | `omen_redistribute` |
| `k22_halo4d_ddt` | 4D 8-neighbour stencil + x-face | face order, 128 B alignment | P | `halo4d_ddt` |
| `k23_fft3d_reshape` | 3D FFT + slab repack | slab vs pencil, local pack | P | `fft3d_reshape` |
| `k24_pic_sort_migrate` | PIC deposit + sort/migrate | particle sort, AoS/SoA | S | `pic_sort_migrate` |
| `k25_sparse_tc_dist_spmm` | BCSR 16x8 SpMM | TC tile + row permute | B S | `sparse_tc_dist_spmm` |
| `k26_moe_permute_a2a` | expert bucketing dispatch | token permute + Alltoallv | S | `moe_permute_a2a` |
| `e7_ecrad_subblock` | `flux=trans*src` | `(ng,nlev,nproma_sub)` subblocks | P | `ecrad_subblock` |
| `e8_tracer_advection` | C-grid tracer transport | `[N,NL]`/`[NL,N]`, edge AoS/SoA | P | `tracer_advection` |
| `e9_evp_subcycle` | sea-ice EVP subcycles | column vs indirect neighbour | P | `evp_subcycle` |

`k13` is the NCHW/NHWC/nChw16c witness in relayout; HPCAgent-Bench deliberately
carries the same mathematics once, as `machine_learning/pwconv2d` (removal
`d6ce5080`), so there is no second manifest.

## 2. New kernel designs (k19-k26, e7-e9)

### k19 `omen_batched_gemm`
- **Computes:** `out[b,i,j] = sum_k Gb[b,i,k] Hb[b,k,j]`, complex128, `Norb` small.
- **Layout lever:** batch orientation: strided batch vs a localized transpose to a
  contiguous batch feeding batched cuBLAS/SBSMM. Isolates the SC19 local transpose.
- **Shapes:** numpy `Gb[B,Norb,Norb]`; Fortran `Gb(Norb,Norb,B)` column-major.
- **SDFG:** one 3-D map (`b,i,j`) with an inner `k` reduction; no WCR.
- **HB:** `scientific_computing/dense_linear_algebra/omen_batched_gemm`.

### k20 `omen_window`
- **Computes:** `Sigma[a,eo,i,j] += sum_w G[a,eo+W-1-w,i,k] D[w,k,j]`.
- **Layout lever:** `(NA,NE,M,M)` keeps an atom's energy window contiguous;
  `(NE,NA,M,M)` makes it large-stride. Isolates the cross-phase Permute.
- **Shapes:** numpy `G[NA,NE,M,M]`; Fortran `G(M,M,NE,NA)` column-major.
- **SDFG:** one 6-D map (`a,eo,i,j,w,k`) with `+=` WCR.
- **HB:** `scientific_computing/dense_linear_algebra/omen_window`.

### k21 `omen_redistribute`
- **Computes:** `send[d,kl,el,a]=Gl[d*Nkzl+kl,el,a]`; exchange; `Gk[kl,s*NEl+el,a]=recv[s,kl,el,a]`.
- **Layout lever:** pack contiguity against unpack stride at equal wire bytes.
- **Shapes:** numpy `Gl[P*Nkzl,NEl,NA]`; Fortran `Gl(NA,NEl,P*Nkzl)` column-major;
  `sse_mpi.f90` makes `k` fastest, so there the pack is strided and the unpack
  contiguous — the exact mirror.
- **SDFG/program:** two dace programs (`redist_pack`, `redist_unpack`); the
  Alltoall is outside the program (numpy `alltoall_emulate` for P ranks). Both packs
  are contiguous block copies (the peer-chunk axis is the slowest); the C unpack writes
  `P x Nkzl` blocks while the Fortran unpack writes one contiguous block per peer. The
  lever is the unpack block granularity, not a transpose.
- **HB:** `omen_redistribute` (single-rank exchange is the identity).

### k22 `halo4d_ddt`
- **Computes:** `out = psi + 0.125 * sum(8 periodic neighbours)` on `[NX,NY,NZ,NT]`.
- **Layout lever:** face-dimension order and 128 B alignment for zero-copy RDMA;
  the local step is compute-bound; the face pack is the decision (MILC/QUDA
  reports survey it, without a single attributable percentage).
- **Shapes:** numpy `psi[NX,NY,NZ,NT]`; Fortran `psi(NT,NZ,NY,NX)` column-major.
- **SDFG:** one 4-D map with modular neighbour indices (no WCR).
- **HB:** `structured_grids/halo4d_ddt`.

### k23 `fft3d_reshape`
- **Computes:** `F = fftn(A)`; `out[p] = F[:,:,p*(NZ/P):(p+1)*(NZ/P)]`.
- **Layout lever:** slab vs pencil partition with the compulsory local pack before
  the Alltoall (cuFFT needs unit-stride local axes).
- **Shapes:** numpy `A[NX,NY,NZ]`; Fortran `A(NZ,NY,NX)` column-major.
- **HB:** `spectral_methods/fft3d_reshape` carries the slab repack (the transform is
  `fft_3d`); the relayout module carries the FFT + partition plans.

### k24 `pic_sort_migrate`
- **Computes:** `grid[pos[i]] += w[i]`; stable cell sort; two-rank split.
- **Layout lever:** particle sort makes same-cell deposits contiguous; AoS/SoA.
- **Shapes:** vectors; Fortran `pos(N)` matches elementwise.
- **HB:** `n_body_methods/pic_sort_migrate` (grid size equals particle count so the
  declarative index fill is always in range).

### k25 `sparse_tc_dist_spmm`
- **Computes:** `C = A X` with `A` as dense 16x8 blocks.
- **Layout lever:** MMA-shaped blocks + row permutation (Jaccard/LSH) cuts stored
  zeros; 1D/2D non-zero-balanced partition. No tensor-core instruction is executed:
  the block format is the object of study.
- **Shapes:** numpy `X[Cols,Feat]`; Fortran `X(Feat,Cols)` column-major.
- **HB:** `sparse_linear_algebra/sparse_tc_dist_spmm` (banded block pattern,
  initializer-built block pointers).

### k26 `moe_permute_a2a`
- **Computes:** counts, prefix offsets, stable dispatch permutation by expert.
- **Layout lever:** token-routing permutation makes each peer's Alltoallv payload
  contiguous; capacity-factor padding wastes up to 50% of HBM/FLOPs/wire bytes
  (MegaBlocks).
- **Shapes:** `tok[T,H]`; Fortran `tok(T,H)` reversed extents.
- **HB:** `machine_learning/moe_permute_a2a` with a `*_torch.py` baseline.

### e7 `ecrad_subblock`
- **Computes:** `flux[jg,jk,c] = trans[jg,jk] src[jg,jk,c]`.
- **Layout lever:** keep `(ng,nlev,nproma_sub)` and parallelize wavelengths rather
  than transposing loops; subblocks bound the footprint.
- **Shapes:** numpy `src[Ng,Nlev,Ncol]`; Fortran `src(Ncol,Nlev,Ng)` reversed.
- **HB:** `structured_grids/ecrad_subblock`.

### e8 `tracer_advection`
- **Computes:** `out[c,k] = q[c,k] - 0.1 sum_m edge_vel[cell_edges[c,m],k] wcell[c,m] / area[c]`.
- **Layout lever:** level-contiguous vs horizontal-contiguous storage; edge
  connectivity AoS/SoA.
- **Shapes:** numpy `q[NC,NL]`; Fortran `q(NL,NC)` reversed.
- **HB:** `unstructured_grids/tracer_advection`.

### e9 `evp_subcycle`
- **Computes:** `Steps` iterations of wind relaxation plus neighbour-mean damping.
- **Layout lever:** column-contiguous thermodynamics against indirect dynamics.
- **Shapes:** vectors; `neigh[NC,Deg]`; Fortran `neigh(Deg,NC)` reversed.
- **HB:** `structured_grids/evp_subcycle`.

### `icon_halo_stencil`
- **Computes:** the three-entity ICON control stencil (cell centre, 3 neighbours,
  3 edges, 3 vertices) through explicit tables.
- **Layout lever:** owned/halo indexing and indirect tables; the distributed half is
  the plan's 1/2/4-rank packing experiment.
- **HB:** `unstructured_grids/icon_halo_stencil` (single-rank consuming stencil).

## 3. Row-major/Fortran shape convention

For every module the logical index tuple is unchanged. A Fortran declaration of the
same buffer reverses the extents and stores column-major:

| numpy (row-major) | Fortran (column-major) |
| --- | --- |
| `A[N, M]` | `A(M, N)` |
| `G[NA, NE, M, M]` | `G(M, M, NE, NA)` |
| `tok[T, H]` | `tok(H, T)` |
| `neigh[NC, Deg]` | `neigh(Deg, NC)` |

The round trip in `tests/test_layout_experiment_kernels.py` transposes a numpy array to
Fortran order and back; it checks the convention and cannot fail for a correct numpy
transpose. It is **not** evidence that a Fortran caller produces the same values. A real
Fortran check exists only where a `.f90` file is compiled (`omen_sse/sse.f90`,
`sse_mpi.f90`, `corpus/fortran/*.f90`); `sse_mpi.f90` documents the one non-obvious
consequence: with `k` fastest, pack and unpack swap which side is strided.

## 4. Verification

These are numerical/equivalence checks, not performance evidence:

- `python -m pytest -x tests/test_benchmarks_kernel_ports.py tests/test_benchmarks_kernel_sweep.py`:
  24 passed; every candidate of the 24 ported kernels compiles and reproduces the
  oracle (k02 and k13 sweep a representative subset by design).
- `run-framework -b all@layout-experiments -f numpy -p S`: 40 kernels, 80
  `validation: SUCCESS`, 0 failures. This validates a NumPy adapter against its own
  compiled reference; it does not exercise a layout choice.
- `tests/test_layout_experiment_kernels.py`: 11 independent-reference tests; the
  transpose round trips are 0.0 by construction, not a Fortran result.

## 5. Sources

- A. N. Ziogas et al., "A Data-Centric Approach to Extreme-Scale Ab Initio Dissipative
  Quantum Transport Simulations," SC19, doi:10.1145/3295500.3357156; T. Ben-Nun et al.,
  "Stateful Dataflow Multigraphs," SC19, doi:10.1145/3295500.3356173.
- N. Vetsch et al., "Ab-initio Quantum Transport with the GW Approximation...," SC25,
  doi:10.1145/3712285.3771784.
- A. Ayala et al., "heFFTe: Highly Efficient FFT for Exascale," SC20; NVIDIA cuFFTMp.
- M. A. Clark et al., QUDA; P. Boyle, Grid (Lattice QCD layouts).
- J.-L. Vay et al., WarpX, Parallel Computing 2021; E. Slattery et al., Cabana, JOSS 2022.
- NASA FUN3D GPU work, SC21 (AoS to SoA, RCM, warp aggregation).
- S. Okanovic et al., SMaT, SC24; DTC-SpMM, ASPLOS 2024.
- T. Gale et al., MegaBlocks, MLSys 2023; DeepEP (DeepSeek-V3), 2024.
- X. Lapillonne et al., GMD 19, 755-772, 2026; M. Klocke et al., SC25 (ICON on GH200).
- P. Korn, JCP 339, 2017; P. Korn et al., JAMES 2022 (ICON-O); R. Hogan and A. Bozzo,
  JAMES 2018 (ecRad); R. Hogan et al., JGR/JAS 2016/2019 (SPARTACUS).
