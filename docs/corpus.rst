Corpus & Layout Witness Kernels
===============================

``corpus/`` (importable as ``relayout.corpus`` in a checkout) contains NumPy and DaCe SDFG layout witness
kernels, each providing an oracle and ``make_inputs`` (plus ``run_closure`` where an SDFG exists). Candidate
layout families swept in tests live in ``tests/layout_candidates.py``.

Kernel Inventory
----------------

Primitives: **P** permute, **B** block, **Z** zip/unzip, **S** shuffle, **Pd** pad, **D** distribute.

.. list-table::
   :header-rows: 1
   :widths: 26 28 32 14

   * - Module
     - Computation
     - Layout lever
     - Primitives
   * - ``k01_stream_triad``, ``e1_matrix_add``
     - Stream triad / matrix add
     - Operand tiling, row vs. column panels
     - P, B
   * - ``k02_transpose_blocked``, ``k15_colstore``
     - Blocked transpose / column sum
     - Tile shape, row vs. column store
     - P, B
   * - ``k03_complex_conjugate_zip``, ``k09_particle_field_affinity``, ``k16_nbody_force``
     - Complex ops / particle fields / N-body
     - SoA / AoS / AoSoA struct layouts
     - Z, B
   * - ``k13_conv1x1_channel_layouts``
     - 1x1 convolution
     - NCHW / NHWC / nChw16c
     - P, B
   * - ``k04_mvt``, ``atax``, ``bicg``
     - Two-nest matrix-vector reductions
     - Shared order across conflicting nests
     - P
   * - ``k11_thomas``, ``k12_dlt_stencil``, ``k17_knn_bruteforce``
     - Batched tridiagonal / DLT stencil / 1-NN
     - Interleaved vs. system/point-major order
     - P
   * - ``k14_eytzinger_search``, ``k06_gather_accumulate_scatter``
     - Eytzinger BFS / scatter-accumulate
     - Value permutation, XOR/cyclic renumbering
     - S
   * - ``k05_spmv``, ``k08_mesh_scatter``
     - ELL SpMV / OP2 edge residual
     - SELL slab padding, AoS/SoA, mesh reorder
     - P, B, Pd, S
   * - ``k07_icon_stencil``, ``icon_one_loop``, ``e6_indirect_stencil``, ``icon_zekinh``, ``icon_halo_stencil``
     - ICON-inspired vertical & indirect stencils
     - Vertical- vs. horizontal-first, owned/halo tables
     - P
   * - ``k10_omen_windowed_contraction``, ``k18_scattering_self_energies``, ``omen_sse/*``, ``k19``–``k21``
     - OMEN SSE, batched GEMM, energy/momentum redistribution
     - Batch/atom-energy orientation, pack vs. unpack stride
     - P, D
   * - ``k22_halo4d_ddt``, ``k23_fft3d_reshape``
     - 4D stencil halo / 3D FFT slab repack
     - Face ordering, slab vs. pencil repack
     - P
   * - ``k24_pic_sort_migrate``, ``k25_sparse_tc_dist_spmm``, ``k26_moe_permute_a2a``
     - PIC deposit / BCSR SpMM / MoE token routing
     - Cell/row/token permutation and blocking
     - B, S
   * - ``e7_ecrad_subblock``, ``e8_tracer_advection``, ``e9_evp_subcycle``
     - Radiation subblocks / C-grid advection / sea-ice EVP
     - Subblock ordering, column vs. indirect order
     - P

NumPy / Fortran Shape Convention
--------------------------------

Logical index tuples remain identical between NumPy (row-major) and Fortran (column-major) declarations with
reversed extents (e.g., NumPy ``A[N, M]`` corresponds to Fortran ``A(M, N)``). The tests compile
``omen_sse/sse.f90`` and ``sse_mpi.f90`` where the ``fortran`` group and an LLVM flang are installed (not in CI).
No test reads ``corpus/fortran/*.f90``.

ICON-Inspired Halo Stencil Control
----------------------------------

``icon_halo_stencil`` (driver ``examples/icon_halo_stencil.py``) is a deterministic, synthetic three-entity
(cell, edge, vertex) periodic halo stencil inspired by ICON's cell-neighbor connectivity and halo synchronization
patterns. It builds explicit reciprocal peer maps, deduplicates remote sources, exchanges nonblocking MPI
messages, and validates horizontal, vertical, and padded-horizontal ``IndexMap`` layouts against single-rank
references with bitwise SDFG verification (FP contraction disabled) and poisoned padding checks.
