Corpus & Layout Witness Kernels
===============================

``corpus/`` holds small programs that react to layouts. A checkout imports it as ``relayout.corpus``. The wheel
leaves it out. Most modules give a DaCe program, a NumPy ``oracle``, ``make_inputs`` and ``run_closure``. The
tests try the layouts in ``tests/layout_candidates.py``.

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

NumPy and Fortran Shapes
------------------------

A Fortran declaration reverses the extents of the NumPy one. NumPy ``A[N, M]`` is Fortran ``A(M, N)``, and the
logical indices stay the same. The tests compile ``omen_sse/sse.f90`` and ``sse_mpi.f90`` when the ``fortran``
group and LLVM flang are installed. CI does not. No test reads ``corpus/fortran/*.f90``.

ICON-Inspired Halo Stencil
--------------------------

``icon_halo_stencil`` (driver ``examples/icon_halo_stencil.py``) is a synthetic periodic stencil over cells,
edges and vertices. It imitates the halo exchange of ICON. It is not an ICON equation. The driver exchanges halos
with nonblocking MPI. It checks horizontal, vertical and padded layouts against a single-rank reference.
