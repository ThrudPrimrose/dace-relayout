# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The relayout corpus: the input programs layout transformations are tested and benchmarked on, shipped as
:mod:`relayout.corpus`. Each module holds a dace-numpy program, its numpy ``oracle``, ``make_inputs`` and a
``run_closure`` binding fresh outputs; :mod:`omen_sse` is the OMEN SSE kernel (Python, Fortran, MPI), and
``fortran/`` holds Fortran inputs. A module imports relayout only for the shared ``bind_run``
sweep helper; the layouts tried on it live with the tests (``tests/layout_candidates.py``).

:data:`ORDER` runs from simple to complicated: dense elementwise, then transposes and AoS/SoA, then
reductions where the layout is global across nests, then indirection, then the OMEN cross-phase kernels.
"""

from collections.abc import Callable, Mapping

import dace
import numpy as np
import numpy.typing as npt

ORDER = (
    "k01_stream_triad",  # Block on read operands; bandwidth instrument, no layout win expected
    "e1_matrix_add",  # Permute + Block on one operand; SC26 running example
    "k02_transpose_blocked",  # Block/Permute; GPU shared-memory transpose, swizzle candidate
    "k15_colstore",  # row vs column store
    "k03_complex_conjugate_zip",  # Zip: AoS / SoA / AoSoA of complex
    "k09_particle_field_affinity",  # Zip/Block AoSoA of particle fields
    "k13_conv1x1_channel_layouts",  # NCHW / NHWC / nChw16c
    "k04_mvt",  # one Permute must serve two nests
    "atax",  # same, PolyBench
    "bicg",  # same, PolyBench
    "k12_dlt_stencil",  # dimension-lifted transposition of a 1D stencil
    "k11_thomas",  # batched tridiagonal, interleaved vs system-major
    "k16_nbody_force",  # layout + tiling over O(N^2)
    "k17_knn_bruteforce",  # layout + tiling over an argmin reduction
    "k14_eytzinger_search",  # Shuffle (value permutation)
    "k07_icon_stencil",  # vertical-first vs horizontal-first
    "icon_one_loop",  # ICON vertical stencil, multi-output
    "k05_spmv",  # ELL gather: Pad + Block + Permute
    "k06_gather_accumulate_scatter",  # Shuffle through gather/scatter (QE addusxx_g)
    "k08_mesh_scatter",  # Pad / Permute / Shuffle through indirection (OP2 res_calc)
    "e6_indirect_stencil",  # ICON connectivity gather
    "icon_zekinh",  # double indirection
    "k10_omen_windowed_contraction",  # OMEN SSE window, cross-phase Permute
    "k18_scattering_self_energies",  # k10 with the neighbor indirection (npbench sselfeng)
    "k19_omen_batched_gemm",  # OMEN SSE inner step, strided-batch versus transposed batch
    "k20_omen_window",  # OMEN consumer-only window, (NA, NE) versus (NE, NA)
    "k21_omen_redistribute",  # OMEN pack-Alltoall-unpack, equal wire bytes
    "k22_halo4d_ddt",  # 4D stencil plus x-face halo packing (K2)
    "k23_fft3d_reshape",  # slab versus pencil redistribution (K3-dist)
    "k24_pic_sort_migrate",  # cell sort plus migration (K4)
    "k25_sparse_tc_dist_spmm",  # BCSR 16x8 plus row permute (K6)
    "k26_moe_permute_a2a",  # token routing permute plus Alltoallv (K7)
    "e7_ecrad_subblock",  # ecRad (ng, nlev, nproma_sub) subblocks
    "e8_tracer_advection",  # triangular C-grid tracer advection
    "e9_evp_subcycle",  # EVP sea-ice subcycling mini-app
)


type Arrays = Mapping[str, npt.NDArray[np.generic]]


def bind_run(
    inputs: Arrays,
    makers: Mapping[str, Callable[[], npt.NDArray[np.generic]]],
    symbols: Mapping[str, int],
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[np.generic]]]:
    """Copy inputs, build fresh outputs, call the SDFG, return the outputs."""

    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[np.generic]]:
        args: dict[str, object] = {name: value.copy() for name, value in inputs.items() if name not in makers}
        made = {name: make() for name, make in makers.items()}
        args.update(made)
        args.update(symbols)
        sdfg(**args)
        return made

    return run
