# Copyright 2026 ETH Zurich and the relayout authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Python passes rewrite a numpy / mpi4py function to run on laid-out arrays. Each has an SDFG counterpart in
:mod:`relayout.passes.sdfg`.

- :mod:`.prepare`: the form the passes read, with hand-tiled loops untiled.
- :mod:`.relayout_array`: one array laid out by an index map.
- :mod:`.zip_arrays` / :mod:`.unzip_array`: regroup arrays.
- :mod:`.cast_array`: change the element type.
- :mod:`.pack_mpi_buffers`: pack mpi4py buffers in logical order.
- :mod:`.unblock_dimensions` / :mod:`.untile_blocked_loops`: flatten hand-blocked arrays and tiled loops.
- :mod:`.canonicalize_schedule`: fix loops after a layout.
- :mod:`.apply_requests`: run a request.

They share :mod:`.common`, :mod:`.placement` and :mod:`.rewrite_accesses`. An argument keeps its array for the
caller. A local is rewritten in place.
"""
