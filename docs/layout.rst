Relayout Requests & Algebra
===========================

A relayout request declares how a kernel's arrays are laid out, zipped/unzipped, cast, formatted, and
distributed. It has a 1-to-1 Python API (:mod:`relayout.ops`) and JSON representation (:mod:`relayout.requests`),
both validated by Pydantic models and described by :func:`~relayout.requests.requests_schema`.

.. code-block:: json

   {
     "startup": {"load": ["openblas"], "grid": ["P"]},
     "operations": [
       {"action": "cast", "array": "A", "to": "fp32"},
       {"action": "unzip", "array": "Z", "into": ["Z_re", "Z_im"]},
       {"action": "zip", "arrays": ["Z_im", "B"], "into": "W"},
       {"action": "block", "array": "A", "digit": "i0", "factor": "32*P0", "into": ["i0", "c"]},
       {"action": "block", "array": "A", "digit": "c", "factor": 32, "into": ["r", "b"]},
       {"action": "distribute", "array": "A", "grid_dim": 0, "digit": "r"},
       {"action": "distribute", "array": "W", "grid_dim": 0, "dim": 0, "scheme": "block"},
       {"action": "replicate", "array": "x"},
       {"action": "place", "array": "A", "on": "device"},
       {"action": "format", "array": "M", "to": "csr"}
     ]
   }

Startup
-------

* ``load``: external library names to link.
* ``grid``: processor grid extents as integer expressions over rank count ``P`` whose product equals ``P``
  (e.g., ``["P"]``, ``["root(P, 2)", "root(P, 2)"]``, ``["P // 2", 2]``).

Operations
----------

Operations execute sequentially over :class:`~relayout.ops.ArraySpec` descriptors starting from whole, host-resident,
row-major arrays. Any invalid step raises ``ValueError`` naming its operation index.

.. list-table::
   :header-rows: 1
   :widths: 18 28 54

   * - Action
     - Fields
     - Effect
   * - ``cast``
     - ``array``, ``to``
     - Change element type (``fp64``, ``fp32``, ``fp16``, ``bf16``, ``fp8_e4m3``, ``fp8_e5m2``)
   * - ``format``
     - ``array``, ``to``
     - Select sparse storage format (``csr``, ``csc``, ``coo``, ``bsr``, ``dia``, ``ell``)
   * - ``zip``
     - ``arrays``, ``into``, ``dim``
     - Fuse same-shape arrays along a new dimension (same dtype) or into a struct array (mixed dtypes)
   * - ``unzip``
     - ``array``, ``into``, ``dim``
     - Split a struct, complex array, or constant-extent dimension into separate arrays
   * - ``block`` / ``unblock``
     - ``array``, ``digit(s)``, ``factor``, ``into``
     - Split a digit into coarse/fine digits of factor ``b`` (or merge back)
   * - ``split`` / ``unsplit``
     - ``array``, ``digit(s)``, ``parts``, ``into``
     - Partition a whole dimension into ``parts`` balanced contiguous bands (or merge back)
   * - ``permute``
     - ``array``, ``order``
     - Reorder storage digits (left to right = outermost to innermost)
   * - ``pad`` / ``unpad``
     - ``array``, ``digit``, ``amount``
     - Add or drop dead padding cells (zero-filled on input, ignored on output)
   * - ``shuffle``
     - ``array``, ``digits``, ``f``, ``f_inv``
     - Bijective digit renumbering (e.g., XOR bank-conflict swizzles), exhaustively verified
   * - ``linear_shuffle``
     - ``array``, ``digits``, ``bits``, ``matrix``
     - Invertible GF(2) bit-matrix permutation (Linear Layouts)
   * - ``distribute``
     - ``array``, ``grid_dim``, ``digit`` or ``dim`` + ``scheme``
     - Assign a digit of extent :math:`P_g` to grid axis ``g`` (supports ``block``, ``cyclic``, ``block_cyclic``)
   * - ``replicate``
     - ``array``
     - Hold the array whole on every rank
   * - ``place``
     - ``array``, ``on``
     - Place array in ``host`` or ``device`` memory

Digit & Expression Semantics
----------------------------

Each array starts with row-major digits ``i0, i1, ...`` (Fortran callers reverse extents and store column-major).
A digit ``(d, s, e)`` denotes ``(i[d] // s) % e``. Integer expressions in ``factor``, ``parts``, ``amount``, and
``grid`` support arithmetic, bitwise/shift ops, ``min``, ``max``, and exact integer ``root(a, k)`` evaluated
safely without ``eval``.

:func:`~relayout.ops.inverse_sequence` inverts an array's digit operations; conversions fuse precision casts into
one contiguous-write gather kernel (:mod:`relayout.convert`).

Lowering & Ownership
--------------------

* :func:`relayout.ops.lower` extracts per-dimension :class:`~relayout.ops.AxisSplit` ownership descriptors for
  row-major local storage.
* :func:`relayout.ops.lower_with_layout` returns :class:`~relayout.ops.LoweredArray` pairs
  ``(ownership, layout)`` combining ownership with the rank-local :class:`~relayout.layout.IndexMap` (supporting
  non-row-major local order, padding, and ragged blocking).
* Operations before ``distribute`` define rank ownership; operations after ``distribute`` define rank-local
  storage. ``distribute`` + ``shuffle`` + ``pad`` covers dense ScaLAPACK descriptors (block-cyclic, non-zero
  ``RSRC``, leading-dimension padding). Non-injective halo duplication stays outside ``AxisSplit``.

Residency & Layout Boundaries (SDFG)
------------------------------------

:func:`~relayout.passes.sdfg.apply_requests.apply_requests` accepts three request-level boundary controls:

* ``resident``: laid-out arguments passed already laid out by the caller (no pack/unpack conversion generated).
* ``keep_layout``: names of ``NestedSDFG`` or ``LibraryNode`` instances whose interiors retain original layouts
  and element types via whole-array bridge conversions around the node.
* ``schedule_cleanup``: optionally runs :mod:`relayout.passes.sdfg.canonicalize_schedule` after layout rewriting
  to tile loops to blocked arrays and order nests by unit-stride access.
