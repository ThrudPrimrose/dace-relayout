SDFG Cost Analysis & Ledger
===========================

:mod:`relayout.search.ledger` extracts a per-state traffic and communication ledger directly from an SDFG,
combining local memory traffic (:mod:`relayout.search.cost`) with critical-path MPI communication formulas to
support layout selection (:mod:`relayout.search.assign`) and performance attribution.

What the SDFG Provides
----------------------

* **Iteration & access geometry**: map entry ranges/params, memlet subsets, ``dynamic`` flags, and container
  dtypes, shapes, and strides (or lowered :class:`~relayout.layout.IndexMap` expressions).
* **Memory & placement**: DaCe storage tiers (``CPU_Heap``, ``GPU_Global``, ``GPU_Shared``, etc.) and optional
  SoftHier HBM placement (:mod:`relayout.softhier`).
* **Communication & control flow**: MPI library nodes (``Isend``, ``Irecv``, ``Alltoall``, ``Allgather``,
  ``Allreduce``, ``ReduceScatter``, ``Reduce``, ``Bcast``, ``Barrier``) and kernel sequencing via
  :mod:`relayout.search.program`.

Local & Communication Accounting
--------------------------------

.. code-block:: python

   from relayout.search.ledger import sdfg_ledger

   ledger = sdfg_ledger(sdfg, symbols, line_bytes=128, sector_bytes=32)
   messages, bytes_moved = ledger.totals()
   local_s = ledger.local_time(p, concurrency)
   net_s = ledger.network_time(latency, inverse_bandwidth, concurrency)

* **Local memory traffic** (:func:`~relayout.search.cost.count_nest`): unions memlet subsets per array across
  each top-level map nest, computes new cache lines/sectors touched per iteration from affine address strides,
  and multiplies by the iteration count. Indirect (``dynamic``) accesses are never guessed: callers supply
  traversal-order replay counts (``replayed_blocks``), or ``strict=True`` raises.
* **MPI communication**: prices each MPI node from its buffer memlet using critical-path message and wire-byte
  formulas (see :doc:`mpi_cost_models`). ``network_time`` avoids double-counting latency across equivalent-byte
  and postal terms.
* **Diagnostics**: unmodeled constructs (scalar-only states without top-level maps, unpriced collectives,
  indirect accesses without replay) are recorded in ``KernelLedger.unmodeled`` or raise under ``strict=True``.

Known Limitations & Planned Extensions
--------------------------------------

* **Loop trip counts**: states inside a ``LoopRegion`` are currently counted once; multiplying by static trip
  counts (and flagging symbolic bounds as unmodeled) is planned.
* **Non-MPI library nodes**: ``MatMul``, ``Gemm``, and ``Reduce`` currently rely on connector memlets rather than
  compulsory operand-traffic rules.
* **Cross-kernel reuse & congestion**: inter-kernel L2/L3 reuse, network congestion, and SoftHier channel
  contention are not modeled statically; the ledger serves as an analytical attribution layer alongside empirical
  measurement (:mod:`relayout.search.measure`).
* **Selector integration**: wiring ``sdfg_ledger`` as an optional ``cost_source`` in
  :func:`~relayout.search.assign.model_costs` is planned alongside ``count_nest``.
