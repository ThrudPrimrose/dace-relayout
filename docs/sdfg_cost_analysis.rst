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

* **Local memory traffic** (:mod:`relayout.search.traffic`): one walk collects every access with the loops around
  it (maps, loop regions, the ranges a memlet covers) and enters nested SDFGs with their symbols and containers
  bound to the caller's. The affine address strides give the cache lines/sectors each step touches. Accesses a
  constant number of iterations apart (a stencil) are one stream, any others count on their own.
  :func:`~relayout.search.cost.count_nest`, which layout selection uses, is the same walk over one map nest.
* **MPI communication**: prices each MPI node from its buffer memlet using critical-path message and wire-byte
  formulas (see :doc:`mpi_cost_models`). ``network_time`` avoids double-counting latency across equivalent-byte
  and postal terms.
* **Diagnostics**: what has no static count is recorded in ``KernelLedger.unmodeled`` or raises under
  ``strict=True``: branches, loops without a trip count, indirect accesses without replay (``replayed_blocks``),
  unpriced collectives, and library nodes that compute (``MatMul``, ``Gemm``, ``Reduce``: expand them first).

Known Limitations & Planned Extensions
--------------------------------------

* **Loop bounds** may read one enclosing loop (a triangle, a tile), not two.
* **Row ends**: a row starts a new line even where it continues the last one, so short contiguous rows are
  overcounted.
* **Cross-kernel reuse & congestion**: inter-kernel L2/L3 reuse, network congestion, and SoftHier channel
  contention are not modeled statically; the ledger serves as an analytical attribution layer alongside empirical
  measurement (:mod:`relayout.search.measure`).
* **Selector integration**: wiring ``sdfg_ledger`` as an optional ``cost_source`` in
  :func:`~relayout.search.assign.model_costs` is planned alongside ``count_nest``.
