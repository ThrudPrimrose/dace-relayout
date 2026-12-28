SDFG Cost Analysis & Ledger
===========================

:mod:`relayout.search.ledger` counts the traffic of an SDFG, state by state. It counts memory traffic and MPI
traffic. Layout selection (:mod:`relayout.search.assign`) uses the same memory count.

What It Reads
-------------

* Map ranges, memlet subsets, data types, shapes and strides.
* DaCe storage types and, optionally, SoftHier placement (:mod:`relayout.softhier`).
* MPI library nodes: point-to-point, ``Alltoall``, ``Allgather``, ``Allreduce``, ``ReduceScatter``, ``Reduce``,
  ``Bcast`` and ``Barrier``.

Usage
-----

.. code-block:: python

   from relayout.search.ledger import sdfg_ledger

   ledger = sdfg_ledger(sdfg, symbols, line_bytes=128, sector_bytes=32)
   messages, bytes_moved = ledger.totals()
   local_s = ledger.local_time(p, concurrency)
   net_s = ledger.network_time(latency, inverse_bandwidth, concurrency)

Memory traffic (:mod:`relayout.search.traffic`) comes from one walk over the SDFG. The walk follows maps,
loops and nested SDFGs. The strides give the cache lines and sectors of each step. Accesses that sit a fixed
number of iterations apart form one stream. :func:`~relayout.search.cost.count_nest` runs the same walk on one
map nest.

MPI traffic comes from the buffer of each MPI node, with the formulas of :doc:`mpi_cost_models`.

``KernelLedger.unmodeled`` lists what has no static count. With ``strict=True`` the ledger raises instead. This
covers branches, loops without a trip count, indirect accesses without ``replay`` and library nodes that
compute. Expand such nodes first. ``relayout.search.cost.replayed_blocks`` gives the ``replay`` counts.

Limits
------

* A loop bound may read one enclosing loop, not two.
* Each row starts a new cache line. Short contiguous rows therefore count too high.
* The ledger ignores cache reuse across kernels, network congestion and SoftHier channel contention. Measure
  with :mod:`relayout.search.measure` for those.
