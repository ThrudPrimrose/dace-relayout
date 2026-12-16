MPI Cost Models & Measurement Protocol
======================================

This page defines the analytical MPI cost models and microbenchmark protocol implemented under
``examples/initial_experiments/`` (``mpi_microbenchmarks.py`` and ``mpi_cost_models.py``).

Candidate Models
----------------

For an operation on :math:`P` ranks with critical-path bytes :math:`B`, sequential communication steps :math:`H`,
and critical-path messages :math:`M` (fitted by relative-error nonnegative least squares on held-in ``train``
records and evaluated on held-out ``test`` records):

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Model
     - Prediction
     - Notes
   * - ``bytes``
     - :math:`G B`
     - Bandwidth-only baseline
   * - ``hockney-global``
     - :math:`L + G B`
     - Shared intercept and inverse bandwidth across ops
   * - ``hockney-per-op``
     - :math:`L_{\mathrm{op}} + G_{\mathrm{op}} B`
     - Separate fit per collective (cannot generalize to unseen ops)
   * - ``postal``
     - :math:`L H + G B`
     - Scales latency by sequential step depth :math:`H`
   * - ``logp``
     - :math:`L H + o M + G B`
     - Separates step latency :math:`L` from per-message overhead :math:`o`

Algorithmic Feature Hypotheses
------------------------------

With tree depth :math:`h = \lceil \log_2 P \rceil` and per-rank payload :math:`n` (for ``Alltoall``, total bytes
sent by one rank so :math:`n / P` per peer):

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Operation
     - :math:`B`
     - :math:`H`
     - :math:`M`
   * - Ping-pong
     - :math:`2 n`
     - :math:`2`
     - :math:`2`
   * - ``Bcast`` / ``Reduce``
     - :math:`h n`
     - :math:`h`
     - :math:`h`
   * - ``Allreduce``
     - :math:`h n`
     - :math:`h`
     - :math:`2 h`
   * - ``Allgather``
     - :math:`(P - 1) n`
     - :math:`h`
     - :math:`h`
   * - ``Alltoall``
     - :math:`\frac{P - 1}{P} n`
     - :math:`P - 1`
     - :math:`2 (P - 1)`

These features represent algorithmic hypotheses (binomial tree, recursive doubling, ring/pipelined allgather).
They omit eager/rendezvous protocol transitions, reduction arithmetic cost, intra- vs. inter-node topology
differences, and overlap/congestion effects, which should be evaluated explicitly via held-out residuals and
decision regret rather than assumed away.

Measurement & Evaluation Protocol
---------------------------------

* ``mpi_microbenchmarks.py`` validates payloads after warmup, interleaves ``train`` and ``test`` sizes in one
  seeded order to avoid drift, batches short calls to a target sample duration, records per-rank ``MPI.Wtime``
  makespan and raw repetitions, and flags contended samples.
* ``mpi_cost_models.py`` fits strictly on ``train`` records, supports holding out whole rank counts
  (``--test-ranks``) or operations (``--test-operations``), and reports per-group MAPE, log-ratio RMSE, worst
  error ratio, rank correlations, and layout decision regret.
* For end-to-end serialized layout evaluation, combine local pack/unpack/compute terms
  (:mod:`relayout.search.cost`) with communication time:
  :math:`T_{\mathrm{total}} = T_{\mathrm{pack}} + T_{\mathrm{MPI}} + T_{\mathrm{unpack}} + T_{\mathrm{compute}}`,
  avoiding double-counting latency between equivalent-byte and postal formulations.
