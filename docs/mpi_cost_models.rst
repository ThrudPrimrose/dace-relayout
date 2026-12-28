MPI Cost Models & Measurement Protocol
======================================

The scripts in ``examples/initial_experiments/`` measure MPI operations and fit the models below.
``mpi_microbenchmarks.py`` measures. ``mpi_cost_models.py`` fits.

Candidate Models
----------------

Take an operation on :math:`P` ranks. It moves :math:`B` bytes in :math:`H` sequential steps with :math:`M`
messages, all on the critical path. Each model fits the ``train`` records and predicts the ``test`` records.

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
     - One fit for all operations
   * - ``hockney-per-op``
     - :math:`L_{\mathrm{op}} + G_{\mathrm{op}} B`
     - One fit per operation. It cannot predict an unseen operation.
   * - ``postal``
     - :math:`L H + G B`
     - Charges latency once per step
   * - ``logp``
     - :math:`L H + o M + G B`
     - Adds an overhead :math:`o` per message

Algorithmic Feature Hypotheses
------------------------------

Let :math:`h = \lceil \log_2 P \rceil` be the tree depth and :math:`n` the payload of one rank. For
``Alltoall``, :math:`n` counts all bytes one rank sends, so each peer gets :math:`n / P`.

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

These are hypotheses about the algorithms. They ignore eager and rendezvous protocols, reduction arithmetic,
node topology and congestion. Check the residuals of the ``test`` records for them.

Measurement and Evaluation
--------------------------

* ``mpi_microbenchmarks.py`` checks the payloads after warmup. It mixes ``train`` and ``test`` sizes in one
  seeded order, batches short calls and flags contended samples.
* ``mpi_cost_models.py`` fits the ``train`` records only. ``--test-ranks`` and ``--test-operations`` hold out
  whole groups. It reports error and rank correlation per group.
* Layout evaluation adds the local terms (:mod:`relayout.search.cost`) to the communication time:
  :math:`T = T_{\mathrm{pack}} + T_{\mathrm{MPI}} + T_{\mathrm{unpack}} + T_{\mathrm{compute}}`.
