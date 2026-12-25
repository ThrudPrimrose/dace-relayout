DaCe Relayout: Data Layout Transformations for SDFGs & NumPy
============================================================

*Composable memory-layout, precision-cast, sparse-format, and distributed-ownership transformations outside DaCe core.*

``dace-relayout`` (imported as ``relayout``) expresses array layouts, struct zipping/unzipping, sparse formats,
and distributed processor-grid ownership as a single validated request (:mod:`relayout.ops`,
:mod:`relayout.requests`). Given a request, ``relayout`` rewrites either a DaCe SDFG
(:mod:`relayout.passes.sdfg`) or a NumPy/``mpi4py`` Python AST (:mod:`relayout.passes.py`), generates fused
CPU/GPU conversion kernels (:mod:`relayout.convert`), and supports global layout selection via analytical cost
modeling or empirical measurement (:mod:`relayout.search`).

Installation
------------

Pick exactly one DaCe flavor extra (``dace`` for upstream DaCe or ``dace-extended`` for DaCe extended,
plus optional ``mpi``):

.. code-block:: bash

   pip install "dace-relayout[dace-extended]"
   pip install "dace-relayout[dace-extended,mpi]"

Quickstart
----------

.. code-block:: python

   from relayout.passes.sdfg.apply_requests import apply_requests
   from relayout.requests import parse_requests

   req = parse_requests({
       "operations": [
           {"action": "permute", "array": "G", "order": ["i2", "i0", "i1", "i3", "i4"]},
           {"action": "permute", "array": "dH", "order": ["i0", "i1", "i3", "i4", "i2"]},
       ]
   })
   apply_requests(sdfg, req)

.. toctree::
   :caption: User Guide
   :maxdepth: 2

   layout
   sdfg_cost_analysis
   mpi_cost_models
   corpus

.. toctree::
   :caption: Reference
   :maxdepth: 2

   api

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
