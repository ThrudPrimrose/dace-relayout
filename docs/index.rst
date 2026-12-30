DaCe Relayout: Data Layout Transformations for SDFGs & NumPy
============================================================

``dace-relayout`` (imported as ``relayout``) changes how a program stores its arrays. You write one
request (:mod:`relayout.ops`, :mod:`relayout.requests`). ``relayout`` rewrites a DaCe SDFG
(:mod:`relayout.passes.sdfg`) or a Python function (:mod:`relayout.passes.py`) to match. It also writes
conversion kernels (:mod:`relayout.convert`) and picks layouts by cost or by measurement
(:mod:`relayout.search`).

Installation
------------

Pick exactly one DaCe flavor. ``dace`` is upstream DaCe. ``dace-extended`` has every feature.

.. code-block:: bash

   pip install "dace-relayout[dace]"
   pip install "dace-relayout[dace-extended,mpi]"

Quickstart
----------

.. code-block:: python

   import dace
   import numpy as np

   from relayout.passes.sdfg.apply_requests import apply_requests
   from relayout.requests import parse_requests


   @dace.program
   def add(A: dace.float64[4, 6], B: dace.float64[4, 6]):
       A += B


   request = parse_requests({"operations": [{"action": "permute", "array": "B", "order": ["i1", "i0"]}]})
   sdfg = add.to_sdfg()
   apply_requests(sdfg, request)

   A, B = np.zeros((4, 6)), np.ones((4, 6))
   sdfg(A=A, B=B)  # B stays row-major for the caller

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
