Relayout Requests & Algebra
===========================

A request says how to lay out, zip, cast, format and distribute a program's arrays. You write it in Python
(:mod:`relayout.ops`) or as JSON (:mod:`relayout.requests`). Pydantic validates both forms.
:func:`~relayout.requests.requests_schema` returns the JSON Schema.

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

* ``load``: names of external libraries to link.
* ``grid``: the processor grid. Each extent is an integer expression over the rank count ``P``. The product of
  the extents equals ``P``. Examples are ``["P"]``, ``["root(P, 2)", "root(P, 2)"]`` and ``["P // 2", 2]``.

Operations
----------

Operations run in order. Every array starts whole, on the host and row-major. An invalid step raises
``ValueError`` with the index of the operation.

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
     - Pick a sparse format: ``csr``, ``csc``, ``coo``, ``bsr:N``, ``dia`` or ``ell``
   * - ``zip``
     - ``arrays``, ``into``, ``dim``
     - Stack same-shape arrays along a new dimension. Mixed element types give a struct array.
   * - ``unzip``
     - ``array``, ``into``, ``dim``
     - Split a struct, a zipped array or one dimension into separate arrays
   * - ``block`` / ``unblock``
     - ``array``, ``digit(s)``, ``factor``, ``into``
     - Cut a digit into a coarse and a fine digit of size ``factor``. ``unblock`` merges them.
   * - ``split`` / ``unsplit``
     - ``array``, ``digit(s)``, ``parts``, ``into``
     - Cut a dimension into ``parts`` bands of nearly equal size. ``unsplit`` merges them.
   * - ``permute``
     - ``array``, ``order``
     - Reorder the digits, outermost first
   * - ``pad`` / ``unpad``
     - ``array``, ``digit``, ``amount``
     - Add or drop dead cells. They hold zero on input.
   * - ``shuffle``
     - ``array``, ``digits``, ``f``, ``f_inv``
     - Renumber digits by a bijection. Known extents get an exhaustive check.
   * - ``linear_shuffle``
     - ``array``, ``digits``, ``bits``, ``matrix``
     - Renumber digits by an invertible bit matrix over GF(2)
   * - ``distribute``
     - ``array``, ``grid_dim``, ``digit`` or ``dim`` + ``scheme``
     - Give a digit to grid axis ``grid_dim``. The schemes are ``block``, ``cyclic`` and ``block_cyclic``.
   * - ``replicate``
     - ``array``
     - Keep the whole array on every rank
   * - ``unzip_complex`` / ``zip_complex``
     - ``arrays``, ``compute``
     - Store complex arrays as a real and an imaginary array, or join them. ``compute`` belongs to
       ``unzip_complex`` only. SDFG only.
   * - ``place``
     - ``array``, ``on``
     - Keep the array in ``host`` or ``device`` memory

Digits and Expressions
----------------------

Each dimension starts as one digit ``i0``, ``i1``, and so on, in row-major order. A Fortran caller reverses the
extents. A digit ``(d, s, e)`` means ``(i[d] // s) % e``.

``factor``, ``parts``, ``amount`` and ``grid`` take integer expressions. These allow arithmetic, bit operations,
shifts, ``min``, ``max`` and ``root(a, k)``. ``relayout`` never calls ``eval`` on them.

:func:`~relayout.ops.inverse_sequence` inverts the digit operations of an array.

Lowering and Ownership
----------------------

* :func:`relayout.ops.lower` returns the ownership of each dimension
  (:class:`~relayout.ops.AxisSplit`) with row-major local storage.
* :func:`relayout.ops.lower_with_layout` also returns the local :class:`~relayout.layout.IndexMap`.
* Operations before ``distribute`` define which rank owns an element. Operations after it define local storage.
* Halo copies are outside the model.

Boundaries of an SDFG Request
-----------------------------

Three request fields control :func:`~relayout.passes.sdfg.apply_requests.apply_requests`.

* ``resident``: the caller passes these arguments already laid out. No conversion runs for them.
* ``keep_layout``: these nested SDFGs and library nodes keep the original layout inside.
* ``schedule_cleanup``: tile and reorder loops to match the new layout. This needs ``dace-extended``.

A ``cast`` on an SDFG needs a ``cast=`` callback. Without it, ``apply_requests`` raises ``LayoutError``.

Python Functions
----------------

.. code-block:: python

   import ast
   import inspect

   from relayout.passes.py.apply_requests import apply_requests
   from relayout.passes.py.common import Array
   from relayout.requests import parse_requests

   def scale(A, B, N, M):
       for i in range(N):
           for j in range(M):
               B[i, j] = 2 * A[i, j]

   tree = ast.parse(inspect.getsource(scale))
   request = parse_requests({"operations": [{"action": "permute", "array": "A", "order": ["i1", "i0"]}]})
   apply_requests(tree, request, {"A": Array(("N", "M"), "float64"), "B": Array(("N", "M"), "float64")})
   print(ast.unparse(tree))

The pass rewrites the tree in place. It raises ``LayoutError`` for code it cannot lay out. ``unzip_complex``
and ``zip_complex`` work on SDFGs only.
