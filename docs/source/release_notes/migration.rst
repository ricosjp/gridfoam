Migrating from 1.0.0 to 1.1.0
=============================

Version ``1.1.0`` removes the previous Python names without compatibility
aliases. See :doc:`v1.1.0` for an overview of the changes.

Runner state and results
------------------------

Update imports and type annotations from ``gridfoam.runner``.

.. list-table::
   :header-rows: 1

   * - In 1.0.0
     - In 1.1.0
     - Where to use it
   * - ``CaseState``
     - :class:`~gridfoam.runner.SimulationState`
     - Replace ``case.state`` to affect the next step.
   * - ``RunState``
     - :class:`~gridfoam.runner.StepResult`
     - Inspect the result of ``run()``, ``iterate()`` or ``step()``.

See :doc:`../user_guide/usage` for an example of changing initial fields.

Steady flow gradients
---------------------

Replace ``problem.solve_fixed_point(params, forward=control, backward=adj)``
with the following call.

.. code-block:: python

   flow = problem.solve(
       mode="adjoint", parameters=params, convergence=control, backward=adj
   )

Pass ``parameters`` by keyword. The first positional argument to ``solve``
is the initial velocity. The old ``forward`` keyword becomes ``convergence``.
You can omit either control to use its default. Calls that already use
``solve(steps=...)`` continue to unroll the updates. See
:doc:`../user_guide/differentiation`.

Custom mesh builders
--------------------

Calls to ``Simulation.remesh()`` stay the same. If you implement
:class:`~gridfoam.runner.IMeshBuilder`, replace ``remesh(...)`` with
``remeshed(request)``. Return a new builder with independent grid data and
an incremented grid ID. Keep the current builder usable until the case
has transferred the fields and rebuilt its models.

:class:`~gridfoam.runner.RemeshRequest` carries absolute settings.
Omitted values retain the last accepted settings, an empty tuple clears
the refinement boxes, and rotations arrive as quaternions.

Links to API attributes
-----------------------

Attribute descriptions now appear on each class page. Update links to
standalone attribute pages to point to the matching section, for example
:attr:`gridfoam.runner.StepResult.index`. Method pages keep their own URLs.
