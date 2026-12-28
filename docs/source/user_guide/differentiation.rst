.. _user-differentiation:

Differentiable simulation
=========================

Suppose you change the speed of a cavity lid. Do you want the change in
the flow **after ten updates** or **at steady state**? These can give
different derivatives. Choose the quantity first, then choose the mode
of :meth:`~gridfoam.runner.FlowProblem.solve`.

Choose the flow derivative
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 29 34 37

   * - Quantity
     - Arguments to ``solve()``
     - What receives gradients
   * - Result after a fixed number of updates
     - ``steps=10`` (default mode ``"unrolled"``)
     - Initial fields and supplied parameters
   * - Result of the SIMPLE updates executed up to convergence
     - ``convergence=control`` in unrolled mode
     - Initial fields and parameters through those updates. The stopping
       decision is outside the graph.
   * - Converged SIMPLE solution
     - ``mode="adjoint"``, optionally ``convergence=control`` and ``backward=control``
     - Supplied parameters only. Initial fields are starting guesses.

Unrolling stores the operations for each update. The first-order adjoint
converges SIMPLE without storing the trajectory, then replays one update
during backward. It takes no ``steps`` argument. See :doc:`usage` for a
steady viscosity derivative.

Use :class:`~gridfoam.adjoint.IterationControl` for ``control``. It checks
the change in each state tensor against absolute and relative tolerances.
The forward and backward controls each default to ``IterationControl()``
in adjoint mode. Inspect ``flow.convergence`` after the forward solve and
``flow.adjoint.backward`` after calling ``backward()``.

Differentiate a boundary value
------------------------------

The small CPU cavity has one ``fixedValue`` velocity patch. Find its
mesh name (``domain:yPlus``) with ``fixed_value_patches``. The YAML group
``movingWall`` names a boundary condition and may cover several patches.

.. code-block:: python

   import torch
   from gridfoam.runner import FlowParameters, prepare_flow_problem

   problem = prepare_flow_problem("examples/optimize/lid_velocity/case.yaml")
   (lid,) = problem.fixed_value_patches("U")
   wall = torch.tensor(
       [1.0, 0.0, 0.0],
       dtype=problem.grid.dtype,
       device=problem.grid.device,
       requires_grad=True,
   )
   params = FlowParameters(dirichlet={"U": {lid: wall}})
   flow = problem.solve(steps=10, parameters=params)
   mean_squared_speed = flow.velocity.data.square().sum(dim=1).mean()
   mean_squared_speed.backward()
   print(wall.grad[0].item())

The printed value is about ``0.0927``. The first component gives the derivative of the mean squared speed with
respect to the lid's x velocity after ten SIMPLE iterations. You can reuse
``problem`` for another input. Each call starts with fresh fields and
returns an in-memory result. YAML ``endTime`` and ``residualControl`` do
not determine the number of updates.

Check the case
--------------

Use a static grid and incompressible, laminar (``Stokes``), Newtonian flow
with ``U`` and ``p``. Leave out potential-flow initialization, extra
equations, heat transfer and turbulence models. For transient PISO or
PIMPLE, use ``steps`` with Euler time integration, a fixed ``deltaT`` and
fixed corrector counts. Remove PIMPLE ``residualControl``.

For heat transfer or equation-term weights, see the dedicated scripts in
:doc:`../examples/index`.

Check the linear solves
-----------------------

Each flow update also solves linear systems. Even with
``mode="unrolled"``, these systems use an implicit adjoint by default.
The forward and transposed systems must both reach the absolute
``tolerance`` with finite values. Set ``relTol: 0`` for the differentiated
entries in ``fvSolution.solvers``. The cavity above uses ``tolerance: 1.0e-12``.

To differentiate a truncated Krylov iteration in
:func:`gridfoam.linalg.solve.solve`, import ``SolverGradMode`` from
``gridfoam.meta.enums`` and pass ``grad_mode=SolverGradMode.UNROLLED``.
This separate Python argument is unavailable in YAML or on
``FlowProblem.solve``. See :doc:`../api_reference/solvers` for solver support
and :doc:`../verifications/gradients/gradients` for a finite-difference check.
