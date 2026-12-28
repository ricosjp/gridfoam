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
   :widths: 30 43 27

   * - Flow result
     - Pass to ``solve()``
     - Gradients reach
   * - Ten updates
     - ``steps=10``
     - Initial fields and parameters
   * - SIMPLE updates until convergence
     - ``convergence=rule``
     - Initial fields and parameters
   * - Steady SIMPLE solution
     - ``mode="adjoint"``
     - Parameters only

The first two calls use the default ``mode="unrolled"``. PyTorch records
each update and ignores the stopping decision. In adjoint mode the
initial fields are starting guesses. SIMPLE converges without storing
the trajectory. The first-order adjoint replays one update during
backward. Omit ``steps`` in this mode. See :doc:`usage` for a steady
viscosity derivative.

Use :class:`~gridfoam.adjoint.IterationControl` for the stopping rule.
It checks the change in each state tensor against absolute and relative
tolerances. Set ``convergence`` for the forward SIMPLE solve and ``backward``
for the adjoint. Both default to ``IterationControl()`` in adjoint mode.
Inspect :attr:`flow.convergence <gridfoam.runner.FlowResult.convergence>`
after the forward solve and ``flow.adjoint.backward`` after calling
``backward()``.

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

The printed value is about ``0.0927``. This is the derivative of the mean
squared speed with respect to the lid's x velocity after ten SIMPLE
iterations.

Reuse ``problem`` for another input. Each call starts with fresh fields and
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
:doc:`../examples/differentiable`.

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
