.. _user-python-usage:

Python usage
============

* **Run a case and save the fields.** Create a runner with
  :meth:`Runner.from_config() <gridfoam.runner.Runner.from_config>`.
  Call ``run()`` for the final result or ``iterate()`` to inspect each step.
* **Compute gradients.** Call :func:`~gridfoam.runner.prepare_flow_problem`
  once, then use ``solve()`` to vary the inputs on a fixed grid and
  differentiate a quantity of interest with PyTorch.

.. image:: /_static/runner-usage.svg
   :alt: Runner reports StepResult. Simulation keeps SimulationState. FlowProblem.solve returns FlowResult.
   :width: 100%

Both paths accept a YAML file or a ``GridfoamConfig``. Run the examples
from the repository root so that relative paths in the YAML resolve correctly.
They use the same small CPU case, a cavity driven by a moving lid.

Run a case
----------

Use :meth:`~gridfoam.runner.Runner.run` to obtain the final
:class:`~gridfoam.runner.StepResult`. This case writes to
``examples/optimize/lid_velocity/outputs`` and allows overwriting previous
output. Change ``output_dir`` first if you want to keep it.

.. code-block:: python

   from gridfoam.runner import Runner

   path = "examples/optimize/lid_velocity/case.yaml"
   runner = Runner.from_config(path)
   result = runner.run()
   print(result.index, result.velocity.data.shape)

The example prints ``20 torch.Size([64, 3])``. The runner completed 20 SIMPLE
iterations. Each row holds the three velocity components in one of the
64 cells. Use ``result.pressure`` for the
solved pressure, ``result.phi`` for the face flux and ``result.records`` for
the linear solver reports.

To monitor the calculation, replace the call to ``run()`` with a loop over
:meth:`~gridfoam.runner.Runner.iterate`. Each iteration yields a
``StepResult`` after processing that step's diagnostics and scheduled output.

.. code-block:: python

   for result in runner.iterate():
       max_speed = result.velocity.data.norm(dim=1).max()
       print(result.index, result.time, max_speed.item())

For SIMPLE a step is one outer iteration. For PISO and PIMPLE it is one
physical time step. The default writer converts snapshots to VTK when the
loop finishes. If you break early, the saved snapshots remain available
for ``gridfoam.io.export_snapshots``.

Control the simulation
----------------------

Call :meth:`~gridfoam.runner.Runner.prepare` when you need to change the
case before the first step. It returns a :class:`~gridfoam.runner.Simulation`.
For example, give the fluid an initial velocity in the x direction and
refresh the boundary values and fluxes.

.. code-block:: python

   case = runner.prepare()
   velocity = case.fields["U"]
   offset = velocity.data.new_tensor([0.1, 0.0, 0.0])
   initial = velocity.with_data(velocity.data + offset)
   case.state = case.state.with_fields({"U": initial}).with_initial_flow(
       case.pressure_name
   )
   result = runner.run(case)

Pass the prepared case to ``run(case)`` or ``iterate(case)``. Omitting it
creates a fresh simulation from the configuration.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Object
     - What it holds
     - When to use it
   * - :class:`~gridfoam.runner.SimulationState`
     - Fields, fluxes, model state and time histories
     - Replace ``case.state`` to change what the next step uses.
   * - :class:`~gridfoam.runner.StepResult`
     - Completed fields, time, solver records and diagnostics
     - Inspect a step or pass its results to your own analysis.

Both objects expose read-only mappings and can share the same field tensors.
Use ``with_data`` and ``with_fields`` to create replacements. In-place tensor
edits can also change a result you saved earlier.

For a change **before each step**, pass a callback to ``run`` or
``iterate`` as ``before_step``. The runner calls ``before_step(case, index, time)``
with the upcoming step index and the last completed time. On a dynamic
grid the callback can call ``case.remesh()``.

If your own time loop controls the step size, call
:meth:`~gridfoam.runner.Simulation.step` directly with ``index``, ``time``,
``dt`` and the previous step size ``dt0``. It updates ``case.state`` and
returns a ``StepResult``. Your loop then handles time advancement,
post-processing and output.

Differentiate a flow
--------------------

Use :class:`~gridfoam.runner.FlowProblem` for fixed-grid, incompressible,
laminar Newtonian flow with velocity and pressure. Each call to
:meth:`~gridfoam.runner.FlowProblem.solve` starts with fresh fields and
returns a :class:`~gridfoam.runner.FlowResult` in memory. The call uses
its own stopping rule and writes no snapshots, CSV or VTK files.

For example, how sensitive is the mean squared speed in the steady cavity
to the kinematic viscosity? Supply ``nu`` as a scalar tensor and differentiate
the mean over cells.

.. code-block:: python

   import torch
   from gridfoam.runner import FlowParameters, prepare_flow_problem

   problem = prepare_flow_problem("examples/optimize/lid_velocity/case.yaml")
   nu = torch.tensor(
       0.01,
       dtype=problem.grid.dtype,
       device=problem.grid.device,
       requires_grad=True,
   )
   params = FlowParameters(nu=nu)
   flow = problem.solve(mode="adjoint", parameters=params)
   mean_squared_speed = flow.velocity.data.square().sum(dim=1).mean()
   mean_squared_speed.backward()
   print(nu.grad.item())

For this case, ``nu.grad.item()`` is about ``0.0185``. This is the derivative
of the mean squared speed with respect to ``nu`` at ``nu = 0.01``. Inspect
``flow.iterations`` for the forward iteration count and
``flow.adjoint.backward`` for the adjoint convergence report.

Choose the mode according to the quantity you want to differentiate.

* **A converged steady solution** — ``mode="adjoint"`` uses SIMPLE.
  Gradients reach the supplied parameters. The initial fields serve as
  starting guesses. Set ``convergence`` and ``backward`` to control the
  forward and adjoint tolerances separately.
* **A sequence of updates** — ``problem.solve(steps=10, parameters=params)``
  uses the default ``mode="unrolled"``. Gradients can also reach the
  initial fields. Supply either a step count or, for SIMPLE, a
  ``convergence`` rule. Transient PISO and PIMPLE require fixed time steps,
  Euler time integration and fixed corrector counts.

:class:`~gridfoam.runner.FlowParameters` also accepts ``dirichlet`` values
for existing ``fixedValue`` patches. Use ``problem.fixed_value_patches("U")``
to find the velocity patches you can vary. See the
:doc:`runner API reference <../api_reference/runner>` for all solve options.

Extend the runner
-----------------

The runner already coordinates ``TimeControl``, ``PostProcessor`` and
``SnapshotWriter``. Choose an extension point when you want to change
one part of a run.

* **Custom output** — pass an :class:`~gridfoam.runner.ISnapshotWriter`
  to ``Runner.from_config(..., writer=...)``. Its ``write`` method receives
  the case and a ``StepResult`` at each scheduled write.
* **Custom physics or numerics** — use ``runner.prepare()`` with
  ``modules``, ``boundary_conditions``, ``scheme``, ``solution`` or
  ``algorithm_factory``. See :doc:`../contributor_guide/extending/index`.
* **Custom adjoint methods** — :meth:`~gridfoam.runner.FlowProblem.as_fixed_point`
  exposes one repeatable SIMPLE iteration.
  :class:`~gridfoam.runner.FlowParameterLayout` maps named inputs to
  the ordered tensors a method receives.
  ``solve(mode="adjoint")`` handles both operations for you.
