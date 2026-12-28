.. _api-runner:

Running a simulation
====================

See :doc:`../user_guide/usage` for a map of the entry points, examples and
guidance on choosing between a simulation and a differentiable solve.

Use ``Runner`` to load a YAML case, build its mesh and fields, and run it with
scheduled output. Paths in the case remain relative to the working directory.

.. code-block:: python

   from gridfoam.runner import Runner

   runner = Runner.from_config("examples/cavity/gridfoam/case.yaml")
   result = runner.run()
   velocity = result.velocity

Set the case's device for your environment before running. Use
``runner.iterate()`` to inspect each completed step, or ``runner.prepare()``
to obtain a simulation before stepping. Fully consume the iterator to finish
VTK conversion. For fixed-grid sensitivity and optimization workflows,
``prepare_flow_problem`` provides a separate interface.

Case execution
--------------

.. currentmodule:: gridfoam.runner

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   Runner
   Simulation
   SimulationState
   StepResult

Scheduling, output and mesh interfaces
--------------------------------------

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   ICase
   CaseMesh
   IMeshBuilder
   RemeshRequest
   TimeControl
   ISnapshotWriter
   SnapshotWriter
   PostProcessor

Changing a dynamic grid
-----------------------

Use ``Simulation.remesh`` to change the grid of an active case. The case
resolves rotations to a quaternion and calls ``IMeshBuilder.remeshed``
with one ``RemeshRequest``. A mesh implementation returns a candidate
with independent grid data. The case publishes it after transferring
the fields and rebuilding the models. A failed rebuild leaves the
previous case available for another step.

Physics modules
---------------

.. currentmodule:: gridfoam.runner.physics_modules

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   IPhysicsModule
   ModuleSetup
   FieldRequirement
   ModuleContributions

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   select_modules

Differentiable flow problems
----------------------------

.. currentmodule:: gridfoam.runner

Use ``FlowProblem.solve`` for both differentiation modes. On a fixed-grid
laminar SIMPLE case, the same inputs can drive either solve:

.. code-block:: python

   from gridfoam.adjoint import IterationControl
   from gridfoam.runner import prepare_flow_problem

   problem = prepare_flow_problem(config)
   control = IterationControl(atol=1e-10, rtol=1e-8)
   trajectory = problem.solve(steps=10)
   steady = problem.solve(mode="adjoint", convergence=control)

* ``mode="unrolled"`` is the default. Pass ``steps`` for a fixed number of
  SIMPLE, PISO or PIMPLE updates, or ``convergence`` for SIMPLE. Gradients
  can reach the initial fields and the supplied ``parameters``.
* ``mode="adjoint"`` converges SIMPLE and uses the fixed-point adjoint to
  differentiate the steady solution with respect to ``parameters``. Initial
  fields are detached guesses. Set ``convergence`` for the forward solve and
  ``backward`` for the adjoint. Both default to ``IterationControl()``.
  Omit ``steps``.

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   prepare_flow_problem

Flow problems, inputs and results
---------------------------------

.. currentmodule:: gridfoam.runner

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   FlowProblem
   FlowParameters
   FlowResult
   FlowConvergenceError

Fixed-point adapters
--------------------

``FlowProblem.solve(mode="adjoint")`` builds the adapter and parameter layout
internally. Use ``FlowProblem.as_fixed_point()`` and ``parameters.layout()``
when implementing a custom adjoint method.

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   FlowParameterLayout

Runtime type checks
-------------------

.. currentmodule:: gridfoam.runtime_config

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   runtime_type_checks_enabled
