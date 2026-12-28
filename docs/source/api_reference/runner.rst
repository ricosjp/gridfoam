.. _api-runner:

Running a simulation
====================

Use ``Runner`` to load a YAML case, build its mesh and fields, and run it with
scheduled output. Paths in the case remain relative to the working directory.

.. code-block:: python

   from gridfoam.runner import Runner

   runner = Runner.from_config("examples/cavity/gridfoam/case.yaml")
   state = runner.run()
   velocity = state.fields["U"]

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
   CaseState
   RunState
   CaseMesh
   IMeshBuilder
   RemeshRequest
   TimeControl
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
   steady = problem.solve(mode="fixed_point", convergence=control)

* ``mode="unrolled"`` is the default. Pass ``steps`` for a fixed number of
  SIMPLE, PISO or PIMPLE updates, or ``convergence`` for SIMPLE. Gradients
  can reach the initial fields and the supplied ``parameters``.
* ``mode="fixed_point"`` converges SIMPLE and differentiates its steady
  solution with respect to ``parameters``. Initial fields are detached
  guesses. Set ``convergence`` for the forward solve and ``backward`` for
  the adjoint. Both default to ``IterationControl()``. Omit ``steps``.

For example, migrate ``solve_fixed_point(params, forward=control)`` to
``solve(mode="fixed_point", parameters=params, convergence=control)``.

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   prepare_flow_problem

Flow results
------------

.. currentmodule:: gridfoam.runner

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   FlowProblem
   FlowParameters
   FlowParameterLayout
   FlowResult
   FlowConvergenceError

Runtime type checks
-------------------

.. currentmodule:: gridfoam.runtime_config

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   runtime_type_checks_enabled
