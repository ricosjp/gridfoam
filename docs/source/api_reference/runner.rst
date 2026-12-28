.. _api-runner:

Running a simulation
====================

Use :class:`~gridfoam.runner.Runner` to load a case, inspect completed
steps and save fields. See :doc:`../user_guide/usage` for a working
example, or :doc:`differentiation` for in-memory solves with gradients.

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

Runtime type checks
-------------------

.. currentmodule:: gridfoam.runtime_config

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   runtime_type_checks_enabled
