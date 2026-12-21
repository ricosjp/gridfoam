.. _api-solvers:

Linear solvers
==============

Linear solvers take an ``FvMatrix`` and return a solution tensor with residual
and iteration records. ``SolverProvider`` selects a solver from ``fvSolution``
by field name, including a ``Final`` entry when requested.

The default differentiation mode uses an implicit adjoint, which requires each
differentiated forward and transposed solve to converge to its absolute
``tolerance`` (set ``relTol: 0``) with finite values. Krylov solvers also
support ``grad_mode="unrolled"`` to differentiate a truncated iteration; the
initial guess and preconditioner factors stay detached in both modes. GAMG,
smoothSolver, and PyAMG support the adjoint mode only.

Solve a matrix
--------------

.. currentmodule:: gridfoam.linalg.solve

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   solve
   make_solver

Solver selection
----------------

.. currentmodule:: gridfoam.linalg.solver_provider

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   SolverProvider

Interfaces
----------

.. currentmodule:: gridfoam.linalg.interfaces

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   ILinearSolver
   IPreconditioner
   IPreconditionerFactory
   ISolverProvider

Residual records
----------------

.. currentmodule:: gridfoam.linalg.performance

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   ScalarPerformance
   SolverPerformance

Krylov methods
--------------

.. currentmodule:: gridfoam.linalg.krylov

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   PcgSolver
   PBiCgSolver
   PBiCgStabSolver

Multigrid
---------

.. currentmodule:: gridfoam.linalg.gamg

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   GamgSolver
   GamgPreconditioner

Smoother
--------

.. currentmodule:: gridfoam.linalg.smooth

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   SmoothSolver

PyAMG
-----

.. currentmodule:: gridfoam.linalg.pyamg

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   PyamgSolver

Implicit differentiation
------------------------

.. currentmodule:: gridfoam.linalg.adjoint

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   attach_adjoint
