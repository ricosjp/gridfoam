.. _api-fv:

Finite-volume operators
=======================

``FvDiscretization`` binds a case's ``fvSchemes`` to two interfaces:
``fvc`` evaluates explicit terms, while ``fvm`` assembles a finite-volume
matrix. Operator lookup uses field names and falls back to the configured
``default``. The lower-level functions accept their numerical choices directly.

Configured operators
--------------------

.. currentmodule:: gridfoam.fv

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   FvDiscretization
   Fvc
   Fvm
   FiniteVolumeOperatorFactory

Matrix assembly
---------------

.. currentmodule:: gridfoam.fv

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   FvMatrix
   InternalCoeffs

Explicit evaluation and interpolation
-------------------------------------

.. currentmodule:: gridfoam.fv

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   grad
   gauss_gradient
   interpolate
   surface_interpolate
   sn_grad
   div
   gauss_div
   flux
   reconstruct
   fvc_laplacian

Implicit operators and time history
-----------------------------------

.. currentmodule:: gridfoam.fv

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   ddt
   implicit_div
   laplacian
   ddt_corr
   old_time_levels

Equation assembly and solving
-----------------------------

.. currentmodule:: gridfoam.equation.context

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   SolverContext
   SolvePass
   TimeLevel
   TimeHistory

.. currentmodule:: gridfoam.equation.weighted

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   WeightedEquation

.. currentmodule:: gridfoam.equation.solve

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   solve_relaxed

Scalar transport
----------------

.. currentmodule:: gridfoam.equation.scalar

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   ScalarTransportEquation
