.. _api-boundaries:

Boundary conditions
===================

Boundary conditions describe how a cell field meets each mesh patch.
Local conditions use the field and geometry alone. Coupled conditions also
read quantities such as flux, velocity, or thermal properties. Their
results are stored on the field's ``BoundaryField``.

Construction and evaluation
---------------------------

.. currentmodule:: gridfoam.boundary

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   create_boundary_condition
   correct_coupled_boundary
   evaluate_boundaries
   evaluate_local_boundaries
   correct_boundary
   apply_fixed_cells
   zero_gradient_field

Interfaces
----------

.. currentmodule:: gridfoam.boundary

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   BoundaryCondition
   LocalBoundaryCondition
   CoupledBoundaryCondition
   BoundaryInputs

Basic conditions
----------------

.. currentmodule:: gridfoam.boundary

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   DirichletBC
   NeumannBC
   ZeroGradientBC
   NoSlipBC
   SlipBC
   EmptyBC
   CalculatedBC

Flow conditions
---------------

.. currentmodule:: gridfoam.boundary

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   InletOutletBC
   PressureInletOutletVelocityBC
   TotalPressureBC
   FixedFluxPressureBC

Heat and radiation
------------------

.. currentmodule:: gridfoam.boundary

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   ExternalWallHeatFluxTemperatureBC
   MarshakRadiationBC

Wall functions
--------------

.. currentmodule:: gridfoam.boundary

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   KqRWallFunctionBC
   NutKWallFunctionBC
   EpsilonWallFunctionBC
   OmegaWallFunctionBC
   NutUSpaldingWallFunctionBC
   AlphatWallFunctionBC
