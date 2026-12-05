.. _api-models:

Physical models
===============

Physical models assemble constitutive terms and transport equations using
the finite-volume operators. They are grouped under ``gridfoam.physics`` by
physical domain. The flow algorithms decide when to update each model.

Momentum equation
-----------------

.. currentmodule:: gridfoam.physics.flow.momentum

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   MomentumEquation

Laminar viscosity
-----------------

.. currentmodule:: gridfoam.physics.flow.viscosity

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   kinematic_viscosity
   strain_rate

Viscous and Reynolds stresses
-----------------------------

.. currentmodule:: gridfoam.physics.flow.stress

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   viscous_stress_divergence
   reynolds_divergence

Turbulence state
----------------

.. currentmodule:: gridfoam.physics.turbulence.state

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   TurbulenceState

Turbulent viscosity
-------------------

.. currentmodule:: gridfoam.physics.turbulence.registry

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   turbulent_viscosity
   model_info
   solves_transport

.. currentmodule:: gridfoam.physics.turbulence.interfaces

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   NutInputs

Turbulence model construction
-----------------------------

.. currentmodule:: gridfoam.physics.turbulence.factory

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   make_turbulence

Turbulence interface
--------------------

.. currentmodule:: gridfoam.physics.turbulence.interfaces

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   ITurbulenceModel
   IEddyViscosity
   ISourceTerms

.. currentmodule:: gridfoam.physics.turbulence.equation

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   TurbulenceTransportEquation

.. currentmodule:: gridfoam.physics.turbulence.ras.two_equation

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   TwoEquationTransport

.. currentmodule:: gridfoam.physics.turbulence.ras.interfaces

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   ISecondEquation
   TwoEquationInputs
   TwoEquationTerms

.. currentmodule:: gridfoam.physics.turbulence.updater

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   EddyViscosityUpdater

.. currentmodule:: gridfoam.physics.turbulence.closure

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   TurbulenceClosure

Temperature equation
--------------------

.. currentmodule:: gridfoam.physics.heat.temperature

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   TemperatureEquation

Buoyancy and heat transfer
--------------------------

.. currentmodule:: gridfoam.physics.heat.buoyancy

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   density_ratio
   buoyancy_source

Radiation
---------

.. currentmodule:: gridfoam.physics.heat.radiation

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   RadiationState
   RadiationEquation
