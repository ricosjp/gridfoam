.. _api-meta:

Configuration and enums
=======================

YAML cases are parsed into typed configuration models. Start with
:doc:`../user_guide/configuration` for the file structure; use these references
when reading or creating configurations in Python.

Case configuration
------------------

.. currentmodule:: gridfoam.meta.config

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   GridfoamConfig
   SimulatorConfig
   AxisProjectedFluxelConfig
   ControlConfig
   FvSchemesConfig
   FvSolutionConfig
   ConditionConfig

Loading YAML
------------

.. currentmodule:: gridfoam.meta.config.case

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   load_config

Mesh and field choices
----------------------

.. currentmodule:: gridfoam.meta.enums

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   ImmersedBoundaryMethodType
   MeshMotion
   DeviceType
   ApplicationType
   DomainBoundaryPatch
   BoundaryKind
   FaceSide
   BoundaryConditionType
   PrecisionType
   WriteControl

Numerical methods
-----------------

.. currentmodule:: gridfoam.meta.enums

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   DdtScheme
   GradScheme
   DivScheme
   LaplacianScheme
   SnGradScheme
   SolverType
   SolverGradMode
   NormType
   PreconditionerType

Physical models
---------------

.. currentmodule:: gridfoam.meta.enums

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   TransportModelType
   TurbulenceType
   LaminarModelType
   RASModelType
   LESModelType
   ForceCoordMode
   RegionType
   RegionOperation
