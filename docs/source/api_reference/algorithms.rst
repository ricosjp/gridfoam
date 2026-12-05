.. _api-algorithms:

Flow algorithms
===============

Flow algorithms coordinate momentum, pressure, heat, and turbulence updates.
Each driver accepts a ``CouplingState`` and ``StepTime`` and returns an
``AlgorithmResult``. SIMPLE advances a steady iteration; PISO and PIMPLE
advance a transient time step.

Drivers and state
-----------------

.. currentmodule:: gridfoam.algorithm

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   Simple
   Piso
   Pimple
   CouplingState
   StepTime
   AlgorithmResult
   StageResult
   IFlowAlgorithm
   CouplingIteration

Pressure correction
-------------------

.. currentmodule:: gridfoam.algorithm.coupling.corrector

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   PressureCorrector
   PressureOptions
   Consistency

Coupled stages
--------------

Fields solved between the momentum predictor and the pressure equation,
such as temperature with radiation.

.. currentmodule:: gridfoam.algorithm.coupling.interfaces

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   ICoupledStage

.. currentmodule:: gridfoam.algorithm.coupling.energy

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   BoussinesqEnergy

.. currentmodule:: gridfoam.algorithm.coupling.iteration

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   default_coupled_stages

Construction
------------

.. currentmodule:: gridfoam.algorithm

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   make_flow_algorithm

Potential-flow initialization
-----------------------------

.. currentmodule:: gridfoam.algorithm

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   PotentialFlowSolver

Initialize velocity and flux
----------------------------

.. currentmodule:: gridfoam.algorithm

.. autosummary::
   :toctree: generated
   :template: autosummary/function.rst

   potential_flow

Fixed-point adjoints
--------------------

.. currentmodule:: gridfoam.adjoint

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   FixedPointAdjoint
   SimpleProblem
   SimpleInputs
   FlowState
   IterationControl
   AdjointResult
