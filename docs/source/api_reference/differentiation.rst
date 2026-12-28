.. _api-differentiation:

Differentiable flow and adjoints
================================

Start with :func:`~gridfoam.runner.prepare_flow_problem`. Each call to
:meth:`~gridfoam.runner.FlowProblem.solve` returns a new
:class:`~gridfoam.runner.FlowResult`. See :doc:`../user_guide/differentiation`
to select the mode and :doc:`solvers` for individual linear systems.

Prepare a problem
-----------------

.. currentmodule:: gridfoam.runner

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

Convergence and diagnostics
---------------------------

.. currentmodule:: gridfoam.adjoint

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   IterationControl
   IterationReport
   AdjointDiagnostics
   AdjointConvergenceError

Custom adjoint methods
----------------------

``FlowProblem.solve(mode="adjoint")`` builds the SIMPLE adapter and
parameter layout internally. To implement your own method, use
:meth:`~gridfoam.runner.FlowProblem.as_fixed_point` to replay one update
and :meth:`~gridfoam.runner.FlowParameters.layout` to map named inputs
to the tensor tuple consumed by the method.

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   IFixedPointProblem
   IAdjointMethod
   IAdjointProblem
   FixedPointAdjoint
   SimpleProblem
   SimpleInputs
   FlowState
   AdjointResult

.. currentmodule:: gridfoam.runner

.. autosummary::
   :toctree: generated
   :template: autosummary/class.rst

   FlowParameterLayout
