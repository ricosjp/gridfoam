.. _architecture-execution:

Following a case through the code
=================================

Start in ``runner/runner.py``. Each indentation is one call deeper.
See the :doc:`overview diagrams <index>` for the loop and the data
returned at each step.

Prepare the simulation
----------------------

.. code-block:: text

   Runner.from_config
   └── load_case                         read and validate settings
   Runner.prepare
   ├── CaseMesh.from_config              build the grid
   ├── create_fields                     attach boundary conditions
   ├── Simulation.create                 bind the selected modules
   └── start_models                      initialize fields and algorithms

Pass the prepared simulation to ``run`` or ``iterate``. If omitted,
``iterate`` calls ``prepare`` before starting the writer.

Advance and report a step
-------------------------

.. code-block:: text

   Runner.run
   └── Runner.iterate
       ├── ISnapshotWriter.start         once before the loop
       ├── before_step                   optional, before time advances
       ├── TimeControl.advance
       ├── Simulation.step
       │   ├── CaseAdvance.advance
       │   │   ├── UserEquations.archive
       │   │   ├── UserEquations.solve   before momentum
       │   │   ├── FlowAdvance.advance   for coupled flow
       │   │   │   └── IFlowAlgorithm.step
       │   │   └── UserEquations.solve   after turbulence
       │   └── _check_convergence        SIMPLE residual control
       ├── PostProcessor.record          add diagnostics
       ├── ISnapshotWriter.write         at scheduled times
       ├── yield StepResult              resume for the next step or exit
       └── ISnapshotWriter.finish        once after the loop

``Simulation.step`` stores the new ``SimulationState`` once, after the
convergence check. ``PostProcessor.record`` adds diagnostics to the
``StepResult`` passed to the writer and caller. If the caller breaks out
of the iterator, see :doc:`../../user_guide/troubleshooting` for VTK export.

The two advance classes live in ``runner/_advance.py``. For coupled flow,
``AfterPressureEquations.apply`` in ``runner/_equations.py`` runs inside
the algorithm after pressure correction. For an equations-only case,
``CaseAdvance.advance`` runs that stage directly.

Differentiable flow
-------------------

Both solve paths use ``FlowInputs.bind`` in ``runner/_flow_inputs.py``.
It validates the parameters, applies the boundary values and builds fresh
velocity, pressure, flux and viscosity fields for each solve or replay.

In ``runner/flow_problem.py``, ``FlowProblem.solve`` selects the differentiation
mode and evaluates any requested forces on the returned fields.

* ``unrolled`` calls ``_solve_unrolled`` and then ``FlowAdvance.advance``.
  This path keeps the supplied viscosity, checks convergence and can
  propagate gradients to the initial fields.
* ``adjoint`` calls ``_solve_fixed_point``. Its ``as_fixed_point`` adapter
  detaches the initial guesses before binding the inputs for SIMPLE.
  Rebuilding viscosity from the parameter tensor preserves the direct
  dependence of forces on viscosity.

See :doc:`../../user_guide/differentiation` for the inputs and stopping
rules and :doc:`../../api_reference/differentiation` for adapter interfaces.
