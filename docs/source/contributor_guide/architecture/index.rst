.. _architecture:

Architecture
============

gridfoam separates the data used by a simulation from the numerical operations
that update it. Grids and fields hold geometry and physical values; operators
assemble equations; physical models and coupling algorithms decide which
equations to solve. The runner connects these parts to a YAML case and output.

Following a case through the API
--------------------------------

Start in ``runner/runner.py``. Each indentation below is one call deeper.
The case owns its state. The numerical step returns a new state and solve
records, and the runner handles observations and output.

.. code-block:: text

   Runner.from_config
   └── load_case                         read and validate settings
   Runner.prepare
   ├── CaseMesh.from_config              build the grid
   ├── create_fields                     attach boundary conditions
   ├── Simulation.create                 bind the selected modules
   └── start_models                      initialize fields and algorithms
   Runner.run
   └── Runner.iterate
       ├── Simulation.step
       │   ├── CaseAdvance.advance       schedule scalar equations
       │   │   ├── UserEquations.archive
       │   │   ├── UserEquations.solve   before momentum
       │   │   ├── FlowAdvance.advance   if a flow algorithm is present
       │   │   │   └── IFlowAlgorithm.step
       │   │   └── UserEquations.solve   after turbulence
       │   └── _check_convergence        SIMPLE residual control
       ├── observer.record
       └── ISnapshotWriter.write         at configured output times

The two advance classes live in ``runner/_advance.py``. For coupled flow,
``AfterPressureEquations.apply`` in ``runner/_equations.py`` runs inside
the algorithm after pressure correction. For an equations-only case,
``CaseAdvance.advance`` runs that stage directly.

Differentiable flow
-------------------

In ``runner/flow_problem.py``, follow ``FlowProblem.solve`` to ``_solve``
and then ``FlowAdvance.advance``. This path keeps the supplied viscosity
and performs its own convergence checks. The fixed-point adjoint has a
separate entry point, ``FlowProblem.solve_fixed_point``.

For a Python entry point, see :doc:`../../api_reference/runner`. To change
an implementation, first find its owning package, then check the shared data
contracts and dependency rules below.

.. toctree::
   :maxdepth: 1

   packages
   data_contracts
   guidelines
