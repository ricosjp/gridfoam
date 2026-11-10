.. _contributor-adding-algorithm:

Adding or changing an algorithm
===============================

A flow algorithm defines the order of momentum, heat, pressure, and turbulence
updates. Reuse the finite-volume operators and physical models for the
calculations themselves.

Start from the shared workflow
------------------------------

The drivers in ``gridfoam.algorithm`` implement ``IFlowAlgorithm``. A step
takes a ``CouplingState`` and ``StepTime`` and returns an ``AlgorithmResult``
containing the updated state, solve records, and convergence information.

``CouplingIteration`` runs the shared stages in this order: viscosity,
momentum prediction, energy, pressure correction, an optional after-pressure
hook, and turbulence correction. The driver controls how often this sequence
runs. Transient drivers archive old time levels once before the corrector
loops.

Place shared stages in ``algorithm/coupling/`` and pressure or flux helpers
in ``algorithm/support/``. Keep loop counts, final-iteration decisions, and
convergence policy in the driver that owns them.

Add a driver
------------

#. Define its configuration in ``meta/config/fvsolution.py`` and update the
   top-level validation if it introduces another coupling choice.
#. Implement ``IFlowAlgorithm`` under ``algorithm/``, using the existing
   coupling stages where their behavior matches.
#. Add construction to ``algorithm/factory.py``.
#. Check how ``runner.Simulation`` advances the new driver and decides when
   a run has converged.
#. Add tests for configuration, step ordering, and a complete small case.

Preserve pressure and history behavior
--------------------------------------

Solver selection must distinguish ordinary and final corrections. SIMPLE
uses the regular pressure solver. Transient algorithms request the final
entry only when their correction policy calls for it; ``SolverProvider``
handles the fallback when that entry is absent.

Assemble explicit sources before applying fixed-cell constraints. Keep the
pressure-free momentum matrix for pressure correction, and retain the
unconstrained pressure matrix for flux reconstruction. Reapply prescribed
immersed cell values after explicit field updates. See
:ref:`architecture-data-contracts` for the details.

Check the result
----------------

Use small deterministic cases to check corrector counts, all-Neumann pressure
references, final flux continuity, residual stopping, and transient history.
Verify solve records as well as fields: diagnostics and convergence decisions
read those records. Changes to shared stages should be exercised through
SIMPLE, PISO, and PIMPLE.
