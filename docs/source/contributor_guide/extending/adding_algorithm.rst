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
momentum prediction, the coupled stages, pressure correction, an optional
after-pressure hook, and turbulence correction. The driver controls how often
this sequence runs. Transient drivers archive old time levels once before the
corrector loops.

``CouplingState`` holds velocity, pressure, flux, viscosity and turbulence.
Every other field lives in its read-only ``fields`` and ``fluxes`` maps under
its OpenFOAM name; stages return a new state through ``with_fields`` and
``with_fluxes`` instead of mutating one.

Add a coupled field
-------------------

Temperature with radiation is one ``ICoupledStage``
(``algorithm/coupling/energy.py``). A passive scalar, a species or another
energy model is another: implement ``solve``, which reads the predicted flow
and returns the state with its fields replaced, and ``archive``, which stores
the old time levels of those fields.

An external force on momentum is an ``IBodyForce``: its ``momentum_source``
enters the predictor and its face form ``flux`` the pressure corrector,
where it balances the pressure gradient face by face. Buoyancy is one
such force, ``BoussinesqBuoyancy``; a Coriolis or a driving pressure
gradient force would be another. Forces add up.

Pass stages in ``coupled`` and forces in ``body_forces`` to
``make_flow_algorithm``. A case setting selects both through the physics
module that owns the field (see :doc:`adding_model`); the algorithm package
builds neither on its own.
Neither ``CouplingState`` nor the drivers change.

Every stage and driver takes one ``SolverContext``: the discretization, the
linear solvers and the term weights of the case. What changes from step to
step travels in the state instead: ``CouplingState.history`` holds the
Crank–Nicolson ``TimeHistory``, and ``state.time_level(time)`` gives the
``TimeLevel`` (step width, local time steps and histories) that equation
solves read. The time archive advances the history of each unknown it
archived, once per step; a stage that archives its own unknown needs no extra
code. Histories of fields archived elsewhere, such as user scalars, are
advanced by their owner. The pressure
settings that tell the drivers apart (number of correctors, pressure
relaxation, ``ddtCorr``, SIMPLEC and its floor, final-solver policy) are one
``PressureOptions`` value; a new driver adds a factory next to
``for_simple``, ``for_piso`` and ``for_pimple``.

Place shared stages in ``algorithm/coupling/`` and pressure or flux helpers
in ``algorithm/support/``. Keep loop counts, final-iteration decisions, and
convergence policy in the driver that owns them.

Add a driver
------------

#. Define its configuration in ``meta/config/fvsolution.py`` and update the
   top-level validation if it introduces another coupling choice. Set the
   ``steady`` class attribute: ``FvSolutionConfig.steady`` reads it, and the
   runner uses that one property to decide time control, ``localEuler``
   checks and whether a step carries ``dt``.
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
