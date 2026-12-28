.. _user-convergence:

Solvers and convergence
=======================

Choose solver tolerances for each linear system. To end a SIMPLE run
or a PIMPLE outer loop early, configure a separate ``residualControl``
on the coupling algorithm. Tightening a single pressure solve does
not set a stopping rule for the whole run.

Linear solvers are keyed by field name under ``fvSolution.solvers``. SIMPLE
uses the regular pressure entry, ``p``. PISO and PIMPLE can select ``pFinal``
for the last pressure correction. If it is absent, they use ``p``. The same
naming convention applies to ``p_rgh`` in buoyant cases. See the
:doc:`../../api_reference/solvers` for solver selection from Python.

Linear solver tolerances
~~~~~~~~~~~~~~~~~~~~~~~~

``tolerance`` and ``relTol`` belong to each entry in ``fvSolution.solvers``.
The defaults are ``tolerance: 1.0e-6`` and ``relTol: 0``.
The default ``normType`` is ``l1``. Krylov, GAMG, smoothSolver, and PyAMG
report the normalized residual ``||b - A x|| / normFactor``. The factor uses
the same norm of ``|A x - A x_bar| + |b - A x_bar|``, with a small positive
floor. Here ``x_bar`` is the mean initial solution extended over the cells.
With ``l1``, this follows OpenFOAM's scaled L1 residual definition.

Each component converges when its residual is below ``tolerance`` or below
``relTol`` times its initial residual. Set ``relTol: 0`` to use only the
absolute criterion. ``maxIter`` limits the solve. Reaching the limit without
meeting a tolerance is reported as non-convergence.

PCG, PBiCG and PBiCGStab continue until ``minIter`` even if a nonzero
residual already meets a tolerance. A zero residual ends the iteration
immediately, even at the initial guess, because no search direction remains.

PyAMG measures the true residual after each V-cycle and reports the actual
cycle count. An initial guess already within tolerance requires no cycles.
The implicit-adjoint transpose solve uses the configured norm and tolerances
as well.

Residuals by connected region
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For pressure and potential Poisson solves, the built-in solvers normalize
the residual within each connected region. Every region must meet the
absolute tolerance or its own relative tolerance. The reported initial and
final residuals are the largest values across regions. These maxima can
come from different regions. Coupled-flow residual control uses the field
summary.

To inspect individual pressure solves, add the following settings to
the case. Use ``p_rgh`` for a case that solves reduced pressure.

.. code-block:: yaml

   simulator:
     post_processing:
       solverInfo:
         fields: [p]
         writeInterval: 1
         regionResiduals: true

This adds ``region_residuals.csv`` beside ``solver_info.csv``. The option
defaults to false. Both reports respect the same field selection, write
interval and final step. The regional report keeps each solve separately.

* ``step`` and ``time`` identify the completed step.
* ``solve_id`` indexes the original ``StepResult.records`` from zero, before
  filtering by ``field``. Repeated pressure corrections have different IDs.
* ``region_id`` is the zero-based connected component within ``grid_id``.
  A connected grid has just region 0. A remesh starts a new set of labels,
  even if the number of regions stays the same.
* ``initial``, ``final`` and ``converged`` report that region's normalized
  residuals and tolerance check. All regions share the solver iterations.

To inspect a scalar pressure solve in a ``StepResult``, read
``step.records[solve_id].performance.components[0].regions``. Solves with no
regional records return an empty tuple and contribute no rows.

Coupled-flow residual control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``residualControl`` belongs to the ``SIMPLE`` or ``PIMPLE`` block. It checks
the initial residual of the latest solve for each listed field, using the
same normalization as the linear solver. For vector and tensor fields, the
reported residual is the maximum across components.

Use a number for an absolute tolerance. This excerpt belongs inside
``SIMPLE`` or ``PIMPLE``.

.. code-block:: yaml

   residualControl:
     p: 1.0e-5
     U:
       tolerance: 1.0e-5
       relTol: 0.01

Every listed field must meet either its absolute tolerance or its relative
tolerance. Relative tolerances use the first iteration of the SIMPLE run or
PIMPLE time step as the baseline. Set ``relTol: 0`` to disable them.

For SIMPLE, convergence ends the run. For PIMPLE, it ends the outer-corrector
loop for the current time step, with one final outer iteration after early
convergence. The simulation continues to the next time step.

For sensitivities, check the absolute tolerance of each differentiated
linear solve. See :doc:`../differentiation` for the requirements of
implicit differentiation.
