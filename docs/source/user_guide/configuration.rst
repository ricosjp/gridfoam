.. _user-configuration:

Configuration
=============

A case is a YAML file describing the mesh, fields, numerical methods, and
output. Start with a working case from ``examples/`` or ``assets/`` and change
one part at a time. The runner validates the file as
:class:`~gridfoam.meta.config.GridfoamConfig` before building the mesh.

Paths inside the YAML are relative to the working directory. Run bundled
cases from the repository root so that geometry and output paths resolve as
intended.

Find the setting you need
-------------------------

The two main blocks are ``fluxel`` and ``simulator``:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Setting
     - Purpose
   * - ``fluxel``
     - Domain bounds, mesh resolution, refinement, and immersed geometry.
   * - ``simulator.device``
     - ``cpu`` or ``cuda``; choose a device supported by your installation.
   * - ``simulator.control``
     - Time step, end time, output schedule, and floating-point precision.
   * - ``simulator.conditions``
     - Initial values, physical dimensions, and boundary conditions for each field.
   * - ``simulator.properties``
     - Flow properties, turbulence, and optional heat-transfer models.
   * - ``simulator.fvSchemes``
     - Discretization methods for derivatives, convection, and diffusion.
   * - ``simulator.fvSolution``
     - Pressure–velocity coupling, linear solvers, and relaxation.

``simulator.application`` defaults to ``incompressibleFlow``. An
``equations`` application instead runs the scalar equations listed under
``simulator.equations`` and has no pressure–velocity algorithm.

Some bundled files include a top-level ``version`` entry. The current loader
does not validate this entry or use it to select a schema; accepted settings
are defined by the installed configuration models.

Unknown keys in the coupling algorithm, solver settings, relaxation
factors and output settings are rejected during validation. Use
``PIMPLE.nOuterCorrectors`` for outer iterations and
``control.output.overwrite_file`` for output replacement. Top-level
helper variables for YAML anchors are still accepted.

Set the run duration and output
-------------------------------

For PISO and PIMPLE, ``deltaT`` is the time-step size and ``endTime`` is the
simulation end time. SIMPLE uses iteration counts: set ``deltaT: 1.0`` and
an integer ``endTime``.

With ``writeControl: timeStep``, ``writeInterval`` is a positive integer
number of steps. ``runTime`` schedules output by simulation time;
``adjustableRunTime`` also shortens steps to land on the write times.
The runner writes the final state when the run ends or SIMPLE converges.

Set the output destination under ``simulator.control.output``. Change
``output_dir`` when you want to keep separate runs. If ``overwrite_file`` is
false, the runner rejects an existing output series before starting.

For adaptive transient flow stepping, set ``adjustTimeStep: true`` and
provide ``maxCo``. Otherwise the runner uses ``deltaT``, shortening the final
step if needed to reach ``endTime``.

Define fields and boundaries
----------------------------

Use numbers for scalar fields, three-element lists for vectors, and nested
lists for tensors. For example, scalar pressure uses ``internal: 0.0``;
velocity uses ``internal: [0.0, 0.0, 0.0]``. A one-element list such as
``[0.0]`` is not a scalar.

Each boundary entry has a type and a ``patches`` list. Domain patch names
include ``domain:xMinus`` and ``domain:xPlus``; aliases such as ``x_minus``
and ``x_plus`` are also accepted. Immersed surfaces can use custom names.

Choose the condition that represents the physical boundary:

* ``fixedValue`` prescribes a value on both inflow and outflow.
* ``zeroGradient`` uses the adjacent cell value at the boundary.
* ``fixedGradient`` extrapolates from the adjacent cell using a prescribed
  normal gradient. On an immersed wall the gradient is normal to the wall;
  each cut face takes its component along the face axis.
* ``inletOutlet`` prescribes a value on reverse inflow and uses zero gradient
  on outflow.

For axis-projected immersed boundaries, a fixed-value face sufficiently close
to a cell center constrains that cell directly. The algorithms preserve the
value during velocity and pressure updates. This requires no extra YAML
setting; see :ref:`architecture-data-contracts` for the geometric criterion
and accuracy limits.

Choose the coupling algorithm
-----------------------------

For incompressible flow, include exactly one of ``SIMPLE``, ``PISO``, or
``PIMPLE`` under ``fvSolution``. SIMPLE advances a steady iteration. PISO
advances a transient step with pressure correctors. PIMPLE adds outer
iterations within each transient step.

SIMPLE and PIMPLE accept ``consistent: true`` for SIMPLEC coupling. PISO does
not have this option. ``potentialFlow`` enables optional potential-flow
initialization, and ``adjustPhi`` controls the associated continuity-flux
adjustment.

An immersed wall may split the pressure equation into disconnected regions.
Only uncut internal faces and periodic connections join cells. Each region
with a fixed pressure face or a pressure fixed directly on a cell already
has a pressure level. If the entire case lacks a fixed pressure, supply
``pRefCell`` and ``pRefValue``. They set the level in the selected cell's
region. The solver sets a zero reference at the lowest numbered cell of
each remaining unanchored region and reports those cells in the log.
The same rule applies to ``PhiRefCell`` and ``PhiRefValue`` for potential flow.
Pressure differences between independently pinned regions depend on these
choices. Flux adjustment balances each unanchored region separately.

During potential-flow initialization the boundary conditions of ``Phi``
determine which regions need flux adjustment. When you specify ``Phi``
explicitly, a fixed pressure outlet alone cannot balance a region with
zero potential gradient on every face. Supply compatible boundary fluxes
or an adjustable outlet with positive outflow in that region.

Set ``absoluteFluxTolerance`` in ``SIMPLE``, ``PISO``, ``PIMPLE`` or
``potentialFlow`` to specify the absolute net volume flux allowed in each
region (default ``1e-18`` in volume per time, m³/s in SI). Set it to zero
for purely relative and roundoff checks. The relative limit is ``1e-8``
times the region's own total flux magnitude, with an allowance for floating
point precision. Flow in a disconnected region never raises this limit.

Linear solvers are keyed by field name under ``fvSolution.solvers``. SIMPLE
uses the regular pressure entry, ``p``. PISO and PIMPLE can select ``pFinal``
for the last pressure correction; if it is absent, they use ``p``. The same
naming convention applies to ``p_rgh`` in buoyant cases. See the
:doc:`../api_reference/solvers` for solver selection from Python.

Choose discretization schemes
-----------------------------

Each ``fvSchemes`` dictionary contains a ``default`` and optional entries for
particular terms. A named entry takes precedence over ``default``. For
example, ``ddt(U)`` selects the time scheme for velocity. A selected ``none``
entry, or a missing entry without a default, raises an error when that term
is needed.

Copy scheme names from a current case. Common choices include ``Euler`` or
``backward`` for time derivatives, ``Gauss linear`` or ``leastSquares`` for
gradients, and ``Gauss upwind`` for convection. Names are case-sensitive.

Second-order time integration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``backward`` for second-order backward differentiation (BDF2):

.. code-block:: yaml

   simulator:
     fvSchemes:
       ddtSchemes:
         default: backward

This is an excerpt to merge into a complete case. For constant time steps,
BDF2 uses ``(1.5*q_new - 2*q_old + 0.5*q_older) / deltaT``. Its coefficients
also account for unequal consecutive step sizes. The first step uses Euler
because a second previous level is not yet available.

PISO and PIMPLE archive velocity and flux together once per time step,
regardless of the number of correctors. When assembling a transient equation
manually, use ``CellField.store_old_time`` to retain the levels required by
the scheme before advancing the field. The time derivative and flux
correction must use matching histories and step sizes.

Geometry changes that discard history restart with Euler. Repeated remeshing
therefore does not retain second-order time accuracy. The time operators
assume stationary cell volumes between stored levels; they do not include
moving-volume ALE terms or conservative transfer of two old mesh histories.

Discontinuous diffusion coefficients
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When scalar diffusivity jumps between cells, harmonic interpolation combines
the two cell values using their distances from the face:
``(d_O + d_N) / (d_O/gamma_O + d_N/gamma_N)``. This represents materials in
series with a common diffusion flux.

For a diffusivity field named ``gamma`` and a transported field named ``T``:

.. code-block:: yaml

   simulator:
     fvSchemes:
       laplacianSchemes:
         default: Gauss linear corrected
         laplacian(gamma,T): Gauss harmonic corrected

The key includes both field names when diffusivity is a ``CellField``.
For a numeric diffusivity, it uses only the transported field:
``laplacian(T)``. ``Gauss harmonic uncorrected`` omits the explicit geometric
correction.

Harmonic interpolation requires finite, nonnegative scalar diffusivity.
A zero coefficient blocks diffusion through the affected internal face.
Boundary diffusivity uses the adjacent cell value. The scheme does not locate
an interface inside a cell, represent contact resistance, or provide an
anisotropic diffusion model. Check convergence when a material interface
also crosses skewed faces.

Understand convergence
----------------------

There are two separate stopping decisions: when to finish a linear solve,
and when the coupled flow has converged.

Linear solver tolerances
~~~~~~~~~~~~~~~~~~~~~~~~

``tolerance`` and ``relTol`` belong to each entry in ``fvSolution.solvers``.
The default ``normType`` is ``l1``. Krylov, GAMG, smoothSolver, and PyAMG
report the normalized residual ``||b - A x|| / normFactor``. The factor uses
the same norm of ``|A x - A x_bar| + |b - A x_bar|``, with a small positive
floor; ``x_bar`` is the mean initial solution extended over the cells.
With ``l1``, this follows OpenFOAM's scaled L1 residual definition.

Each component converges when its residual is below ``tolerance`` or below
``relTol`` times its initial residual. Set ``relTol: 0`` to use only the
absolute criterion. ``maxIter`` limits the solve; reaching the limit without
meeting a tolerance is reported as non-convergence.

PCG, PBiCG and PBiCGStab continue until ``minIter`` even if a nonzero
residual already meets a tolerance. A zero residual ends the iteration
immediately, even at the initial guess, because no search direction remains.

PyAMG measures the true residual after each V-cycle and reports the actual
cycle count. An initial guess already within tolerance requires no cycles.
The implicit-adjoint transpose solve uses the configured norm and tolerances
as well.

Coupled-flow residual control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``residualControl`` belongs to the ``SIMPLE`` or ``PIMPLE`` block. It checks
the initial residual of the latest solve for each listed field, using the
same normalization as the linear solver. For vector and tensor fields, the
reported residual is the maximum across components.

A number is shorthand for an absolute tolerance. For example:

.. code-block:: yaml

   residualControl:
     p: 1.0e-5
     U:
       tolerance: 1.0e-5
       relTol: 0.01

Every listed field must meet either its absolute tolerance or its relative
tolerance. Relative tolerances use the first iteration of the SIMPLE run or
PIMPLE time step as the baseline; set ``relTol: 0`` to disable them.

For SIMPLE, convergence ends the run. For PIMPLE, it ends the outer-corrector
loop for the current time step, with one final outer iteration after early
convergence. The simulation continues to the next time step.

Residuals by connected region
-----------------------------

For pressure and potential Poisson solves on a disconnected grid, the
built-in solvers normalize the residual within each region. Each region
must meet its absolute tolerance or its own relative tolerance. The
initial and final maxima in the usual solver report can come from
different regions. Coupled-flow residual control still uses the field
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
* ``solve_id`` indexes the original ``RunState.records`` from zero, before
  filtering by ``field``. Repeated pressure corrections have different IDs.
* ``region_id`` is the zero-based connected component within ``grid_id``.
  A connected grid has just region 0. A remesh starts a new set of labels,
  even if the number of regions stays the same.
* ``initial``, ``final`` and ``converged`` report that region's normalized
  residuals and tolerance check. All regions share the solver iterations.

Only solves that report regions produce rows. The programmatic equivalent
for scalar pressure is ``state.records[solve_id].performance.components[0].regions``.

Example and further reading
---------------------------

The cavity case provides a complete starting point. Its control block is:

.. literalinclude:: ../../../examples/cavity/gridfoam/case.yaml
   :language: yaml
   :start-at:   control:
   :end-before:   # system/fvSchemes

* :doc:`running_cases` lists the bundled simulations.
* :doc:`../api_reference/meta` describes the configuration models.
* :doc:`../contributor_guide/extending/configuration` explains how to add an option.
