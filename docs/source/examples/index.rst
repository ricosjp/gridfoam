.. _examples:

Examples
========

Choose a case by its physics and grid. See :doc:`../user_guide/running_cases`
for device selection, output and when to use a script. Run the commands
from the repository root.

Flow and heat transfer
----------------------

Each row names a directory under ``examples/``. Its ``gridfoam/case.yaml``
contains the settings. Run ``gridfoam/run.py`` as a module, replacing
``cavity`` with the directory of interest.

.. code-block:: console

   $ uv run python -m examples.cavity.gridfoam.run

.. list-table::
   :header-rows: 1
   :widths: 30 34 18 18

   * - Directory
     - Problem
     - Algorithm
     - Grid
   * - ``cavity``
     - Lid-driven flow
     - PISO
     - Uniform
   * - ``cavity_with_baffle``
     - Cavity with an immersed baffle
     - PISO
     - Uniform
   * - ``hagen_poiseuille``
     - Pressure-driven channel
     - PISO
     - Uniform
   * - ``conduction``
     - Wall conduction without buoyancy
     - SIMPLE
     - Uniform
   * - ``heated_cavity``
     - Natural convection
     - SIMPLE
     - Uniform
   * - ``cylinder``
     - Flow past a cylinder
     - PIMPLE
     - Refined
   * - ``ahmed_body``
     - Laminar flow around an Ahmed body
     - SIMPLE
     - Refined
   * - ``motorBike_laminar``
     - Laminar flow around a motorbike
     - SIMPLE
     - Refined
   * - ``ahmed_body_rans``
     - Turbulent Ahmed body flow
     - SIMPLE
     - Refined
   * - ``motorBike_rans``
     - Turbulent motorbike flow
     - SIMPLE
     - Refined

Start with the uniform cavity to check your installation. The external
flow cases with local refinement can require substantially more time
and memory.

Some flow examples include an ``openfoam/Allrun`` companion. When that file
is present and OpenFOAM is configured, run it from the repository root:

.. code-block:: console

   $ ./examples/cavity/openfoam/Allrun

The ``_rans`` examples share their geometry with the laminar examples of the
same body and use ``nu = 1.5e-5`` with ``kOmegaSST``, ``kqRWallFunction``,
``omegaWallFunction`` and ``nutkWallFunction`` in both solvers.  Both write
force coefficients: gridfoam to ``gridfoam/outputs/coefficients.csv`` and
OpenFOAM to ``openfoam/postProcessing/forceCoeffs1``.

For numerical comparisons with reference profiles, see :doc:`../validations/index`.
The heat-transfer-coefficient wall case is documented under
:doc:`../verifications/analytical/wall_htc`.

Extending gridfoam
------------------

``examples/extending`` holds one small example per extension point: a
custom equation, boundary condition, discretization scheme, preconditioner,
turbulence closure, flow algorithm, physics module, region and snapshot
writer. Its ``README.md`` maps each to the layer it plugs into and the call
that receives it, and ``tests/integration/examples`` runs each on a small
grid.

``examples/extending/custom_equation`` reads a YAML case and builds the
grid, then assembles a Poisson equation and its linear solver in Python.
``Runner`` is not used: the manufactured source is part of the equation
class, and ``make_solver`` builds the ``fvSolution`` entry for ``psi``.
The script writes ``solution.png`` and a VTK collection under ``outputs/``.

.. code-block:: console

   $ uv run python -m examples.extending.custom_equation.run

.. _moving-boundaries:

Moving boundaries
-----------------

Both PISO cases translate a square prism along the positive x-axis
and prescribe its velocity at the immersed wall. ``update_ib`` keeps the
background mesh fixed and refines the entire path. ``remesh`` moves the
refined region with the prism and transfers the fields to the new grid.
Run the scripts to apply the motion callbacks before each step.

.. code-block:: console

   $ uv run python -m examples.dynamic_motions.update_ib.run
   $ uv run python -m examples.dynamic_motions.remesh.run

Optimization
------------

Each case under ``examples/optimize/<name>/`` constructs a synthetic
observation and adjusts one parameter to recover it. For example:

.. code-block:: console

   $ uv run python -m examples.optimize.lid_velocity.run

* ``wall_temperature`` recovers the hot-wall temperature from a slab probe.
* ``lid_velocity`` recovers cavity lid speed from a near-lid velocity probe.
* ``inlet_velocity`` recovers inlet speed from a downstream probe.
* ``viscosity`` recovers kinematic viscosity from a channel centerline probe.
* ``inlet_pressure`` recovers inlet pressure from channel speed.
* ``prandtl`` recovers the Prandtl number from a temperature probe.

Each script fails if the recovered value is more than 0.5 % from the value
that produced the observation.

For fixed-grid flow, start with :doc:`../user_guide/differentiation`.
``examples/optimize/simple_from_yaml.py`` estimates viscosity from a YAML
case. To differentiate a converged SIMPLE solution, run the small cavity
example below. It prints the derivatives of the mean x velocity in the
upper half of the cavity with respect to log viscosity and lid speed,
followed by the forward and adjoint iteration counts.

.. code-block:: console

   $ uv run python -m examples.optimize.simple_fixed_point

For heat transfer and equation-term sensitivities, the examples also
provide ``examples/_differentiable.py``. This helper accepts boundary
values, viscosity, Prandtl number and equation-term weights as tensors.
It unrolls SIMPLE and uses an implicit adjoint for each linear solve.
The examples set ``relTol: 0`` so the solvers reach their absolute
tolerance. See :doc:`../verifications/gradients/gradients`.

Sensitivity to equation terms
-----------------------------

The scripts under ``examples/sensitivity/`` scale assembled terms and compare
autograd with central finite differences at unit weights:

.. code-block:: console

   $ uv run python -m examples.sensitivity.outlet_velocity.run
   $ uv run python -m examples.sensitivity.temperature.run

``outlet_velocity`` measures the outlet mean velocity of a pressure-driven
channel. ``temperature`` measures a mean temperature in forced convection.
Their ``operators`` mappings identify the momentum or energy terms being
perturbed.
Each script fails if autograd and the finite differences differ by more
than :math:`10^{-5}` relative; they agree to about :math:`10^{-7}`, the
truncation error of the differences.
