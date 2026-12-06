.. _examples:

Examples
========

The cases under ``examples/`` demonstrate complete simulation, optimization,
and sensitivity workflows. Run all commands from the repository root. Check
``simulator.device`` in each YAML file against your installation; see
:doc:`../user_guide/running_cases` for device selection and output settings.

Flow and heat transfer
----------------------

Each case below has a ``gridfoam/case.yaml`` and a ``gridfoam/run.py``. For
example:

.. code-block:: console

   $ uv run python -m examples.cavity.gridfoam.run

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Directory
     - Demonstration
   * - ``cavity``
     - Lid-driven cavity.
   * - ``cavity_with_baffle``
     - Cavity with an immersed baffle.
   * - ``hagen_poiseuille``
     - Pressure-driven channel flow.
   * - ``cylinder``
     - Flow past a cylinder.
   * - ``ahmed_body``
     - External flow around an Ahmed body.
   * - ``motorBike_laminar``
     - Laminar flow around a motorbike geometry.
   * - ``ahmed_body_rans``
     - Turbulent (``kOmegaSST``) flow around the Ahmed body, in air.
   * - ``motorBike_rans``
     - Turbulent (``kOmegaSST``) flow around the motorbike, in air.
   * - ``conduction``
     - Steady wall conduction with buoyancy disabled.
   * - ``heated_cavity``
     - Natural convection in a differentially heated cavity.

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
custom equation, boundary condition, discretisation scheme, preconditioner,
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

Moving boundaries
-----------------

``dynamic_motions/update_ib`` translates a prism on a fixed mesh.
``dynamic_motions/remesh`` also moves the refined region with the body.
Run their scripts to include the motion callbacks:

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
* ``viscosity`` recovers kinematic viscosity from a channel centreline probe.
* ``inlet_pressure`` recovers inlet pressure from channel speed.
* ``prandtl`` recovers the Prandtl number from a temperature probe.

Each script fails if the recovered value is more than 0.5 % from the value
that produced the observation.

The shared ``examples/_differentiable.py`` helper accepts boundary values,
viscosity, Prandtl number, and equation-term weights as tensor inputs. It
unrolls a fixed number of SIMPLE iterations and differentiates each linear
solve with an implicit adjoint.
The adjoint treats every linear solve as exact, so the gradient matches the
computed result only when the linear solvers converge tightly. The example
cases therefore use ``tolerance: 1.0e-12`` with ``relTol: 0``. With a loose
``relTol`` such as 0.1, the gradient can be tens of percent off (see
:doc:`../verifications/gradients/gradients`).

``examples/optimize/simple_from_yaml.py`` demonstrates viscosity estimation
from a YAML case. ``examples/optimize/simple_fixed_point.py`` demonstrates
a converged fixed-point adjoint instead. For the reusable Python interfaces,
see :doc:`../api_reference/runner` and :doc:`../api_reference/algorithms`.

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
