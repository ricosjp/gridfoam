.. _user-running-cases:

Running cases
=============

The ``examples/`` directory contains complete cases and Python scripts that
run them. Start from the repository root. Each case's YAML sets its device,
mesh, numerical methods, and output directory.

Choose a device
---------------

Install one PyTorch extra: ``cpu``, ``cu118``, or ``cu124``. For example:

.. code-block:: console

   $ uv sync --extra cu124 --group dev

Use a CUDA extra that matches your environment, and set
``simulator.device: cuda`` in the case. For CPU, install the ``cpu`` extra
and set ``simulator.device: cpu``. Several bundled cases select CUDA,
including the small cavity; installing CPU dependencies alone does not
change a case's device setting.

Flow and heat transfer
----------------------

Each case below has a ``gridfoam/case.yaml`` and a ``gridfoam/run.py``.
For example, run the cavity with:

.. code-block:: console

   $ uv run python -m examples.cavity.gridfoam.run

Replace ``cavity`` with the directory name in the table. You can also run
these cases directly with ``uv run python -m gridfoam.runner PATH_TO_CASE``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Directory under ``examples/``
     - What it demonstrates
   * - ``cavity``
     - A lid-driven cavity without an immersed body; a useful first case.
   * - ``cavity_with_baffle``
     - Cavity flow around an immersed surface supplied as an STL file.
   * - ``hagen_poiseuille``
     - Pressure-driven channel flow.
   * - ``conduction``
     - Heat conduction.
   * - ``heated_cavity``
     - Buoyancy-driven flow and heat transfer.
   * - ``cylinder``
     - External flow around a cylinder.
   * - ``ahmed_body``
     - External flow around an Ahmed body.
   * - ``motorBike_laminar``
     - Laminar external flow around a motorbike geometry.
   * - ``ahmed_body_rans``
     - The Ahmed body at :math:`Re \approx 2.8\times10^6` with ``kOmegaSST``
       and wall functions.
   * - ``motorBike_rans``
     - The motorbike with ``kOmegaSST`` and wall functions, as in the
       OpenFOAM ``motorBike`` tutorial.

External-flow cases use larger geometries and may take substantially longer
than the cavity. Check the mesh resolution and run duration before starting.

Sensitivity analysis and optimization
-------------------------------------

These examples use simulation gradients to measure sensitivity or adjust a
parameter. Run their Python scripts, which contain the objective and gradient
or optimization workflow:

.. code-block:: console

   $ uv run python -m examples.sensitivity.outlet_velocity.run
   $ uv run python -m examples.optimize.lid_velocity.run

Additional optimization cases under ``examples/optimize/`` vary inlet velocity,
inlet pressure, viscosity, wall temperature, and the Prandtl number. Each has
its own ``case.yaml`` and ``run.py``. The ``examples/sensitivity/temperature``
case demonstrates a temperature sensitivity calculation.

Custom equation and solver
--------------------------

``examples/extending/custom_equation`` shows the pieces below ``Runner``.
The YAML file still describes the mesh, schemes, boundary conditions and
linear solver. The script builds the grid, assembles a Poisson equation,
and constructs that solver with ``make_solver``. It then writes
``solution.png`` and a VTK collection under ``outputs/``:

.. code-block:: console

   $ uv run python -m examples.extending.custom_equation.run

Moving immersed boundaries
--------------------------

The scripts under ``examples/dynamic_motions/`` move a square prism along the
positive x-axis. Both use ``fluxel.motion: dynamic`` and prescribe the body's
velocity at the immersed wall.

.. code-block:: console

   $ uv run python -m examples.dynamic_motions.update_ib.run
   $ uv run python -m examples.dynamic_motions.remesh.run

``update_ib`` keeps the mesh fixed and updates the immersed geometry before
each PISO step. Its refined corridor covers the body's path. ``remesh`` moves
the refined region with the body and transfers the fields to the new mesh.
Use these scripts to retain the motion hooks when running the cases.

Find the output
---------------

``simulator.control.output.output_dir`` sets the destination. The runner saves
field snapshots at the configured write intervals and converts them to VTK
after the run completes. Analysis and plotting scripts are separate from the
solver run; building the documentation does not run the examples.

To create a case of your own, copy a YAML file from ``assets/`` or an example
directory and follow :doc:`configuration`.
