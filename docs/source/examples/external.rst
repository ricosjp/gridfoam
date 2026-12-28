External flow and forces
========================

These refined 3-D examples require more memory than the uniform cavity.
Select a device in each ``gridfoam/case.yaml`` and inspect the saved
fields alongside ``gridfoam/outputs/coefficients.csv``.

Cylinder wake
-------------

.. code-block:: console

   $ uv run python -m examples.cylinder.gridfoam.run

.. figure:: /_static/examples/cylinder.png
   :alt: Opposite signs of spanwise vorticity behind a cylinder and an oscillating lift history
   :width: 100%

   The upper panel estimates spanwise vorticity by differencing cell
   velocities just above the midplane. The lower panel shows the force
   on the full cylinder over 3000 PIMPLE steps.

Compare the startup transient with the last few lift cycles. Try a
smaller time step and sample at the same physical times. The
:doc:`shedding benchmark <../validations/flow/cylinder_shedding>` uses a
separate two-dimensional domain and measures frequency over complete
periods. The force amplitudes depend on the domain and resolution.

Ahmed body
----------

.. code-block:: console

   $ uv run python -m examples.ahmed_body.gridfoam.run
   $ uv run python -m examples.ahmed_body_rans.gridfoam.run

.. figure:: /_static/examples/ahmed_body_rans.png
   :alt: Slower flow in the wake and high pressure at the front of the Ahmed body
   :width: 100%

   SST solution at iteration 500. Nearest cells on the center plane
   show the wake deficit and kinematic pressure relative to the outlet.
   Colors saturate at the ends of each scale.

Inspect the rear slant and the size of the low-speed region downstream.
The :doc:`drag comparison <../validations/flow/ahmed_body>` reports a
large discrepancy with the wind-tunnel measurement even though the
coefficient changes little near the end of the run.

Motorbike
---------

.. code-block:: console

   $ uv run python -m examples.motorBike_laminar.gridfoam.run
   $ uv run python -m examples.motorBike_rans.gridfoam.run

.. figure:: /_static/readme/motorbike_flow.webp
   :alt: Flow visualization around the motorbike and rider
   :width: 100%

   Look for changes in the wake behind the rider. Check the mesh near
   the body before attributing a difference to the turbulence model.

Comparing runs
--------------

Both body geometries use SIMPLE. The ``_rans`` cases share the geometry
with their laminar counterparts and use ``nu = 1.5e-5`` with ``kOmegaSST``,
``kqRWallFunction``, ``omegaWallFunction`` and ``nutkWallFunction``.
Check viscosity and reference area before comparing coefficients. For
a companion OpenFOAM run, look under ``openfoam/postProcessing/forceCoeffs1``.
