Lid-driven cavity
=================

Follow :doc:`../user_guide/quickstart` to select the CPU or CUDA
installation and device. Run this case before trying a larger grid.

.. code-block:: console

   $ uv run python -m examples.cavity.gridfoam.run

.. figure:: /_static/examples/cavity.png
   :alt: Clockwise circulation below the moving lid with peak speed near the top
   :align: center
   :width: 75%

   Speed and streamlines after 100 PISO steps. The lid moves to the
   right. Look for a return flow towards the left below the vortex.

Inspect the result
------------------

Open the velocity field ``U`` in ``examples/cavity/gridfoam/outputs/``.
The last snapshot is at 0.5 s. To redraw this figure from your run, use

.. code-block:: console

   $ uv run python docs/plot_examples.py cavity

The unit lid speed, side length 0.1 and kinematic viscosity 0.01 give
Re = 10. The grid has 20 cells per side. This is a transient calculation.
The :doc:`Ghia comparison <../validations/flow/ghia_cavity>` uses
steady SIMPLE at Re = 100 with 41 cells per side.

Try a change
------------

Save the original result before rerunning the case. Reduce ``deltaT`` in
``examples/cavity/gridfoam/case.yaml`` from 0.005 to 0.0025 and compare
the two solutions at 0.5 s. To change the geometry while keeping the
outer walls, try the :doc:`baffle case <flow>`.

Some examples also provide an OpenFOAM case. With OpenFOAM configured,
run the companion script from the repository root.

.. code-block:: console

   $ ./examples/cavity/openfoam/Allrun
