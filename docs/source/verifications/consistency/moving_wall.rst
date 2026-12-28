Fluxes and loads after moving a wall
====================================

When a square prism moves with a uniform stream, translating the mesh
should preserve the velocity and produce zero net load. Both grid updates
preserve this state to round-off immediately after the transfer.

Results
-------

.. csv-table::
   :file: /_static/verifications/consistency/moving_wall/motion.csv
   :header-rows: 1

.. figure:: /_static/verifications/consistency/moving_wall/motion.png
   :width: 100%
   :align: center
   :alt: Peak local divergence and streamwise load at each displacement

   The two zero-load curves overlap. Each sample follows a mesh update.

Setup
-----

Use the two :ref:`moving-boundaries` configurations. Match the wall
speed to the unit inlet speed, then call ``Simulation.remesh`` at
20 successive displacements from 0.01 to 0.20. On each new grid measure
the largest velocity-component error and absolute finite-volume flux
divergence. Integrate both sides of the immersed surface and check the
largest absolute streamwise or transverse load and the largest change
between updates. Every metric must be below 1e-7.

Limitations
-----------

This tests field transfer and the rebuilt flux before the next PISO
solve. In a separate CPU run, advancing this co-moving state with the
example pressure correctors produced nonzero forces and occasional
linear-solver convergence warnings. The transfer result alone cannot
establish force continuity during a transient solve. See also
:doc:`remesh_transfer` for nonuniform fields.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.consistency.moving_wall.run
