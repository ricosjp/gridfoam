.. _moving-boundaries:

Moving boundaries
=================

Both PISO cases translate a square prism along the positive x-axis
and prescribe its velocity at the immersed wall. ``update_ib`` keeps the
background mesh fixed and refines the entire path. ``remesh`` moves the
refined region with the prism and transfers the fields to the new grid.
Run the scripts to apply the motion callbacks before each step.

.. code-block:: console

   $ uv run python -m examples.dynamic_motions.update_ib.run
   $ uv run python -m examples.dynamic_motions.remesh.run

.. figure:: /_static/examples/remesh.png
   :alt: Refinement cells following a prism at two times
   :width: 100%

   The orange square travels to the right. Smaller, darker cells follow
   it in the remeshed case. The two views show the same part of the domain.

Inspect the grid
----------------

Both CPU runs take 20 steps of 0.01 s. Look in each case’s
``outputs/snapshots/`` directory. Match the grid identifier of a field
snapshot to the corresponding grid file when reading a remeshed case.
Compare cell sizes near the starting and ending positions.

The prism moves at 1.5 while the incoming stream travels at 1.0.
The :doc:`moving wall check <../verifications/consistency/moving_wall>`
matches the two speeds so that any net load indicates a numerical error.
It measures fluxes and loads after each grid update and again after PISO.
