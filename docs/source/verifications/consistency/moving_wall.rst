Fluxes and loads after moving a wall
====================================

A square prism travelling with a uniform stream should leave the velocity
unchanged and experience zero net force. Both grid update methods preserve
this state to round-off through 20 moves and PISO steps. Every pressure
correction converges.

The immersed wall separates the interior from the outlet. The outlet fixes
pressure only in the exterior, so the solver must set a separate
:doc:`pressure reference <../../user_guide/configuration/methods>` inside.

Results
-------

.. csv-table::
   :file: /_static/verifications/consistency/moving_wall/motion.csv
   :header-rows: 1

.. figure:: /_static/verifications/consistency/moving_wall/motion.png
   :width: 100%
   :align: center
   :alt: Divergence and streamwise force after transfer and after PISO for both grid updates

   Each column samples the same 20 displacements. The left column shows
   the transferred fields and rebuilt fluxes. The right column shows the
   result after velocity and pressure correction. Both columns share the
   same scales. The force fluctuations are of order 1e-16.

Setup
-----

Use the two :ref:`moving-boundaries` configurations and match the wall
speed to the unit inlet speed. Call ``Simulation.remesh`` at displacements
from 0.01 to 0.20 in steps of 0.01. Sample the fields immediately after
each move and again after ``Simulation.step``. Carry the corrected fields
into the next move.

At each stage, record the largest absolute velocity-component error and
finite-volume flux divergence. Integrate both sides of the immersed wall.
Peak load is the largest absolute streamwise or transverse force. Max jump
is the largest change in either force component between successive moves
at the same stage. Every metric must stay below 1e-7.

Limitations
-----------

Matching the speeds isolates spurious loads in a uniform flow. This case
does not check drag when the wall moves relative to the fluid. See
:doc:`remesh_transfer` for transfer of nonuniform fields.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.consistency.moving_wall.run
