.. _examples:

Examples
========

Start with the :doc:`lid-driven cavity <getting_started>` to check a
new installation. Each guide shows what to run, what to look for in the
output and which setting to change next.

.. list-table::
   :header-rows: 1
   :widths: 31 43 26

   * - Guide
     - What to inspect
     - Work involved
   * - :doc:`getting_started`
     - Velocity and circulation in a small cavity
     - 100 PISO steps
   * - :doc:`flow`
     - A baffle, a channel, conduction or buoyant flow
     - Uniform grids
   * - :doc:`external`
     - Wakes and loads on immersed bodies
     - Refined 3-D grids
   * - :doc:`moving`
     - What moves when the grid changes
     - 20 CPU steps
   * - :doc:`differentiable`
     - A fitted parameter or the effect of an equation term
     - Repeated small solves
   * - :doc:`extending`
     - A custom equation or another extension point
     - Python on a small grid

Run commands from the repository root. The ``gridfoam/case.yaml`` examples
select CUDA by default. To run on CPU, change ``simulator.device`` to
``cpu`` before starting. See :doc:`../user_guide/running_cases` for
installation options, output files and how to load snapshots.

For evidence about accuracy, see :doc:`../verifications/index` for tests
against known solutions and :doc:`../validations/index` for comparisons
with published results.

.. toctree::
   :hidden:

   getting_started
   flow
   external
   moving
   differentiable
   extending
