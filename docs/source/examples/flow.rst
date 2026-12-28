Flow and heat transfer
======================

These examples use uniform meshes. Choose one, select a device in its
``gridfoam/case.yaml`` and inspect the fields in ``gridfoam/outputs/``.

Natural convection
------------------

.. code-block:: console

   $ uv run python -m examples.heated_cavity.gridfoam.run

.. figure:: /_static/examples/heated_cavity.png
   :alt: Rising warm fluid on the left and descending cold fluid on the right
   :align: center
   :width: 75%

   At Ra = 1000 the circulation bends the temperature contours. The
   32 × 32 CPU run reached residual control at iteration 515.

Inspect ``T`` and ``U`` together. The hot wall is on the left, so warm
fluid rises there. SIMPLE stops when the residual targets are reached
or after 1000 iterations. Check which condition ended your run.
The :doc:`heated cavity comparison <../validations/heat/heated_cavity>`
increases gravity to test three Rayleigh numbers. It measures heat
transfer and the positions of both velocity peaks.

Conduction
----------

.. code-block:: console

   $ uv run python -m examples.conduction.gridfoam.run

This 32-cell SIMPLE column sets ``beta`` to zero. Look for a linear
temperature profile and vanishing velocity. Compare
:doc:`fixed wall temperatures <../verifications/analytical/conduction>`
with a :doc:`wall heat-transfer coefficient <../verifications/analytical/wall_htc>`.

Pressure-driven channel
-----------------------

.. code-block:: console

   $ uv run python -m examples.hagen_poiseuille.gridfoam.run

Plot streamwise velocity across the 40 × 16 channel. PISO adjusts the
time step to limit the Courant number. Compare the near-wall velocity
with the peak at mid-height. The :doc:`Poiseuille check
<../verifications/analytical/poiseuille>` isolates the fully developed
profile in a single column.

Cavity with a baffle
--------------------

.. code-block:: console

   $ uv run python -m examples.cavity_with_baffle.gridfoam.run

Compare ``U`` on either side of the immersed baffle with the
:doc:`unobstructed cavity <getting_started>` at the same time. Both use
PISO on a 20 × 20 grid. Check how the internal wall redirects circulation.
