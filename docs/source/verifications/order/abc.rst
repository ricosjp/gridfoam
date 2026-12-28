Three-dimensional periodic flow
===============================

Check all three velocity components and pressure in an unsteady periodic
cube. The measured orders from 8 to 16 cells per axis are 2.15 for
velocity and 2.74 for pressure.

Results
-------

.. csv-table::
   :file: /_static/verifications/order/abc/convergence.csv
   :header-rows: 1

.. figure:: /_static/verifications/order/abc/convergence.png
   :width: 100%
   :align: center
   :alt: Velocity and mean-free pressure errors as the cube is refined

   The dotted line gives the second-order slope. Smaller cells are on the left.

Setup
-----

The Arnold–Beltrami–Childress (ABC) field with unit coefficients is

.. math::

   \mathbf{u}=e^{-\nu t}
   (\sin z + \cos y,\ \sin x + \cos z,\ \sin y + \cos x),
   \qquad p=-|\mathbf{u}|^2/2.

The field is divergence free, and its curl equals the velocity. The
pressure gradient cancels convection. PISO with ``backward`` advances
the periodic cube :math:`[0,2\pi]^3` to :math:`t=0.25` at :math:`\nu=0.1`.
Use N steps on an :math:`N^3` mesh. Remove the mean pressure difference
before computing the RMS error. The velocity error uses the vector norm.
Both observed orders must exceed 1.5 between the coarsest and finest grids.

Limitations
-----------

Space and time are refined together. These rates describe this sequence
of grids. See :doc:`temporal_order` to isolate time integration.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.order.abc.run
