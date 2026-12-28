Radiation in an isothermal slab
===============================

The P1 incident radiation approaches the exact profile at order 1.97
on the finest pair of grids.

Results
-------

.. csv-table::
   :file: /_static/verifications/analytical/radiation/slab.csv
   :header-rows: 1

.. figure:: /_static/verifications/analytical/radiation/slab.png
   :width: 100%
   :align: center
   :alt: P1 radiation profile and absolute errors on four grids

   The two ends have zero incident radiation. The maximum lies at the midplane.

Setup
-----

The slab spans :math:`0\le y\le 1` and stays at 300 K. Absorption,
emission and effective scattering are all :math:`1\,\mathrm{m}^{-1}`.
The diffusion coefficient is :math:`\gamma=1/4`. With both ends held at
:math:`G=0`, the P1 equation and solution are

.. math::

   -\gamma G'' + G = 4\sigma T^4,\qquad
   \frac{G}{4\sigma T^4} = 1 - \frac{\cosh(2y-1)}{\cosh(1)}.

The linear solver must converge. The maximum normalized error must
fall with order at least 1.9 on the two finest pairs.

Limitations
-----------

Temperature is prescribed. The comparison isolates P1 diffusion,
absorption and emission. It does not test a Marshak wall or feedback
from radiation to the energy equation.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.analytical.radiation.run
