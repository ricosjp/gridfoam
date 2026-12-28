Taylor–Green vortices
=====================

Both velocity and mean-free pressure converge for this periodic vortex.
At 64 cells per direction, the pressure RMS error is 0.000706 against
a limit of 0.002. Checking pressure independently catches a sign error
that a velocity-only comparison can miss.

Results
-------

.. figure:: /_static/verifications/order/taylor_green/convergence.png
   :alt: Velocity error against cell size, and successive differences against the time step for four solver settings
   :align: center
   :width: 100%

   Left: velocity and pressure RMS errors. The mean pressure is removed from each field. Right: differences between successive time steps.

.. csv-table:: Errors at t = 1
   :file: /_static/verifications/order/taylor_green/convergence.csv
   :header-rows: 1

.. csv-table:: Temporal order on the finest pair
   :file: /_static/verifications/order/taylor_green/temporal.csv
   :header-rows: 1

The velocity error falls at order 3.90 on the finest pair. The three
grids show rapid convergence but do not establish the asymptotic rate.
All four transient settings reach their expected temporal orders.

**Checks**

The pressure RMS error must stay at or below 0.002 on the 64 × 64 mesh.
The script fails if the spatial order on the finest pair drops below
1.8, the kinetic energy is off by more than 5 %, or a temporal order
falls more than 0.2 below its formal value.

Setup
-----

.. figure:: /_static/verifications/order_taylor_green.svg
   :alt: Four counter-rotating vortices on a square that is periodic in both directions.
   :align: center
   :width: 60%

   Streamlines at :math:`t = 0`. Opposite edges are joined, so the mesh
   has no boundary; the pattern keeps its shape and only decays.

On the periodic square :math:`[0, 2\pi]^2`, one cell thick,

.. math::

   u = \sin x\cos y\,F,\quad v = -\cos x\sin y\,F,\quad
   p = \tfrac14(\cos 2x + \cos 2y)\,F^2,\qquad F = e^{-2\nu t}.

This is the exact Navier–Stokes solution of Taylor & Green (1937).
Convection and pressure balance exactly, so the vortices decay through
viscosity only, and every face, including the periodic seams, carries
flux. Linear schemes are used throughout. Two studies separate the
spatial and the temporal error:

Space
   :math:`\nu = 0.1`, PISO with ``backward`` and
   :math:`\Delta t = 0.1\,h` (to reduce time error), on 16, 32 and 64
   cells per direction. Compare velocity and mean-free pressure at :math:`t = 1`.
Time
   :math:`\nu = 0.5` on 64 cells, PISO and PIMPLE with ``Euler`` and
   ``backward``, :math:`\Delta t = 0.1, 0.05, 0.025, 0.0125`. The spatial
   error is the same in every run, so the differences between successive
   step sizes give the temporal order.

Limitations
-----------

Step-size dependence of the face flux
  With :math:`\nu = 0.1` on 32 cells the time differences stopped
  falling near :math:`10^{-4}`: the Rhie–Chow face flux uses
  :math:`r_{AU} = 1/(V/\Delta t + \dots)`, so at a fixed mesh the
  discrete solution moves slightly with :math:`\Delta t`, by an amount of
  the order of the spatial error. The temporal study therefore uses a
  viscosity at which the time error dominates.

Found by this case
  Faces across a periodic seam joined cells one domain length apart, and
  every quantity built from the owner-to-neighbour vector (delta
  coefficients, interpolation weights, least-squares and limited
  gradients, ``linearUpwind``) used that full length: the seam face of a
  4-cell mesh had a delta coefficient of 1.33 instead of 4 and an
  interpolation weight of 1.17. These now use the neighbour's image one
  length on. A case also had to name a condition for the two sides of a
  periodic axis, which have no faces; such patches now need none.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.order.taylor_green.run

References
----------

* G. I. Taylor and A. E. Green,
  *Mechanism of the production of small eddies from large ones*,
  Proceedings of the Royal Society of London A **158**, 499–521 (1937).
  https://doi.org/10.1098/rspa.1937.0010

* For the pressure sign with this velocity convention, see
  `the two-dimensional solution in section 3.4.2 <https://arxiv.org/pdf/1602.05806#page=22>`_.
