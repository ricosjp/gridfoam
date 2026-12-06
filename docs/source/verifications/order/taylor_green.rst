Taylor–Green vortices
=====================

Path
  ``verifications/order/taylor_green/``

Purpose
-------

Measure the spatial and temporal order of the transient solvers PISO and
PIMPLE on an exact Navier–Stokes solution, on a mesh that is periodic in
both directions.

Method
------

.. figure:: /_static/verifications/order_taylor_green.svg
   :alt: Four counter-rotating vortices on a square that is periodic in both directions.
   :align: center
   :width: 60%

   Streamlines at :math:`t = 0`. Opposite edges are joined, so the mesh
   has no boundary; the pattern keeps its shape and only decays.

On the periodic square :math:`[0, 2\pi]^2`, one cell thick,

.. math::

   u = \sin x\cos y\,F,\quad v = -\cos x\sin y\,F,\quad
   p = -\tfrac14(\cos 2x + \cos 2y)\,F^2,\qquad F = e^{-2\nu t}.

This is the exact Navier–Stokes solution of Taylor & Green (1937).
Convection and pressure balance exactly, so the vortices decay through
viscosity only, and every face, including the periodic seams, carries
flux. Linear schemes are used throughout. Two studies separate the
spatial and the temporal error:

Space
   :math:`\nu = 0.1`, PISO with ``backward`` and
   :math:`\Delta t = 0.1\,h` (small enough that the time error is
   negligible), on 16, 32 and 64 cells; velocity error at :math:`t = 1`.
Time
   :math:`\nu = 0.5` on 64 cells, PISO and PIMPLE with ``Euler`` and
   ``backward``, :math:`\Delta t = 0.1, 0.05, 0.025, 0.0125`. The spatial
   error is the same in every run, so the differences between successive
   step sizes give the temporal order.

Results
-------

.. figure:: /_static/verifications/order/taylor_green/convergence.png
   :alt: Velocity error against cell size, and successive differences against the time step for four solver settings
   :align: center
   :width: 100%

   Left: spatial error. Right: differences between successive time steps.

.. list-table:: Spatial study
   :header-rows: 1

   * - Cells
     - Velocity RMS error
     - Kinetic energy / exact
   * - 16
     - :math:`1.49\times10^{-2}`
     - 0.9825
   * - 32
     - :math:`1.34\times10^{-3}`
     - 0.9986
   * - 64
     - :math:`8.66\times10^{-5}`
     - 1.0001
   * - 128 (one-off run)
     - :math:`1.69\times10^{-5}`
     - 1.0001

.. list-table:: Temporal order on the finest pair
   :header-rows: 1

   * - Setting
     - Formal
     - Observed
   * - PISO, Euler
     - 1
     - 0.92
   * - PISO, backward
     - 2
     - 2.17
   * - PIMPLE, Euler
     - 1
     - 0.97
   * - PIMPLE, backward
     - 2
     - 1.99

How to read the figure
  The spatial error from 64 to 128 cells falls with order 2.35,
  approaching second order; from 32 to 64 it falls faster (order 3.95)
  because the coarse mesh is not yet asymptotic. On 64 cells the error
  matches the decay-rate error of the discrete Laplacian,
  :math:`\nu h^2/6` per unit time, and the kinetic energy follows
  :math:`e^{-4\nu t}` to :math:`10^{-4}`. All four transient settings
  reach their formal temporal order.

What good looks like
  The script fails if the spatial order on the finest pair drops below
  1.8, the kinetic energy is off by more than 5 %, or a temporal order
  falls more than 0.2 below its formal value.

Notes
-----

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

References
----------

* G. I. Taylor and A. E. Green,
  *Mechanism of the production of small eddies from large ones*,
  Proceedings of the Royal Society of London A **158**, 499–521 (1937).
  https://doi.org/10.1098/rspa.1937.0010

Run::

    uv run python -m verifications.order.taylor_green.run
