Convection schemes
==================

Path
  ``validations/verification/advection/``

Purpose
-------

Measure the observed order of the convection schemes on a smooth profile,
and check that the TVD schemes keep a discontinuous profile inside its
initial bounds while every scheme conserves the transported amount.

Method
------

.. figure:: /_static/validations/verification_advection.svg
   :alt: A rod with unit velocity and the smooth pulse and square wave before and after a translation of 0.3.
   :align: center
   :width: 100%

   Top: the rod with unit velocity, :math:`q = 0` at the inlet and zero
   gradient at the outlet. Bottom: the two initial profiles (solid) and the
   exact solution after a translation of 0.3 (dashed).

Solve

.. math::

   \frac{\partial q}{\partial t} + \frac{\partial q}{\partial x} = 0

on :math:`x \in [0, 1]` until the profile has moved by 0.3, with
``backward`` time integration at Courant number 0.25. Each step makes three
outer passes so that the deferred (explicit) part of ``linearUpwind`` and
of the limited schemes is evaluated at the new time level.

Smooth pulse
   :math:`q_0 = \cos^4\!\bigl(\tfrac{\pi}{2}\,(x - 0.3)/0.15\bigr)` inside
   :math:`|x - 0.3| < 0.15`, zero elsewhere. The mean absolute error
   against the translated pulse is measured on 50, 100 and 200 cells.
Square wave
   :math:`q_0 = 1` on :math:`[0.15, 0.45)`, zero elsewhere, on 200 cells.
   The minimum and maximum over every step and the change of
   :math:`\sum_c q_c V_c` are recorded. The profile stays clear of the
   outlet, so the total amount must be unchanged.

Results
-------

.. figure:: /_static/validations/verification/advection/order.png
   :alt: Mean absolute error of the smooth pulse against cell size for five schemes
   :align: center
   :width: 80%

   Smooth pulse: error against cell size.

.. figure:: /_static/validations/verification/advection/square.png
   :alt: Square wave after translation for five schemes compared with the exact profile
   :align: center
   :width: 80%

   Square wave after the translation.

.. list-table:: Observed order (finest pair) and square-wave extrema
   :header-rows: 1

   * - Scheme
     - Order
     - Minimum
     - Maximum - 1
   * - upwind
     - 0.71
     - 0
     - 0
   * - limitedLinear
     - 1.56
     - :math:`-4\times10^{-17}`
     - :math:`7\times10^{-16}`
   * - vanLeer
     - 1.76
     - :math:`-4\times10^{-17}`
     - :math:`2\times10^{-16}`
   * - linearUpwind
     - 2.12
     - :math:`-0.087`
     - :math:`0.087`
   * - linear
     - 1.99
     - :math:`-0.38`
     - :math:`0.36`

How to read the figures
  ``linear`` and ``linearUpwind`` follow slope 2 on the smooth pulse but
  oscillate at the discontinuity. The TVD schemes lie between first and
  second order on a smooth profile, because the limiter clips the
  extremum of the pulse, and stay bounded at the discontinuity. ``upwind``
  is bounded and very diffusive; on these meshes its observed order is
  still approaching its asymptotic value of 1.

What good looks like
  The script fails if an order falls below 1.8 for ``linear`` and
  ``linearUpwind``, 1.3 for the TVD schemes or 0.5 for ``upwind``; if a
  bounded scheme leaves :math:`[0, 1]` by more than :math:`10^{-10}`; or if
  the total amount changes by more than :math:`10^{-8}`. It also fails if
  ``linear`` or ``linearUpwind`` stays bounded, because then the square
  wave would be too smooth to test boundedness at all.

Scope
  The mesh is uniform. Convection across hanging faces is not covered
  here.

Run::

    uv run python validations/verification/advection/run.py
