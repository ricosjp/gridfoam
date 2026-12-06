Adjoint gradient
================

Path
  ``verifications/gradients/adjoint_gradient/``

Purpose
-------

Check that the fixed-point adjoint of a converged SIMPLE solution returns
the same derivative as finite differences of the forward solver.

Method
------

.. figure:: /_static/verifications/gradients_adjoint_gradient.svg
   :alt: A lid-driven cavity with the objective region in the upper half.
   :align: center
   :width: 50%

   Lid-driven cavity, :math:`8 \times 8` cells. The objective is the mean
   :math:`x` velocity in the shaded upper half.

The steady cavity at :math:`\nu = 0.1`, :math:`U = 1`
(:math:`\mathrm{Re} = 10`) is solved by SIMPLE until the fixed-point
update falls below an absolute tolerance of :math:`10^{-13}` (relative
:math:`10^{-12}`). The objective is

.. math::

   J(\log\nu, U) = \frac{1}{|\Omega_+|}\int_{\Omega_+} u_x \,\mathrm{d}V,
   \qquad \Omega_+ = \{y > 0.5\}.

``FixedPointAdjoint`` gives :math:`\partial J/\partial \log\nu` and
:math:`\partial J/\partial U` from one backward solve. Each is compared to
the central difference

.. math::

   D_h = \frac{J(p + h) - J(p - h)}{2h},
   \qquad h = 10^{-1}, 10^{-2}, 10^{-3}, 10^{-4},

where every :math:`J` is a fresh forward solve. :math:`D_h` differs from
the exact derivative by :math:`O(h^2)`, so if the adjoint is exact the
relative mismatch also falls as :math:`h^2` until round-off and the
forward tolerance limit it. A mismatch that levels off at a large value
would mean the adjoint derivative itself is wrong.

Results
-------

.. figure:: /_static/verifications/gradients/adjoint_gradient/taylor.png
   :alt: Relative mismatch between adjoint and central-difference derivatives against step size
   :align: center
   :width: 80%

   Relative mismatch against :math:`h`, with a slope-2 guide.

.. list-table:: Relative mismatch at the smallest step
   :header-rows: 1

   * - Derivative
     - Slope
     - Mismatch at :math:`h = 10^{-4}`
   * - :math:`\partial J/\partial \log\nu`
     - 2.00
     - :math:`8\times10^{-9}`
   * - :math:`\partial J/\partial U`
     - 2.00
     - :math:`6\times10^{-12}`

How to read the figure
  Both curves follow slope 2 over the whole range, so the remaining
  difference is the finite-difference truncation error and the adjoint
  agrees with the forward solver to the accuracy that finite differences
  can resolve.

What good looks like
  The script fails if the slope between the two largest steps is below
  1.8 or if the smallest mismatch is above :math:`10^{-6}`.

Notes
-----

Scope
  Laminar SIMPLE on a uniform mesh with ``Gauss linear`` schemes. The
  unrolled-autograd path in ``examples/_differentiable.py`` and turbulent
  or heat-transfer cases are not covered here.

Run::

    uv run python -m verifications.gradients.adjoint_gradient.run
