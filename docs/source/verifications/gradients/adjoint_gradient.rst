Adjoint gradient
================

Halving the perturbation should reduce the central-difference error by
a factor of four. Both derivatives show this second-order trend.

Results
-------

.. csv-table::
   :file: /_static/verifications/gradients/adjoint_gradient/taylor.csv
   :header-rows: 1

.. figure:: /_static/verifications/gradients/adjoint_gradient/taylor.png
   :alt: Relative mismatch between adjoint and central-difference derivatives against step size
   :align: center
   :width: 80%

   Relative mismatch against :math:`h`, with a slope-2 guide.

The slope uses the two largest steps. The relative gap is the minimum
across all four steps. A plateau at small steps can indicate round-off
or a limit set by the forward tolerance.

**Checks**

The script fails if the slope between the two largest steps is below
1.8 or if the smallest mismatch is above :math:`10^{-6}`.

Setup
-----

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

Limitations
-----------

Scope
  Laminar SIMPLE on a uniform mesh with ``Gauss linear`` schemes. The
  unrolled-autograd path in ``examples/_differentiable.py`` and turbulent
  or heat-transfer cases are not covered here.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.gradients.adjoint_gradient.run
