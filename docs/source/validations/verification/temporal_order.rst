Temporal order of accuracy
==========================

Path
  ``validations/verification/temporal_order/``

Purpose
-------

Measure the observed order of the ``Euler``, ``backward`` and
``CrankNicolson`` time schemes with the spatial error removed.

Method
------

.. figure:: /_static/validations/verification_temporal_order.svg
   :alt: A rod with zero-temperature ends and the analytical temperature at t = 0 and t = 0.1.
   :align: center
   :width: 100%

   Left: the 32-cell rod with :math:`T = 0` at both ends. Right: the
   analytical temperature at :math:`t = 0` (dashed) and at the comparison
   time :math:`t = 0.1`.

Solve

.. math::

   \frac{\partial T}{\partial t} = \frac{\partial^2 T}{\partial x^2},
   \qquad T(x, 0) = \sin(\pi x),

on 32 cells with ``Gauss linear orthogonal``. After spatial
discretisation this is the linear system
:math:`V\,\mathrm{d}\mathbf{T}/\mathrm{d}t = L\,\mathbf{T}`, whose exact
solution is

.. math::

   \mathbf{T}(t) = \exp\!\left(t\,V^{-1}L\right)\mathbf{T}_0 .

The script builds :math:`L` from the assembled matrix and evaluates this
matrix exponential. Comparing against it, rather than against
:math:`\sin(\pi x)\,e^{-\pi^2 t}`, removes the spatial error, so what is
measured is the time-integration error alone. Each scheme runs to
:math:`t = 0.1` with 10, 20, 40, 80 and 160 steps.

``backward`` and ``CrankNicolson`` start with one Euler step because only
one old level exists then; a single first-order step does not change the
global order.

Results
-------

.. figure:: /_static/validations/verification/temporal_order/convergence.png
   :alt: Maximum time-integration error against time step for three schemes
   :align: center
   :width: 80%

   Maximum error at :math:`t = 0.1` against :math:`\Delta t`.

.. list-table:: Observed order on the finest pair
   :header-rows: 1

   * - Scheme
     - Formal order
     - Observed
   * - Euler
     - 1
     - 1.00
   * - backward
     - 2
     - 2.01
   * - CrankNicolson
     - 2
     - 1.99

How to read the figure
  Euler follows slope 1; ``backward`` and ``CrankNicolson`` follow slope 2
  and are about two orders of magnitude more accurate at the smallest
  step.

What good looks like
  The script fails if the order on either of the two finest pairs drops
  below 0.95 for Euler or 1.9 for the second-order schemes. A
  ``CrankNicolson`` slope near 1 would indicate that the stored
  ``ddt0`` is not carried between steps.

Run::

    uv run python validations/verification/temporal_order/run.py
