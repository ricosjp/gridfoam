Gradients of coupled and transient solves
=========================================

Path
  ``verifications/gradients/gradients/``

Purpose
-------

Check the derivatives that autograd records through executed solver
updates, for heat transfer with buoyancy and for transient flow, against
central finite differences. :doc:`adjoint_gradient` covers the
fixed-point adjoint of laminar SIMPLE.

Method
------

.. figure:: /_static/verifications/gradients_gradients.svg
   :alt: Heated cavity with its objective region next to the hot wall, and lid-driven cavity with its objective region in the upper half.
   :align: center
   :width: 90%

   The two objectives :math:`J`. Left: heat and buoyancy, differentiated
   with respect to the hot-wall temperature and the Prandtl number.
   Right: transient flow, differentiated with respect to the size
   :math:`\varepsilon` of the initial disturbance.

Heat and buoyancy
   The differentially heated cavity of :doc:`../../validations/heat/heated_cavity`
   (:math:`\mathrm{Ra} = 1000`, :math:`\mathrm{Pr} = 0.71`) on
   :math:`12\times12` cells is advanced 40 SIMPLE iterations with the
   energy equation and the Boussinesq force
   (``examples/_differentiable.py``). The objective is the mean vertical
   velocity in :math:`x < 0.25`, next to the hot wall; it depends on the
   hot-wall temperature and on :math:`\mathrm{Pr}` only through the
   coupled equations. Convection uses ``Gauss linear`` in place of the
   case's ``Gauss upwind`` (see the notes).
Transient flow
   A lid-driven cavity at :math:`\mathrm{Re} = 100` on
   :math:`12\times12` cells is advanced 20 PISO steps of
   :math:`\Delta t = 0.01` (``FlowProblem``). The initial velocity is the
   case's start plus :math:`\varepsilon\,\sin(\pi x)\sin(\pi y)\,
   \mathbf{e}_x`, and the objective is the mean :math:`u` in the upper
   half after the last step.

Each derivative is compared with
:math:`(J(p+h) - J(p-h))/2h` for :math:`h = 10^{-2}` to :math:`10^{-5}`.
The linear solves are converged to :math:`10^{-14}` (heat) and
:math:`10^{-12}` (transient).

Results
-------

.. figure:: /_static/verifications/gradients/gradients/taylor.png
   :alt: Relative mismatch between autograd and central differences against the step size
   :align: center
   :width: 80%

   Relative mismatch against :math:`h`, with a slope-2 guide.

.. list-table::
   :header-rows: 1

   * - Derivative
     - Slope
     - Smallest mismatch
   * - :math:`\partial J/\partial T_\mathrm{hot}`
     - 2.00
     - :math:`9\times10^{-11}`
   * - :math:`\partial J/\partial \mathrm{Pr}`
     - 2.00
     - :math:`1\times10^{-10}`
   * - :math:`\partial J/\partial \varepsilon` (PISO)
     - 2.27
     - :math:`6\times10^{-8}`

How to read the figure
  Each mismatch falls as :math:`h^2` until it reaches a floor that does
  not depend on :math:`h`, about :math:`10^{-10}` for the heat
  derivatives (see the linear-solver note).

What good looks like
  The script fails if the smallest mismatch exceeds :math:`10^{-6}`, or if
  the mismatch falls more slowly than slope 1.8 between the two largest
  steps.

Notes
-----

Linear-solver tolerance
  An earlier heated cavity comparison used an absolute tolerance of
  :math:`10^{-6}` and ``relTol: 0.1``. Early stopping changed the number of
  Krylov iterations as the input varied. The implicit gradients differed
  from finite differences by 20 % for :math:`T_\mathrm{hot}` and 44 % for
  :math:`\mathrm{Pr}`.

  The current implicit adjoint raises an error if a differentiated
  linear solve stops on ``relTol`` before reaching its absolute tolerance.
  See :doc:`../../user_guide/differentiation` for the solver settings.

  Even tight tolerances leave a floor. Autograd returns the derivative of
  the exactly solved updates, which does not change with the tolerance
  (:math:`\partial J/\partial T_\mathrm{hot} = 2.8207324493` from
  :math:`10^{-9}` to :math:`10^{-14}`), while the central difference sees
  the truncated solves. Their difference is the same for every :math:`h`
  and shrinks with the tolerance: the relative mismatch at
  :math:`h = 10^{-4}` was :math:`5.6\times10^{-7}`, :math:`9.4\times10^{-8}`,
  :math:`3.9\times10^{-9}` and :math:`9.6\times10^{-11}` at
  :math:`10^{-9}`, :math:`10^{-11}`, :math:`10^{-13}` and :math:`10^{-14}`.

Upwind convection
  ``Gauss upwind`` takes the value of the upstream cell, chosen by the
  sign of each face flux. The executed function then has kinks where a
  flux changes sign, and a central difference whose interval contains a
  kink errs in proportion to :math:`h` rather than :math:`h^2`. With the
  case's upwind schemes, the :math:`T_\mathrm{hot}` mismatch fell from
  :math:`7.5\times10^{-7}` to only :math:`1.3\times10^{-7}` between the
  two largest steps (slope 0.75). Autograd is not wrong there: it returns
  the derivative on one side of the kink. ``Gauss linear`` is smooth and
  restores slope 2.

Not covered
  Turbulence models have no differentiable path: ``FlowProblem`` and the
  adjoint accept laminar flow only.

Run::

    uv run python -m verifications.gradients.gradients.run
