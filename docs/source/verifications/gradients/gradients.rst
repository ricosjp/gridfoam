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
   coupled equations.
Transient flow
   A lid-driven cavity at :math:`\mathrm{Re} = 100` on
   :math:`12\times12` cells is advanced 20 PISO steps of
   :math:`\Delta t = 0.01` (``FlowProblem``). The initial velocity is the
   case's start plus :math:`\varepsilon\,\sin(\pi x)\sin(\pi y)\,
   \mathbf{e}_x`, and the objective is the mean :math:`u` in the upper
   half after the last step.

Each derivative is compared with
:math:`(J(p+h) - J(p-h))/2h` for :math:`h = 10^{-2}` to :math:`10^{-5}`.
All linear solves are converged to :math:`10^{-13}`.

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
     - (at the floor from :math:`h = 10^{-2}`)
     - :math:`4\times10^{-9}`
   * - :math:`\partial J/\partial \mathrm{Pr}`
     - 2.00
     - :math:`7\times10^{-11}`
   * - :math:`\partial J/\partial \varepsilon` (PISO)
     - 2.27
     - :math:`6\times10^{-8}`

How to read the figure
  Each mismatch falls as :math:`h^2` until it reaches the round-off and
  solver floor. The objective is almost linear in :math:`T_\mathrm{hot}`,
  so its difference quotient is accurate from the largest step on.

What good looks like
  The script fails if the smallest mismatch exceeds :math:`10^{-6}`, or if
  the mismatch falls more slowly than slope 1.8 between the two largest
  steps while it is still above :math:`10^{-5}`.

Notes
-----

Linear-solver tolerance
  Autograd differentiates each linear solve as if it were exact. With
  the tolerances of the heated cavity case (:math:`10^{-6}`, relative
  0.1) the executed iterations stop early, the objective jumps with the
  number of Krylov iterations, and the autograd derivatives differed from
  finite differences by 20 % (:math:`T_\mathrm{hot}`) and 44 %
  (:math:`\mathrm{Pr}`). Converge the linear solves tightly when a
  gradient is to be trusted.

Not covered
  Turbulence models have no differentiable path: ``FlowProblem`` and the
  adjoint accept laminar flow only.

Run::

    uv run python verifications/gradients/gradients/run.py
