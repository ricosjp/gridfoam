Oscillatory flow past a cylinder
================================

At Reynolds number 100 and Keulegan–Carpenter number 5, the fitted
drag coefficient is 15.5% below the numerical reference. The added-mass
coefficient is 5.5% low.

Results
-------

.. csv-table::
   :file: /_static/validations/flow/oscillating_cylinder/force.csv
   :header-rows: 1

.. figure:: /_static/validations/flow/oscillating_cylinder/force.png
   :width: 100%
   :align: center
   :alt: Computed streamwise force and its two-component fit over the last cycle

   The dashed curve combines velocity-dependent drag and acceleration-dependent inertia.

Setup
-----

Solve in the cylinder frame with an oscillating stream. The unit
cylinder sits at the center of a 16 × 16 box with slip sides and a
pressure outlet. The wall spacing is D/16. PISO and Euler advance
three periods of length 5 with 160 steps per period. The relative speed
is :math:`u=\sin(2\pi t/5)`. Fit the last period by least squares:

.. math::

   \frac{F_x}{\rho U_{max}^2 D/2}
   = C_D u|u| + (1+C_I)\frac{\pi}{2}\frac{du}{dt}.

Length and velocity are scaled by diameter and peak speed. Subtract
the displaced-fluid contribution of one from the fitted inertia
coefficient before comparing with the oscillating-body reference.

Limitations
-----------

The grid is fixed. This comparison exercises unsteady force integration,
with a reversing inlet and a finite outer boundary. The 20% band guards
against regressions at this resolution. See
:doc:`../../verifications/consistency/moving_wall` for actual mesh motion.

Reproduce
---------

Run from the repository root. This CPU case advances 480 steps.

.. code-block:: console

   $ uv run python -m validations.flow.oscillating_cylinder.run

References
----------

* Uzunoğlu et al. (2001), `Table I <https://eprints.soton.ac.uk/21851/1/uzno_01.pdf#page=12>`_,
  numerical coefficients at Re = 100, KC = 5 and time step 0.03125.
