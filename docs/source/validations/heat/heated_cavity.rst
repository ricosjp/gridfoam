Differentially heated cavity
============================

Path
  ``validations/heat/heated_cavity/``

Purpose
-------

Validate coupled Boussinesq natural convection (buoyancy + energy +
momentum) against the de Vahl Davis square-cavity benchmark that is
shared by OpenFOAM ``buoyantBoussinesq`` studies, ANSYS Fluent
heat-transfer validation, and the research literature.

Benchmark origin
----------------

de Vahl Davis (1983) published an extrapolated solution for air
(:math:`Pr = 0.71`) in a differentially heated square, and with Jones
made that solution the common reference for a comparison exercise.
This page uses Table 1 at :math:`Ra = 10^3`.  Convection is still weak
there, so an error in the buoyancy term or the wall heat flux remains
visible in the Nusselt number and the centreline velocity peaks.

Method
------

.. figure:: /_static/validations/heat_heated_cavity.svg
   :alt: Hot left and cold right cavity walls, insulated horizontal walls, downward gravity and clockwise circulation.
   :align: center
   :width: 65%

   The arrows indicate the main circulation driven by heating on the left and
   cooling on the right. All walls are no slip.

Square cavity, hot wall at :math:`x = 0` (:math:`T = 1`), cold wall at
:math:`x = 1` (:math:`T = 0`), adiabatic horizontal walls, gravity
downward.  With :math:`Pr = 0.71`, :math:`\nu = 0.71` one has
:math:`\alpha = \nu/Pr = 1`, so velocities are already scaled by
:math:`\alpha/L`.  Choosing :math:`|g|\beta = 710` gives

.. math::

   Ra
   = \frac{|g|\beta\,\Delta T\,L^3}{\nu\alpha}
   = 10^3.

Steady SIMPLE on a :math:`32\times 32` mesh is run to its residual
control (about 500 iterations) and compared to the benchmark values,
which de Vahl Davis extrapolated from meshes up to :math:`81\times 81`:

* mean Nusselt number :math:`1.118`, within :math:`5\%`
* maximum horizontal velocity :math:`3.649` on the vertical centreline,
  within :math:`10\%`, at :math:`y = 0.813 \pm 0.05`
* maximum vertical velocity :math:`3.697` on the horizontal centreline,
  within :math:`10\%`, at :math:`x = 0.178 \pm 0.05`

The peak positions are checked as well as the values.  Reversing
gravity mirrors the circulation: Nu and both peak values stay the same,
but the peaks move to :math:`y \approx 0.19` and :math:`x \approx 0.82`.
The run also fails when it stops before the residual control.

Results
-------

.. figure:: /_static/validations/heat/heated_cavity/centrelines.png
   :alt: de Vahl Davis cavity centreline velocities and Nusselt number
   :align: center
   :width: 95%

   Left: :math:`u` on the vertical centreline.  Right: :math:`v` on the
   horizontal centreline.  Black markers are the de Vahl Davis peaks;
   the title reports the computed mean Nusselt number (compare to
   :math:`1.118`).

How to read the figure
  The circulation is clockwise for heating on the left: positive
  :math:`u` in the upper half of the vertical centreline, positive
  :math:`v` near the hot wall on the horizontal centreline.  Nu is the
  area-averaged :math:`-\partial T/\partial x` on the hot wall.

What good looks like
  On :math:`32\times 32` with upwind convection the run gives Nu
  :math:`\approx 1.129` (1 %) and velocity peaks about 2 % low, at
  :math:`y = 0.83` and :math:`x = 0.17`, consistent with mesh truncation.
  Peaks on the wrong side of the centre mean the wrong sign of buoyancy;
  larger value errors usually mean an incorrect Rayleigh number setup
  or a broken temperature boundary condition.

References
----------

* G. de Vahl Davis,
  *Natural convection of air in a square cavity: A bench mark numerical
  solution*,
  International Journal for Numerical Methods in Fluids **3**, 249–264
  (1983).
  https://doi.org/10.1002/fld.1650030305

* G. de Vahl Davis and I. P. Jones,
  *Natural convection in a square cavity: A comparison exercise*,
  International Journal for Numerical Methods in Fluids **3**, 227–248
  (1983).
  https://doi.org/10.1002/fld.1650030304

Run::

    uv run python validations/heat/heated_cavity/run.py
