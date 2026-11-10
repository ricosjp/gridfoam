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

Steady SIMPLE on a :math:`32\times 32` mesh (coarser than the
:math:`81\times 81` reference mesh used for the published table) is
compared to:

* mean hot-wall Nusselt number :math:`1.118`
* maximum horizontal velocity :math:`3.649`
* maximum vertical velocity :math:`3.697`

The mean Nu is checked numerically (relative error against
:math:`1.118`); velocity peaks are also marked on the centreline plot.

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
  On :math:`32\times 32` with upwind convection, Nu within about
  :math:`5\%` of :math:`1.118` and velocity peaks within roughly
  :math:`10\%` of the table are consistent with mesh truncation.  Much
  larger errors usually mean the wrong sign of buoyancy, an incorrect
  Rayleigh number setup, or a broken temperature boundary condition.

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
