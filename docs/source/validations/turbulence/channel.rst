Turbulent channel
=================

Compare mean velocity with direct numerical simulation (DNS) at low
friction Reynolds number and with Spalding’s wall law at higher Reynolds
number. Each comparison uses a separate flow condition.

Results
-------

**DNS at Reτ = 182.088**

.. csv-table::
   :file: /_static/validations/turbulence/channel/dns.csv
   :header-rows: 1

.. figure:: /_static/validations/turbulence/channel/dns.png
   :width: 100%
   :align: center
   :alt: Velocity in wall units against 15 DNS stations

   Open circles denote the sampled DNS values. The mean gap must be at most one wall unit.

**Spalding’s law at Reτ = 1600**

.. figure:: /_static/validations/turbulence/channel/law.png
   :alt: Channel u+ against Spalding law of the wall
   :align: center
   :width: 70%

   :math:`u^+` versus :math:`y^+` for both meshes, compared with
   Spalding's law.

The black curve is Spalding's law.  The coarse :math:`k`–:math:`\varepsilon`
markers start near :math:`y^+ \approx 40`, in the log layer.  The
Spalart–Allmaras markers start near :math:`y^+ \approx 1`, follow
:math:`u^+ = y^+` through the viscous sublayer, and then join the
log layer.  Towards the centerline the computed profile falls below
the curve: Spalding's law extends the log law across the whole
channel, while the RANS outer layer bends away from it.

**Checks**

On :math:`30 < y^+ < 300` the mean gap to Spalding is about 0.88 for
:math:`k`–:math:`\varepsilon` and 0.53 for Spalart–Allmaras.  A parallel shift often means the friction velocity or
wall distance is inconsistent; a wrong slope usually means the eddy
viscosity or production term is wrong.

Setup
-----

.. figure:: /_static/validations/turbulence_channel.svg
   :alt: Turbulent channel with a schematic velocity distribution, beside a solid Spalding curve and dashed linear and logarithmic wall laws.
   :align: center
   :width: 100%

   Left: the channel, its half-height :math:`\delta`, and a schematic velocity
   distribution. Right: Spalding's reference using the same coefficients and
   :math:`u^+,y^+` coordinates as Results. The dashed lines show the linear
   and logarithmic limits.

The dashed guides are

.. math::

   u^+ = y^+ \quad (\mathrm{Linear}),
   \qquad
   u^+ = \frac{\ln(Ey^+)}{\kappa} \quad (\mathrm{Log}),

with :math:`\kappa=0.41` and :math:`E=9.8`, matching the validation code.
The linear law describes the viscous sublayer and the logarithmic law
describes the log layer; Spalding's curve connects these limits. The dashed
lines extend beyond their respective regions to make the comparison clear.

A plane channel of height 2 is driven by the constant body force
:math:`u_\tau^2 / \delta`, with :math:`u_\tau = 0.16`, :math:`\delta = 1`
and :math:`\nu = 10^{-4}`, so :math:`Re_\tau = 1600`.  The streamwise
direction is ``empty``, so fully developed flux need not be periodic.

Two uniform meshes are solved:

* 40 cells.  The first cell center is at :math:`y^+ \approx 40`.
  Turbulence is ``kEpsilon`` with ``nutkWallFunction``.
* 1600 cells.  The first cell center is at :math:`y^+ \approx 1`.
  High-Re wall functions are outside their range there, so the closure
  is Spalart–Allmaras, which integrates through the viscous sublayer.

Both closures start from a uniform velocity, not from the reference
profile, and must converge: the largest velocity change per iteration
must fall below :math:`10^{-5}` for :math:`k`–:math:`\varepsilon` (about
580 iterations) and :math:`5\times 10^{-5}` for Spalart–Allmaras (about
1100 iterations).  The wall-resolved Spalart–Allmaras column relaxes very
slowly; run further, its log-layer gap keeps shrinking, to about 0.4
after 6000 iterations.  Both profiles are then compared with
Spalding's implicit wall law.  The script fails if either run does not
converge, or if the mean :math:`|u^+|` gap on :math:`30 < y^+ < 300`
exceeds 1.25; a 10 % error in :math:`\kappa` shifts :math:`u^+` by about
1.5 there.

For the DNS comparison, keep :math:`u_\tau` and :math:`\delta` fixed
and set :math:`\nu=u_\tau\delta/182.088`. Use Spalart–Allmaras on
192 cells with the same stopping criterion as above. Average paired
samples at equal distances from the walls. Interpolate the mean to
the 15 stations stored in ``dns.csv``, starting at record 11 and
taking every fifth row of the mean profile.

Limitations
-----------

Only the mean streamwise velocity is compared with DNS. The two wall-law
runs also differ in resolution and wall treatment.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m validations.turbulence.channel.run

References
----------

* D. B. Spalding,
  *A single formula for the “law of the wall”*,
  Journal of Applied Mechanics **28**, 455–458 (1961).
  https://doi.org/10.1115/1.3641728

* OpenFOAM ``boundaryFoam/steadyBoundaryLayer`` tutorial (scheme and
  wall-function layout mirrored by this case):
  https://develop.openfoam.com/Development/openfoam/-/tree/master/tutorials/incompressible/boundaryFoam/steadyBoundaryLayer

* Lee and Moser (2015), `channel DNS mean velocity profile
  <https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_0180_mean_prof.dat>`_.
  The sample uses the columns for wall distance and mean velocity in wall units.
