Turbulent channel (Spalding)
============================

Path
  ``validations/turbulence/channel/``

Purpose
-------

Check a fully developed channel against Spalding's law of the wall.
One mesh uses high-Re :math:`k`–:math:`\varepsilon` with
``nutkWallFunction``, laid out as OpenFOAM
``boundaryFoam/steadyBoundaryLayer``.  gridfoam's ``nutkWallFunction``
matches the wall law averaged over the wall cell rather than read at its
centre (see :doc:`../../verifications/consistency/wall_offset`), so the numbers differ slightly from
OpenFOAM's.  A second mesh resolves the viscous sublayer with
Spalart–Allmaras.

Benchmark origin
----------------

Spalding (1961) proposed a *single* formula for the universal near-wall
velocity profile that covers the viscous sublayer, the buffer region,
and the logarithmic layer.  Earlier practice used piecewise laws; his
intent was a compact, analytically useful expression that fits
experimental :math:`u^+(y^+)` and can be differentiated for heat-transfer
and boundary-layer theory.

CFD wall-function implementations therefore compare the resolved
:math:`u^+` in a driven channel to Spalding's implicit relation.  OpenFOAM's
``boundaryFoam/steadyBoundaryLayer`` tutorial is the same check for
``kEpsilon`` with ``nutkWallFunction``.

Method
------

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

* 40 cells.  The first cell centre is at :math:`y^+ \approx 40`.
  Turbulence is ``kEpsilon`` with ``nutkWallFunction``.
* 1600 cells.  The first cell centre is at :math:`y^+ \approx 1`.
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

Results
-------

.. figure:: /_static/validations/turbulence/channel/law.png
   :alt: Channel u+ against Spalding law of the wall
   :align: center
   :width: 70%

   :math:`u^+` versus :math:`y^+` for both meshes, compared with
   Spalding's law.

How to read the figure
  The black curve is Spalding's law.  The coarse :math:`k`–:math:`\varepsilon`
  markers start near :math:`y^+ \approx 40`, in the log layer.  The
  Spalart–Allmaras markers start near :math:`y^+ \approx 1`, follow
  :math:`u^+ = y^+` through the viscous sublayer, and then join the
  log layer.  Towards the centreline the computed profile falls below
  the curve: Spalding's law extends the log law across the whole
  channel, while the RANS outer layer bends away from it.

What good looks like
  On :math:`30 < y^+ < 300` the mean gap to Spalding is about 0.88 for
  :math:`k`–:math:`\varepsilon` and 0.53 for Spalart–Allmaras.  A parallel shift often means the friction velocity or
  wall distance is inconsistent; a wrong slope usually means the eddy
  viscosity or production term is wrong.

References
----------

* D. B. Spalding,
  *A single formula for the “law of the wall”*,
  Journal of Applied Mechanics **28**, 455–458 (1961).
  https://doi.org/10.1115/1.3641728

* OpenFOAM ``boundaryFoam/steadyBoundaryLayer`` tutorial (scheme and
  wall-function layout mirrored by this case):
  https://develop.openfoam.com/Development/openfoam/-/tree/master/tutorials/incompressible/boundaryFoam/steadyBoundaryLayer

Run::

    uv run python -m validations.turbulence.channel.run
