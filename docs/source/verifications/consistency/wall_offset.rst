Wall offset on a cut-cell channel
=================================

Path
  ``verifications/consistency/wall_offset/``

Purpose
-------

Check that the turbulence and thermal wall functions do not depend on
where an immersed wall cuts the grid.  On the axis-projected grid the first cell
centre can sit anywhere from on the wall to a full cell away, and no
boundary-layer mesh fixes its :math:`y^+`.  A wall function that reads the
wall law only at the cell centre then changes the flow with the cut.

Benchmark origin
----------------

The channel is the one of :doc:`../../validations/turbulence/channel`: a fully developed plane channel
at :math:`Re_\tau = 1600` compared with Spalding's law of the wall, and
the same channel heated uniformly and compared with Jayatilleke's
thermal law of the wall.  Here
both walls are immersed STL surfaces, and they slide through one cell
width while the grid stays fixed.  The reference does not change with the
offset, so any change of the profile is an artefact of the wall
treatment.

Method
------

.. figure:: /_static/verifications/consistency_wall_offset.svg
   :alt: A channel column between two immersed walls, and the first fluid cell cut by the wall at distance s below its centre.
   :align: center
   :width: 90%

   Left: the channel. Right: the first fluid cell. The wall slides
   through the cell, so the distance :math:`s` from the wall to the cell
   centre takes any value in :math:`(0, h)`.

The column has 44 cells of height :math:`h = 0.05`.  Two STL slabs bound
the channel; the cells behind them stay in the grid as disconnected solid
regions and are not scored.  Both walls are moved by the same fraction of
a cell, so the first fluid centre lies at the same distance :math:`s` from
each wall, and six offsets sweep :math:`0 < s/h < 1`.  The half-height
shrinks by at most one cell; the drive :math:`u_\tau^2/\delta` keeps
:math:`u_\tau = 0.16` fixed.

Each offset is solved with ``kEpsilon`` (``epsilonWallFunction``) and with
``kOmegaSST`` (``omegaWallFunction``), both with ``nutkWallFunction`` and
``kqRWallFunction``.  The wall functions average the wall law over the
cell's wall-normal extent :math:`[y_1, y_2]` instead of reading it at the
centre:

* ``nutkWallFunction`` chooses :math:`\nu_{t,w}` so that the wall flux
  :math:`(\nu + \nu_{t,w})\,U_P / y_c` carries the wall shear when the
  cell value :math:`U_P` is the mean of the wall law over
  :math:`[y_1, y_2]`.
* ``epsilonWallFunction`` and ``omegaWallFunction`` fix the wall cell to
  :math:`\varepsilon` or :math:`\omega = \varepsilon/(C_\mu k)` read at
  the centroid :math:`(y_1 + y_2)/2` of the fluid part of the cell, the
  cell centre on a domain wall.  The centroid lies at least a quarter cell
  from the wall, so the values stay finite however close the centre is.
  A mean over :math:`[y_1, y_2]` is not used: these quantities grow like
  :math:`1/y`, and the mean over a coarse wall cell is dominated by the
  wall and carried downstream.
* ``alphatWallFunction`` chooses :math:`\alpha_{t,w}` so that
  :math:`(\nu/Pr + \alpha_{t,w})\,(T_w - T_P) / y_c` carries the wall heat
  flux when :math:`T_P` is the mean of the thermal law over
  :math:`[y_1, y_2]`.

On each converged flow a uniform source :math:`S` is conducted to walls
held at :math:`T = 0` through :math:`\nu/Pr + \alpha_t` with
:math:`Pr = 0.7` and :math:`Pr_t = 0.85`.  The wall heat flux
:math:`q_w = S\delta` falls linearly across the channel like the shear
stress, so :math:`T^+ = T u_\tau / q_w` follows

.. math::

   T^+ = Pr\,y^+ \quad (y^+ < y^+_T),
   \qquad
   T^+ = Pr_t\left(\frac{\ln(Ey^+)}{\kappa} + P\right) \quad (y^+ > y^+_T),

with Jayatilleke's :math:`P(Pr/Pr_t)` and the thermal sublayer edge
:math:`y^+_T` where the two branches meet.

Results
-------

.. figure:: /_static/verifications/consistency/wall_offset/offset.png
   :alt: Channel u+ and T+ profiles at six wall offsets for k-epsilon and k-omega SST, and their scores against the first centre distance
   :align: center
   :width: 100%

   Top: :math:`u^+`; bottom: :math:`T^+`.  Left: profiles against
   :math:`y^+`, coloured by the first centre distance :math:`s/h`, with
   one marker per closure.  Right, against :math:`s/h`: the centreline
   value minus its mean over the sweep (solid) and the mean log-layer gap
   to Spalding or Jayatilleke (dashed).  The grey dashed band is the
   allowed spread of the centreline value, the dotted line the allowed
   gap.

How to read the figure
  The first point of each profile is a cell mean over the layer it
  covers, so it sits above the law at its centre :math:`y^+`
  when that centre is close to the wall.  The remaining points should
  follow the curve for every offset.  On the right, the solid lines stay
  inside the dashed band and the dashed lines stay below the dotted
  line when the cut does not matter.

What good looks like
  For both closures the mean gaps on :math:`30 < y^+ < 300` stay below 1.25
  and the centreline :math:`u^+` and :math:`T^+` vary by less than 2
  across the sweep.  Reading the wall laws at the centre instead, the
  centreline moved by about 10 in :math:`u^+` with the centre at
  :math:`y^+ \approx 4`, and by about 6 in :math:`T^+` with the centre at
  :math:`y^+ \approx 7`.  The
  remaining spread of about 0.9 comes from the linear flux between the
  first two centres, which cannot follow the logarithmic profile.

References
----------

* D. B. Spalding,
  *A single formula for the “law of the wall”*,
  Journal of Applied Mechanics **28**, 455–458 (1961).
  https://doi.org/10.1115/1.3641728

* C. L. V. Jayatilleke,
  *The influence of Prandtl number and surface roughness on the
  resistance of the laminar sub-layer to momentum and heat transfer*,
  Progress in Heat and Mass Transfer **1**, 193–329 (1969).

* F. R. Menter, M. Kuntz and R. Langtry,
  *Ten years of industrial experience with the SST turbulence model*,
  Turbulence, Heat and Mass Transfer **4**, 625–632 (2003).

Run::

    uv run python -m verifications.consistency.wall_offset.run
