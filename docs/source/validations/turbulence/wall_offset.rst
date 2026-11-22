Wall offset on a cut-cell channel
=================================

Path
  ``validations/turbulence/wall_offset/``

Purpose
-------

Check that the turbulence wall functions do not depend on where an
immersed wall cuts the grid.  On the axis-projected grid the first cell
centre can sit anywhere from on the wall to a full cell away, and no
boundary-layer mesh fixes its :math:`y^+`.  A wall function that reads the
wall law only at the cell centre then changes the flow with the cut.

Benchmark origin
----------------

The channel is the one of :doc:`channel`: a fully developed plane channel
at :math:`Re_\tau = 1600` compared with Spalding's law of the wall.  Here
both walls are immersed STL surfaces, and they slide through one cell
width while the grid stays fixed.  The reference does not change with the
offset, so any change of the profile is an artefact of the wall
treatment.

Method
------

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
  the mean of :math:`\varepsilon` or :math:`\omega = \varepsilon /
  (C_\mu k)` over the same interval, so the viscous branch of
  :math:`\omega`, which diverges as :math:`y \to 0`, never enters.

Results
-------

.. figure:: /_static/validations/turbulence/wall_offset/offset.png
   :alt: Channel u+ profiles at six wall offsets for k-epsilon and k-omega SST, and the scores against the first centre distance
   :align: center
   :width: 100%

   Left: :math:`u^+` against :math:`y^+` at every offset (colour) for both
   closures (marker).  Right: centreline :math:`u^+` and the mean
   log-layer gap to Spalding against :math:`s/h`.

How to read the figure
  The first point of each profile is a cell mean over the layer it
  covers, so it sits above Spalding's curve at its centre :math:`y^+`
  when that centre is close to the wall.  The remaining points should
  follow the curve for every offset.  On the right, flat lines mean the
  cut does not matter.

What good looks like
  For both closures the mean gap on :math:`30 < y^+ < 300` stays below 2
  and the centreline :math:`u^+` varies by less than 2 across the sweep.
  Reading the wall law at the centre instead, the centreline moved by
  about 10 when the centre came within :math:`y^+ \approx 4` of the wall.
  The remaining spread of about 1.5 comes from the linear flux between
  the first two centres, which cannot follow the logarithmic profile.

References
----------

* D. B. Spalding,
  *A single formula for the “law of the wall”*,
  Journal of Applied Mechanics **28**, 455–458 (1961).
  https://doi.org/10.1115/1.3641728

* F. R. Menter, M. Kuntz and R. Langtry,
  *Ten years of industrial experience with the SST turbulence model*,
  Turbulence, Heat and Mass Transfer **4**, 625–632 (2003).

Run::

    uv run python validations/turbulence/wall_offset/run.py
