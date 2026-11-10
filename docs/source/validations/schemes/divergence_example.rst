Divergence example
==================

Path
  ``validations/schemes/divergence_example/``

Purpose
-------

Check that convective discretisations of
:math:`\partial_t \phi + \nabla\cdot(\mathbf{u}\phi) = 0` transport a
passive scalar without destroying a sharp front for the schemes
gridfoam implements.

Benchmark origin
----------------

OpenFOAM ships
``verificationAndValidation/schemes/divergenceExample`` so that every
supported ``div`` scheme can be compared on one problem: a unit step
advected diagonally across a square.  The intent is not a physical
experiment but a controlled illustration of numerical diffusion versus
oscillation—upwind smears, unlimited linear schemes ring, limited and
TVD schemes stay sharper and bounded.  This validation mirrors that
tutorial for the schemes gridfoam implements.

Method
------

.. figure:: /_static/validations/schemes_divergence_example.svg
   :alt: Diagonally advected scalar front with a perpendicular sample line, beside the reference step along that line.
   :align: center
   :width: 100%

   Left: the ideal front and the dashed sample line from :math:`(0,1)` to
   :math:`(1,0)`. Right: the reference step along that line, with distance
   from 0 to :math:`\sqrt{2}` as in Results.

A uniform velocity :math:`\mathbf{U} = (1, 1, 0)` advects the scalar at
45 degrees on a unit square.  The inlet face carries a step profile;
the sample line runs from :math:`(0, 1)` to :math:`(1, 0)`.  The exact
solution after the travel time of the tutorial is a unit step at the
midpoint of that line.

Each implemented ``div(phi, ...)`` scheme is integrated for a fixed
number of Euler steps.  Bounded schemes (upwind, limitedLinear, TVD
limiters) should keep the scalar in :math:`[0, 1]`.  Unlimited linear
schemes may overshoot.

Results
-------

.. figure:: /_static/validations/schemes/divergence_example/profile.png
   :alt: Scalar profiles along the diagonal for several convection schemes
   :align: center
   :width: 90%

   Diagonal sample of the transported scalar for each scheme.

How to read the figure
  The horizontal axis is distance along the sample line; the vertical
  axis is the scalar.  The exact answer is a jump from 1 to 0 at the
  midpoint.

What good looks like
  Upwind is the most diffusive and smears the front.  Limited and TVD
  schemes keep a sharper jump and stay near :math:`[0, 1]`.  Pure
  linear / linearUpwind may ring around the discontinuity; that is
  expected and is why the OpenFOAM tutorial compares many schemes on
  the same plot.

References
----------

* OpenFOAM ``verificationAndValidation/schemes/divergenceExample``:
  https://develop.openfoam.com/Development/openfoam/-/tree/master/tutorials/verificationAndValidation/schemes/divergenceExample

Run::

    uv run python validations/schemes/divergence_example/run.py
