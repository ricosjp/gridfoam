Divergence example
==================

The limited schemes transport a sharper front than upwind. Compare
the overshoots on the two sides of the jump before choosing a scheme.

Results
-------

.. figure:: /_static/verifications/schemes/divergence_example/profile.png
   :alt: Scalar profiles along the diagonal for several convection schemes
   :align: center
   :width: 90%

   Diagonal sample of the transported scalar for each scheme.

The horizontal axis is distance along the sample line; the vertical
axis is the scalar.  The exact answer is a jump from 1 to 0 at the
midpoint.

**Checks**

The run fails when

* any scheme is not finite or does not put the high value above the
  diagonal,
* any scheme other than upwind has a mean error of at least 0.6 times
  the upwind error (observed at most 0.47 times, Minmod),
* a TVD limiter (Minmod, SuperBee, vanLeer, limitedLinear 1) leaves
  :math:`[0, 1]` by more than :math:`10^{-6}`, or limitedLinear 0.2 by
  more than :math:`5\times 10^{-3}`.

Unlimited linear schemes may overshoot.

Setup
-----

.. figure:: /_static/verifications/schemes_divergence_example.svg
   :alt: Diagonally advected scalar front with a perpendicular sample line, beside the reference step along that line.
   :align: center
   :width: 100%

   Left: the ideal front and the dashed sample line from :math:`(0,1)` to
   :math:`(1,0)`. Right: the reference step along that line, with distance
   from 0 to :math:`\sqrt{2}` as in Results.

A uniform velocity :math:`\mathbf{U} = (1, 1, 0)` advects the scalar at
45 degrees on a unit square.  The left inlet carries 1 and the bottom
inlet 0, so a front leaves the corner :math:`(0, 0)`; the sample line runs
from :math:`(0, 1)` to :math:`(1, 0)`.  The exact steady solution is a
unit step at the midpoint of that line.

Each implemented ``div(phi, ...)`` scheme is integrated with 200 Euler
steps of :math:`\Delta t = 0.01` on a :math:`32\times 32` mesh, and the
profile is sampled bilinearly from the cell values.  The OpenFOAM
tutorial uses :math:`50\times 50`, :math:`\Delta t = 0.005`, end time
100 and ``cellPoint`` sampling; the front is steady well before
:math:`t = 2`, so the comparison is the same.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.schemes.divergence_example.run

References
----------

* OpenFOAM ``verificationAndValidation/schemes/divergenceExample``:
  https://develop.openfoam.com/Development/openfoam/-/tree/master/tutorials/verificationAndValidation/schemes/divergenceExample
