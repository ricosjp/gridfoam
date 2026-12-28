Weighted flux example
=====================

At a million-fold jump in diffusivity, harmonic interpolation keeps
the maximum temperature error below 1e-5. Linear interpolation gives a
larger error near the interface.

Results
-------

.. figure:: /_static/verifications/schemes/weighted_flux_example/Tprofile.png
   :alt: Temperature against z compared with the analytical profile
   :align: center
   :width: 90%

   Temperature along :math:`z` on a logarithmic temperature axis, compared
   with the analytical profile. The :math:`T=0` endpoint is outside the
   logarithmic axis.

.. figure:: /_static/verifications/schemes/weighted_flux_example/heatFlux.png
   :alt: z-component of DT grad(T) along the column
   :align: center
   :width: 90%

   :math:`z`-component of :math:`D_T \nabla T`.

On linear axes, the temperature reference has two straight segments
meeting continuously at :math:`z = 0`. The logarithmic temperature axis
reveals the small variation in the high-diffusivity layer. Harmonic
interpolation should give a smaller temperature error than linear
interpolation. The second plot evaluates
:math:`D_T\nabla T` with a Gauss linear gradient. This post-processed
quantity can have an interface spike even when the temperature improves;
it is not the conservative face flux of the assembled diffusion matrix.

**Checks**

The mean temperature error with harmonic interpolation must be lower than
with linear interpolation, and its largest error must stay below
:math:`10^{-5}`: the interface face lies midway between two cell
centers, so harmonic interpolation reproduces the piecewise-linear
profile up to the linear-solver tolerance (about :math:`3\times
10^{-6}` against the :math:`10^6` diffusivity contrast). Flux errors are reported and plotted but are
not a pass/fail criterion. The OpenFOAM ``weightedFlux`` gradient that
addresses this reconstruction error is not implemented here.

Setup
-----

.. figure:: /_static/verifications/schemes_weighted_flux_example.svg
   :alt: Two materials with fixed end temperatures, beside reference temperature plotted logarithmically against position z.
   :align: center
   :width: 100%

   Left: the two layers and heat-flow direction. Right: the analytical
   temperature with horizontal coordinate :math:`z` and a logarithmic
   temperature axis, matching the black reference curve in Results. The purple
   dashed line marks the interface.

The domain is a column along :math:`z`.  Diffusivity is
:math:`D_T = 10^6` below :math:`z = 0` and :math:`D_T = 1` above it.
Fixed temperatures are set on the ends so the exact solution is
piecewise linear in :math:`z`, continuous at the interface, with a
constant value of :math:`D_T \partial_z T`.

The scripts label :math:`D_T\,\partial_z T` as ``flux_z``. The physical
diffusive flux has the opposite sign,
:math:`q_z=-D_T\,\partial_z T`, so heat flows toward the cold lower end,
as indicated by the arrow in the schematic.

OpenFOAM's
``verificationAndValidation/schemes/weightedFluxExample`` was written
to expose exactly that failure mode: two materials meet at
:math:`z = 0` with diffusivities differing by six orders of magnitude.
The tutorial's intent is to show that harmonic / weighted flux
treatments keep :math:`D_T \partial_z T` continuous while naive
averaging does not.  This page follows the same geometry; the OpenFOAM
``Gauss weightedFlux`` scheme itself is not implemented, so that third
curve is omitted.

Reproduce
---------

Run from the repository root.

.. code-block:: console

   $ uv run python -m verifications.schemes.weighted_flux_example.run

References
----------

* OpenFOAM ``verificationAndValidation/schemes/weightedFluxExample``:
  https://develop.openfoam.com/Development/openfoam/-/tree/master/tutorials/verificationAndValidation/schemes/weightedFluxExample
