.. _user-methods:

Numerical methods
=================

Choose how to advance the flow in ``simulator.fvSolution`` and how to
approximate each spatial and time derivative in ``simulator.fvSchemes``.

Choose the coupling algorithm
-----------------------------

For incompressible flow, include exactly one of ``SIMPLE``, ``PISO``, or
``PIMPLE`` under ``fvSolution``. SIMPLE advances a steady iteration. PISO
advances a transient step with pressure correctors. PIMPLE adds outer
iterations within each transient step.

SIMPLE and PIMPLE accept ``consistent: true`` for SIMPLEC coupling. PISO does
not have this option. ``potentialFlow`` enables optional potential-flow
initialization, and ``adjustPhi`` controls the associated continuity-flux
adjustment.

The cavity uses the following pressure corrections within each time step.

.. literalinclude:: ../../../../examples/cavity/gridfoam/case.yaml
   :language: yaml
   :start-at: PISO:
   :end-before: adjustPhi:
   :dedent: 4

See :doc:`convergence` for linear solver selection and early stopping.

Choose discretization schemes
-----------------------------

Each ``fvSchemes`` dictionary contains a ``default`` and optional entries for
particular terms. A named entry takes precedence over ``default``. For
example, ``ddt(U)`` selects the time scheme for velocity. A selected ``none``
entry, or a missing entry without a default, raises an error when that term
is needed.

Copy scheme names from a current case. Common choices include ``Euler`` or
``backward`` for time derivatives, ``Gauss linear`` or ``leastSquares`` for
gradients, and ``Gauss upwind`` for convection. Names are case-sensitive.

Second-order time integration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``backward`` for second-order backward differentiation (BDF2).

.. code-block:: yaml

   simulator:
     fvSchemes:
       ddtSchemes:
         default: backward

For constant time steps,
BDF2 uses ``(1.5*q_new - 2*q_old + 0.5*q_older) / deltaT``. Its coefficients
also account for unequal consecutive step sizes. The first step uses Euler
because a second previous level is not yet available.

PISO and PIMPLE archive velocity and flux together once per time step,
regardless of the number of correctors. When assembling a transient equation
manually, use ``CellField.store_old_time`` to retain the levels required by
the scheme before advancing the field. The time derivative and flux
correction must use matching histories and step sizes.

Geometry changes that discard history restart with Euler. Repeated remeshing
therefore does not retain second-order time accuracy. The time operators
assume stationary cell volumes between stored levels. They do not include
moving-volume ALE terms or conservative transfer of two old mesh histories.

Discontinuous diffusion coefficients
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When scalar diffusivity jumps between cells, harmonic interpolation combines
the two cell values using their distances from the face. The harmonic mean is
``(d_O + d_N) / (d_O/gamma_O + d_N/gamma_N)``. This represents materials in
series with a common diffusion flux.

Select the scheme for a diffusivity field ``gamma`` and transported field ``T``
with the following entry.

.. code-block:: yaml

   simulator:
     fvSchemes:
       laplacianSchemes:
         default: Gauss linear corrected
         laplacian(gamma,T): Gauss harmonic corrected

The key includes both field names when diffusivity is a ``CellField``.
For a numeric diffusivity, it uses only the transported field,
``laplacian(T)``. ``Gauss harmonic uncorrected`` omits the explicit geometric
correction.

Harmonic interpolation requires finite, nonnegative scalar diffusivity.
A zero coefficient blocks diffusion through the affected internal face.
Boundary diffusivity uses the adjacent cell value. The scheme does not locate
an interface inside a cell, represent contact resistance, or provide an
anisotropic diffusion model. Check convergence when a material interface
also crosses skewed faces.
