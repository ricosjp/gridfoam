.. _contributor-adding-fv-scheme:

Adding a finite-volume operator or scheme
=========================================

Finite-volume code belongs under ``gridfoam.fv``. An explicit operator returns
values or a field; an implicit operator assembles an ``FvMatrix``. Keep these
operations independent of the physical equation that uses them.

Follow the configuration path
-----------------------------

Scheme lines are parsed in ``meta/config/scheme_lines.py`` and stored on
``FvSchemesConfig``. ``FvDiscretization`` selects a term-specific entry, falling
back to ``default``. A missing entry without a default, or a selected ``none``,
raises an error. There is no additional implicit scheme default.

The configured ``fvc`` and ``fvm`` interfaces call operators supplied by
``FiniteVolumeOperatorFactory``. Implementations live under ``fv/operators/``;
cell-to-face interpolation and convection surface schemes live under
``fv/interpolate/``.

Add a scheme
------------

#. Add its serialized value to the appropriate enum in ``meta/enums.py``.
#. Parse its arguments into a typed selection in ``meta/config/scheme_lines.py``.
#. Implement the numerical behavior beside the related operators.
#. Update ``fv/factory.py`` and the relevant operator interface if needed.
#. Test parsing, lookup precedence, and the resulting numerical operator.

A new operator family also needs a configured entry point in
``fv/discretization.py``. For a time scheme, keep ``ddt`` and ``ddt_corr``
consistent and specify how many old levels the algorithm must archive.

Preserve geometry and matrix contracts
--------------------------------------

Use the grid's dtype and device. Handle internal, domain-boundary, and both
immersed-boundary sides through the existing grid and field interfaces.
Keep differentiable operations in PyTorch.

Implicit operators assemble scalar LDU coefficients and a source with the
transported field's component shape. Boundary contributions use the evaluated
condition, including its treatment of reverse flow. Leave fixed-cell
constraints to the equation solve helpers after all terms have been combined.
Retain explicit face-flux corrections when matrix flux reconstruction needs
them. See :ref:`architecture-data-contracts` for shapes and constraint details.

Check numerical behavior
------------------------

Start with constant and linear fields whose expected result is known. Then
check the behavior the scheme is intended to improve: conservation,
convergence, boundedness, or symmetry. Cover scalar and multi-component fields
and the relevant boundary types. Corrected schemes also need non-orthogonal
or hanging-face geometry.

Test an operator on a small grid in ``tests/unit/fv/operators/`` and
interpolation in ``tests/unit/fv/interpolate/``. Test scheme parsing in
``tests/unit/meta/config/``. For a complete case, use
``tests/integration/runner/``. Include gradient checks when the scheme
participates in a differentiable path.
