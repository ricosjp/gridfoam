.. _architecture-data-contracts:

Data contracts
==============

These contracts are shared across operators, solvers, and algorithms. Prefer
the public types in :doc:`../../api_reference/core` when linking from other
pages.

Cell fields and history
-----------------------

``CellField.data`` has shape ``(C, *component_shape)``, where ``C`` is the
number of cells. A field also carries physical dimensions, a name, boundary
conditions, and optional history. The runner constructs configured fields;
they do not register themselves on the grid.

Methods such as ``with_data`` return a new field. ``with_data`` retains the
boundary conditions but drops their evaluated values, which must be refreshed
before an operator needs them. Arithmetic produces calculated fields.

``store_old_time(dt, levels=...)`` returns a field with archived time levels.
``old_time`` links to the previous field and ``delta_t0`` stores the associated
interval. ``prev_iter`` is separate history used for relaxation. PISO and
PIMPLE archive the transient state once per time step.

A Crank–Nicolson derivative history is a frozen ``CrankNicolsonMemory`` keyed
by the unknown's name. The ``ddtCorr`` history of ``U`` and ``phi`` is a
separate ``DdtCorrMemory``. Both travel together as one frozen
``TimeHistory`` in ``CouplingState.history`` and ``SimulationState.history``;
its docstring lists, per unknown, who stores the old level and who advances
the history. Right after ``store_old_time``, ``advance``
returns the history of the new step. Whoever stores the old level
advances the history, exactly once: advancing twice for the same stored level
raises. ``ddt`` and ``ddtCorr`` only read it and reject a history that was
not advanced for the field's ``old_time``.

Face fields
-----------

``FaceField`` keeps four blocks:

* ``single`` for ordinary internal faces;
* ``domain`` for domain-boundary faces;
* ``immersed_owner`` and ``immersed_neighbour`` for the two immersed sides.

:meth:`~gridfoam.core.fields.FaceField.pack` concatenates them in that order.
``grid.packed_face_rows`` gives the total row count. Preserve these distinctions
when writing an operator: an immersed boundary side is not an ordinary
internal face.

Derived data
------------

``grid.cache`` holds quantities derived from that grid, including least-squares
geometry and solver-related topology. Replacing the grid after a geometry or
device change must also replace those cached quantities.

``BoundaryField`` separates patch conditions from their evaluated values and
coefficients. Re-evaluate coupled boundaries when their input fields change.
Prescribed values and their autograd graph must come from the current fields.

Matrices and equations
----------------------

``FvMatrix`` stores LDU coefficients, boundary contributions, a source tensor,
and an optional explicit face-flux correction. Matrix arithmetic combines
equation terms. Implementations of ``IEquation`` assemble those terms;
``WeightedEquation`` weights, relaxes and solves them.

``solve_relaxed`` applies immersed fixed-cell constraints after the full
equation has been assembled and relaxed. Retain the original matrix when
reconstructing physical fluxes; eliminating constrained rows and columns
changes its face couplings. See `Immersed Dirichlet constraints`_ below.

Physical tensor layout
----------------------

Every physical array has shape ``(N,) + component_shape``. The entity axis is
first; there is no feature axis in gridfoam. Spatial dimension is currently
three, including cases with empty patches that represent two-dimensional
flow.

.. list-table:: Physical shapes
   :header-rows: 1

   * - Quantity
     - ``component_shape``
     - Array shape
   * - Scalar
     - ``()``
     - ``(N,)``
   * - Vector
     - ``(3,)``
     - ``(N, 3)``
   * - Rank-two tensor
     - ``(3, 3)``
     - ``(N, 3, 3)``

``component_shape`` describes the trailing tensor axes. Keep scalar fields
as ``(N,)`` and tensor fields in their physical shape. For example, given a
prepared ``grid``:

.. code-block:: python

   from gridfoam.core.fields import CellField
   from gridfoam.utils.dimensions import dimKinematicPressure, dimVelocity

   p = CellField.uniform(grid, 0.0, dimKinematicPressure, name="p")
   U = CellField.uniform(grid, [1.0, 0.0, 0.0], dimVelocity, name="U")

These fields have no boundary conditions yet. Supply ``boundary_conditions``
when constructing fields that will be used in boundary-aware operators.

Initial and prescribed boundary values omit the entity axis too. In YAML,
write ``internal: 0.0`` and ``value: 0.0`` for scalars, and nested lists for
tensors. A uniform scalar tensor, such as molecular viscosity or a trainable
scalar boundary value, has shape ``()``.

``grad`` appends the differentiation axis:
``grad(U).data[n, i, j] = dU_i/dx_j``. Interpolation, normal derivatives,
time derivatives and scalar-coefficient diffusion preserve physical tensor
axes. ``fvc.div`` integrates an already projected face flux per cell volume,
preserving that flux's tensor axes; it does not perform an additional spatial
contraction. ``fvm.div`` takes scalar advecting flux and a transported field.
Velocity reconstruction and flux construction require a vector velocity and
scalar volumetric flux. Slip boundaries support scalars and vectors; fixed
flux pressure requires a scalar pressure.

Volumes, area magnitudes, distances, interpolation weights, and shared LDU
coefficients are entity scalars ``(N,)``. Boundary reference values and gradients
carry the target field's tensor axes; mixing fractions broadcast to those axes. Matrix sources,
solutions, face corrections, histories and cached values preserve those axes.
Solvers iterate physical component indices and solve each scalar component
as ``(N_cell,)``. Adjoint gradients sum over all physical tensor axes for the
shared scalar LDU coefficients.

Separate shape alignment from physical formulas. Use
``gridfoam.utils.broadcast.broadcast_to`` to align an entity scalar
``(N,)`` with the rank of a physical field by adding trailing singleton axes.
Then write the formula with ordinary arithmetic:

.. code-block:: python

   from gridfoam.utils.broadcast import broadcast_to

   f = broadcast_to(fraction, psi_owner)
   distance = broadcast_to(mag_d, psi_owner)
   neumann_value = psi_owner + distance * ref_grad
   psi_boundary = f * ref_value + (1.0 - f) * neumann_value

For known axes, show the axis layout explicitly: ``coeff[:, None]`` changes
``(N,)`` to ``(N, 1)`` for vectors, and ``coeff[:, None, None]`` produces
``(N, 1, 1)`` for rank-two tensors. Use reductions such as
``(a * b).sum(dim=-1)`` to obtain the desired shape directly. Select a single
component by indexing instead of creating and then removing singleton axes;
keep the entity axis even when ``N == 1``. Add shape comments where the axis
relationship is more involved.

For rank-generic contractions and outer products,
use explicit ``einsum`` indices when they make the axis relationships clearer:
``torch.einsum("n...j,nj->n...", gradient, displacement)`` contracts the last
differentiation axis, while ``torch.einsum("n...,nj->n...j", value, area_vector)``
appends a spatial axis. Keep physical formulas visible at the call site instead
of wrapping multiplication or tensor products in helpers.

Singleton broadcast views are local temporaries, never stored field or
geometry layouts. Retain the original ``(N,)`` coefficients for scalar matrix
assembly and cached boundary states.
Conversions required by external formats belong at their boundary; for
example, VTK export flattens tensor components in the writer only.

For machine learning, ``field.data[..., None]`` appends a single feature
axis. ``torch.stack([a.data, b.data], dim=-1)`` groups fields sharing a grid
and tensor shape into features. ``ml_values[..., feature_index]`` selects a
feature without changing the physical tensor axes; use it when returning
values to gridfoam.

Boundary convection
-------------------

``fvm.div`` assembles boundary convection using the value-fraction contract.
On domain and immersed boundaries, it uses the value prescribed by the
boundary condition for either flux direction. Dirichlet conditions supply
the fixed value; zero-gradient conditions supply the adjacent cell value.
``inletOutlet`` itself selects zero gradient on outflow and the prescribed
value on reverse inflow. A nonzero Neumann gradient contributes through
the cell-to-boundary extrapolation, including on outflow.

Immersed Dirichlet constraints
------------------------------

AP geometry stores actual ray distances in ``ap_dist_owner_to_bnd`` and
``ap_dist_neighbour_to_bnd``. The boolean arrays ``ap_owner_near_boundary``
and ``ap_neighbour_near_boundary`` identify candidate boundary cells. All
four arrays have shape ``(F_immersed,)``. They replace the former boundary
and cell ghost weights; Fluxel and gridfoam must be updated together.

For cell width ``dx`` and the largest domain extent ``L``, Fluxel marks
``distance / dx <= dx / L``. This is the condition in Gibou et al.,
*A Second Order Accurate Symmetric Discretization of the Poisson Equation
on Irregular Domains*, p. 8, expressed in coordinates normalized by ``L``.
Distances are never replaced by cell widths, including at zero distance.
The flags describe geometry only: Neumann or partially mixed conditions
are not converted into Dirichlet constraints. A partially mixed condition
at exactly zero distance raises ``ValueError`` because its value contribution
cannot be evaluated by division by the distance.

The equation solve helpers apply near-boundary Dirichlet constraints
**after** assembling and relaxing the full equation and its explicit sources.
When constraints are present, ``FvMatrix.with_fixed_values`` creates a separate
solve matrix: prescribed columns move to the source, both
row and column couplings are removed, and the prescribed row becomes a
scaled identity row. Symmetry is preserved. Nonzero diagonal entries are
retained; zero entries use a unit value with the sign of the diagonal sum
(positive if zero). Tensor components share the same constrained cells.
When multiple Dirichlet faces constrain one cell, the closest hit supplies
the value (ties follow boundary-batch/face order). The evaluated boundary
retains all contributing patch sides and their local face indices in
``BoundaryEvaluation.fixed_faces`` for flux reconstruction.

The original matrix remains available for physical flux reconstruction;
using the eliminated solve matrix for this would lose internal face fluxes.
At ordinary immersed faces, diffusion uses ``gamma * area / distance``
exactly once. On snapped Dirichlet cells the Poisson row no longer specifies
a flux balance: the pressure correction recovers the total near-boundary
flux from that cell's mass balance, distributing it over its near Dirichlet
faces in proportion to area. This preserves cell continuity but is not a
pointwise, second-order approximation of the boundary-normal derivative.
For a general Poisson solve with an incoming flux, ``solve_poisson`` restores
the diffusive flux to match the prescribed right-hand side before subtracting
it. The updated flux then has divergence ``div(phi_in) - rhs`` up to solver
tolerance, including in constrained cells.

The placeholder zero returned by ``sn_grad`` on snapped Dirichlet faces
must not be interpreted as an imposed Neumann condition. The original
paper's second-order result concerns the solution of its Dirichlet Poisson
problem, not a general guarantee for gradients or Navier--Stokes solutions.

Momentum assembly retains the pressure-free equation. ``add_source`` creates
an independent predictor matrix with the integrated pressure force added to
its right-hand side, preserving autograd connections and face corrections.
Cell constraints are applied to the predictor after adding pressure, and
separately to the pressure-free equation used for ``H/A``.
Explicit velocity correction and pressure relaxation reapply the prescribed
cell values. Boundary-snapping choices are discrete geometry decisions;
autograd differentiates the equation and prescribed values for fixed choices.

Reference: https://physbam.stanford.edu/papers/cam2000-37.pdf
