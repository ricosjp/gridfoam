"""Boundary evaluation and assembly in ``gridfoam.boundary.correct``.

Covers local and coupled evaluation, face values and implicit
coefficients, calculated fields, immersed fixed cells, and the
flux-driven ``correct_inlet_outlet`` wrapper.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from tests.helpers.devices import assert_matches_cuda
from tests.helpers.grids import immersed_plane_grid, make_grid
from torch import Tensor

from gridfoam.boundary.conditions.basic import (
    CalculatedBC,
    DirichletBC,
    EmptyBC,
    NeumannBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.flow import (
    InletOutletBC,
    PressureInletOutletVelocityBC,
)
from gridfoam.boundary.conditions.interfaces import (
    BoundaryCondition,
    BoundaryInputs,
    CoupledBoundaryCondition,
    Evaluation,
)
from gridfoam.boundary.conditions.wall import NutKWallFunctionBC
from gridfoam.boundary.correct import (
    apply_fixed_cells,
    correct_boundary,
    correct_coupled_boundary,
    correct_inlet_outlet,
    evaluate_boundaries,
    evaluate_local_boundaries,
)
from gridfoam.core.fields.boundary import require_boundary
from gridfoam.core.fields.cell import CellField
from gridfoam.core.fields.face import FaceField
from gridfoam.core.grid.axis_projected import AxisProjectedGrid
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.enums import (
    BoundaryConditionType,
    BoundaryKind,
    DomainBoundaryPatch,
    FaceSide,
)
from gridfoam.utils.dimensions import dimless, dimVelocity, dimVolumetricFlux

_DOMAIN = BoundaryKind.DOMAIN
_IMMERSED = BoundaryKind.IMMERSED
_OWNER = FaceSide.OWNER
_NEIGHBOUR = FaceSide.NEIGHBOUR
_X_MINUS = DomainBoundaryPatch.X_MINUS
_X_PLUS = DomainBoundaryPatch.X_PLUS
_EMPTY = (DomainBoundaryPatch.Z_MINUS, DomainBoundaryPatch.Z_PLUS)
_WALLS = (
    DomainBoundaryPatch.X_MINUS,
    DomainBoundaryPatch.X_PLUS,
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
)
_IB = "_default"
# Flux on the four x+ faces: negative is inflow, zero counts as outflow.
_SIGNS = [-1.0, 2.0, -0.5, 0.0]
_INFLOW = [True, False, True, False]


def _ramp(grid: AxisProjectedGrid) -> Tensor:
    return grid.cell_centers[:, 0] + 2.0 * grid.cell_centers[:, 1]


def _field(
    grid: AxisProjectedGrid,
    overrides: Mapping[PatchName, BoundaryCondition] | None = None,
    data: Tensor | None = None,
) -> CellField:
    """Ramp with zero gradient walls, empty z patches and ``overrides``."""
    conditions: dict[PatchName, BoundaryCondition] = {
        name: EmptyBC() if name in _EMPTY else ZeroGradientBC()
        for name in grid.patches
    }
    conditions.update(overrides or {})
    values = _ramp(grid) if data is None else data
    return CellField(grid, values, dimless).with_boundary_conditions(conditions)


def _x_plus(faces: FaceField) -> Tensor:
    patch = faces.grid.patches[_X_PLUS][0]
    return faces.boundary_side(_DOMAIN, _OWNER)[patch.idx]


def _scalar(value: float) -> Tensor:
    return torch.tensor(value, dtype=torch.float64)


def _immersed_field(
    grid: AxisProjectedGrid, condition: BoundaryCondition
) -> CellField:
    conditions: dict[PatchName, BoundaryCondition] = {
        name: ZeroGradientBC() for name in grid.patches
    }
    conditions[_IB] = condition
    data = torch.arange(grid.num_cells, dtype=grid.dtype, device=grid.device)
    return CellField(grid, data, dimless).with_boundary_conditions(conditions)


class _RecordingBC(CoupledBoundaryCondition):
    """Coupled condition that stores the inputs it was handed."""

    type = BoundaryConditionType.FIXED_VALUE

    def __init__(self) -> None:
        self.seen: list[BoundaryInputs] = []

    def evaluate_with(
        self, field: CellField, patch: PatchFaces, inputs: BoundaryInputs
    ) -> Evaluation:
        self.seen.append(inputs)
        return ZeroGradientBC().evaluate(field, patch)


def _outflow(grid: AxisProjectedGrid) -> FaceField:
    """Unit flux leaving through every face."""
    return FaceField.filled(grid, dimVolumetricFlux, 1.0)


def _phi(grid: AxisProjectedGrid, outlet: list[float]) -> FaceField:
    """Zero flux except ``outlet`` on the x+ faces."""
    phi = FaceField.zeros(grid, dimVolumetricFlux)
    patch = grid.patches[_X_PLUS][0]
    domain = phi.domain.clone()
    domain[patch.idx] = torch.tensor(
        outlet, dtype=grid.dtype, device=grid.device
    )
    return phi.with_boundary_side(patch.kind, patch.side, domain)


def _inlet_outlet_field(grid: AxisProjectedGrid) -> CellField:
    """y-ramp with ``inletOutlet`` (inlet value 5) on x+."""
    data = grid.cell_centers[:, 1].clone()
    return _field(grid, {_X_PLUS: InletOutletBC(_scalar(5.0))}, data)


class TestNumerics:
    def test_local_evaluation_keys_cover_nonempty_local_patches(self) -> None:
        grid = make_grid()
        evaluated = evaluate_local_boundaries(_field(grid))
        assert set(evaluated) == {(name, _DOMAIN, _OWNER) for name in _WALLS}

    def test_local_evaluation_results_match_condition(self) -> None:
        grid = make_grid()
        field = _field(grid, {_X_PLUS: DirichletBC(_scalar(3.0))})
        fraction, ref_v, _ = evaluate_local_boundaries(field)[
            _X_PLUS, _DOMAIN, _OWNER
        ]
        assert fraction.tolist() == [1.0] * 4
        assert ref_v.tolist() == [3.0] * 4

    def test_calculated_field_has_no_local_evaluation(self) -> None:
        grid = make_grid()
        field = correct_boundary(_field(grid)) * 2.0
        assert field.calculated
        assert evaluate_local_boundaries(field) == {}

    def test_field_without_boundary_has_no_local_evaluation(self) -> None:
        grid = make_grid()
        field = CellField(grid, _ramp(grid), dimless)
        assert evaluate_local_boundaries(field) == {}

    def test_coupled_condition_receives_the_inputs(self) -> None:
        grid = make_grid()
        recorder = _RecordingBC()
        inputs = BoundaryInputs(sigma=2.0)
        evaluated = evaluate_boundaries(
            _field(grid, {_X_PLUS: recorder}), inputs
        )
        patch = grid.patches[_X_PLUS][0]
        assert (_X_PLUS, patch.kind, patch.side) in evaluated
        assert recorder.seen == [inputs]

    def test_substitute_is_evaluated_in_place_of_coupled_type(self) -> None:
        field = _field(make_grid(), {_X_PLUS: InletOutletBC(_scalar(1.0))})
        substituted = evaluate_boundaries(
            field, substitutes={InletOutletBC: ZeroGradientBC()}
        )
        patch = field.grid.patches[_X_PLUS][0]
        key = (_X_PLUS, patch.kind, patch.side)
        expected = ZeroGradientBC().evaluate(field, patch)
        for got, want in zip(substituted[key], expected, strict=True):
            torch.testing.assert_close(got, want)

    def test_calculated_field_skips_coupled_evaluation(self) -> None:
        # A calculated field keeps its data, so a coupled condition on it
        # is not evaluated and its missing flux is not an error.
        grid = make_grid()
        field = _field(grid, {_X_PLUS: InletOutletBC(_scalar(1.0))})
        derived = (
            correct_coupled_boundary(field, BoundaryInputs(phi=_outflow(grid)))
            * 2.0
        )
        assert derived.calculated
        assert evaluate_boundaries(derived) == {}

    def test_dirichlet_patch_coefficients_impose_value(self) -> None:
        grid = make_grid()
        field = _field(grid, {_X_PLUS: DirichletBC(_scalar(2.0))})
        values = require_boundary(correct_boundary(field))
        assert _x_plus(values.psi).tolist() == [2.0] * 4
        assert _x_plus(values.value_internal).tolist() == [0.0] * 4
        assert _x_plus(values.value_boundary).tolist() == [2.0] * 4
        assert _x_plus(values.gradient_internal).tolist() == [-8.0] * 4
        assert _x_plus(values.gradient_boundary).tolist() == [16.0] * 4
        assert values.implicit

    def test_neumann_patch_coefficients_impose_gradient(self) -> None:
        grid = make_grid()
        field = _field(grid, {_X_PLUS: NeumannBC(_scalar(3.0))})
        values = require_boundary(correct_boundary(field))
        owner = field.data[grid.patches[_X_PLUS][0].adj_cells]
        torch.testing.assert_close(_x_plus(values.psi), owner + 0.375)
        assert _x_plus(values.value_internal).tolist() == [1.0] * 4
        assert _x_plus(values.value_boundary).tolist() == [0.375] * 4
        assert _x_plus(values.gradient_internal).tolist() == [0.0] * 4
        assert _x_plus(values.gradient_boundary).tolist() == [3.0] * 4

    @pytest.mark.parametrize("name", _WALLS)
    def test_value_coefficients_reproduce_face_value(
        self, name: DomainBoundaryPatch
    ) -> None:
        grid = make_grid()
        field = _field(grid, {_X_PLUS: DirichletBC(_scalar(-1.0))})
        values = require_boundary(correct_boundary(field))
        patch = grid.patches[name][0]

        def faces(coefficients: FaceField) -> Tensor:
            return coefficients.boundary_side(_DOMAIN, _OWNER)[patch.idx]

        owner = field.data[patch.adj_cells]
        face = faces(values.value_internal) * owner + faces(
            values.value_boundary
        )
        torch.testing.assert_close(face, faces(values.psi))
        gradient = faces(values.gradient_internal) * owner + faces(
            values.gradient_boundary
        )
        torch.testing.assert_close(
            gradient, (faces(values.psi) - owner) / patch.mag_d
        )

    def test_empty_patch_keeps_cell_value_with_zero_coefficients(
        self,
    ) -> None:
        grid = make_grid()
        field = _field(grid)
        values = require_boundary(correct_boundary(field))
        patch = grid.patches[DomainBoundaryPatch.Z_PLUS][0]
        psi = values.psi.boundary_side(_DOMAIN, _OWNER)[patch.idx]
        torch.testing.assert_close(psi, field.data[patch.adj_cells])
        for coefficients in (
            values.value_internal,
            values.value_boundary,
            values.gradient_internal,
            values.gradient_boundary,
        ):
            side = coefficients.boundary_side(_DOMAIN, _OWNER)
            assert not bool(side[patch.idx].any())

    def test_internal_faces_carry_no_coefficients(self) -> None:
        grid = make_grid()
        values = require_boundary(correct_boundary(_field(grid)))
        assert not bool(values.value_internal.single.any())
        assert not bool(values.psi.single.any())

    def test_calculated_field_is_returned_unchanged(self) -> None:
        grid = make_grid()
        field = correct_boundary(_field(grid)) + 1.0
        assert correct_boundary(field) is field

    def test_calculated_patch_disables_implicit_coefficients(self) -> None:
        grid = make_grid()
        field = _field(grid, {_X_PLUS: CalculatedBC(_scalar(4.0))})
        assert not require_boundary(correct_boundary(field)).implicit

    @pytest.mark.parametrize(
        ("fraction", "expected"),
        [(1.0, 7.0), (0.0, None), (0.5, None)],
    )
    def test_explicit_evaluation_overrides_local_result(
        self, fraction: float, expected: float | None
    ) -> None:
        grid = make_grid()
        field = _field(grid)
        evaluations = evaluate_local_boundaries(field)
        ones = torch.ones(4, dtype=grid.dtype)
        evaluations[_X_PLUS, _DOMAIN, _OWNER] = (
            fraction * ones,
            7.0 * ones,
            2.0 * ones,
        )
        psi = _x_plus(
            require_boundary(correct_boundary(field, evaluations)).psi
        )
        owner = field.data[grid.patches[_X_PLUS][0].adj_cells]
        blended = fraction * 7.0 + (1.0 - fraction) * (owner + 0.125 * 2.0)
        if expected is not None:
            assert psi.tolist() == [expected] * 4
        torch.testing.assert_close(psi, blended)

    def test_immersed_dirichlet_snaps_cell_on_plane(
        self, tmp_path: Path
    ) -> None:
        grid = immersed_plane_grid(tmp_path, 8, 0.0)
        field = correct_boundary(
            _immersed_field(grid, DirichletBC(_scalar(5.0)))
        )
        values = require_boundary(field)
        assert values.fixed_cells.tolist() == [3]
        assert values.fixed_values.tolist() == [5.0]
        assert values.psi.boundary_side(_IMMERSED, _OWNER).tolist() == [
            5.0,
            5.0,
        ]
        gradient = values.gradient_internal.boundary_side(_IMMERSED, _OWNER)
        assert gradient.tolist() == [-8.0, 0.0]

    def test_immersed_apply_fixed_cells_imposes_value(
        self, tmp_path: Path
    ) -> None:
        grid = immersed_plane_grid(tmp_path, 8, 0.0)
        field = correct_boundary(
            _immersed_field(grid, DirichletBC(_scalar(5.0)))
        )
        fixed = apply_fixed_cells(field)
        expected = field.data.clone()
        expected[3] = 5.0
        torch.testing.assert_close(fixed.data, expected)

    def test_immersed_neumann_fixes_no_cell(self, tmp_path: Path) -> None:
        grid = immersed_plane_grid(tmp_path, 8, 0.0)
        field = correct_boundary(_immersed_field(grid, NeumannBC(_scalar(1.0))))
        assert require_boundary(field).fixed_cells.numel() == 0
        assert apply_fixed_cells(field) is field

    def test_apply_fixed_cells_without_fixed_cells_returns_field(self) -> None:
        grid = make_grid()
        field = _field(grid)
        assert apply_fixed_cells(field) is field

    def test_immersed_off_plane_cut_fixes_no_cell(self, tmp_path: Path) -> None:
        grid = immersed_plane_grid(tmp_path, 8, 0.3)
        field = correct_boundary(
            _immersed_field(grid, DirichletBC(_scalar(5.0)))
        )
        assert require_boundary(field).fixed_cells.numel() == 0

    def test_inlet_outlet_follows_flux_sign(self) -> None:
        grid = make_grid()
        field = _inlet_outlet_field(grid)
        corrected = correct_inlet_outlet(field, _phi(grid, _SIGNS))
        values = require_boundary(corrected)
        owner = field.data[grid.patches[_X_PLUS][0].adj_cells]
        inflow = torch.tensor(_INFLOW)
        expected = torch.where(inflow, 5.0, owner)
        torch.testing.assert_close(_x_plus(values.psi), expected)
        assert _x_plus(values.value_internal).tolist() == [
            0.0 if flag else 1.0 for flag in _INFLOW
        ]

    def test_coupled_correction_also_assembles_local_conditions(self) -> None:
        grid = make_grid()
        field = _field(
            grid,
            {
                _X_PLUS: InletOutletBC(_scalar(5.0)),
                _X_MINUS: DirichletBC(_scalar(-2.0)),
            },
            grid.cell_centers[:, 1].clone(),
        )
        corrected = correct_inlet_outlet(field, _phi(grid, _SIGNS))
        patch = grid.patches[_X_MINUS][0]
        psi = require_boundary(corrected).psi.boundary_side(_DOMAIN, _OWNER)
        assert psi[patch.idx].tolist() == [-2.0] * 4

    def test_vector_inflow_blends_each_component(self) -> None:
        """Inflow keeps the normal component and fixes tangential ones to 0."""
        grid = make_grid()
        data = torch.tensor(
            [1.0, 2.0, 3.0], dtype=grid.dtype, device=grid.device
        ).expand(grid.num_cells, 3)
        conditions: dict[PatchName, BoundaryCondition] = {
            name: EmptyBC() if name in _EMPTY else ZeroGradientBC()
            for name in grid.patches
        }
        conditions[_X_PLUS] = PressureInletOutletVelocityBC()
        field = CellField(
            grid, data.clone(), dimVelocity
        ).with_boundary_conditions(conditions)
        corrected = correct_inlet_outlet(field, _phi(grid, [-1.0] * 4))
        expected = torch.tensor([1.0, 0.0, 0.0], dtype=grid.dtype)
        torch.testing.assert_close(
            _x_plus(require_boundary(corrected).psi), expected.expand(4, 3)
        )

    def test_coupled_correction_without_coupled_conditions_matches_local(
        self,
    ) -> None:
        grid = make_grid()
        field = _field(
            grid,
            {_X_PLUS: DirichletBC(_scalar(1.0))},
            grid.cell_centers[:, 0].clone(),
        )
        flux = correct_inlet_outlet(field, _phi(grid, _SIGNS))
        plain = correct_boundary(field)
        torch.testing.assert_close(
            require_boundary(flux).psi.domain,
            require_boundary(plain).psi.domain,
        )


class TestErrorHandling:
    def test_mixed_fraction_at_zero_distance_raises(
        self, tmp_path: Path
    ) -> None:
        grid = immersed_plane_grid(tmp_path, 8, 0.0)
        field = _immersed_field(grid, DirichletBC(_scalar(5.0)))
        evaluations = evaluate_local_boundaries(field)
        half = torch.full((2,), 0.5, dtype=grid.dtype)
        for side in (_OWNER, _NEIGHBOUR):
            evaluations[_IB, _IMMERSED, side] = (half, half, half)
        with pytest.raises(ValueError, match="zero distance"):
            correct_boundary(field, evaluations)

    def test_missing_patch_evaluation_raises_key_error(self) -> None:
        grid = make_grid()
        field = _field(grid)
        evaluations = evaluate_local_boundaries(field)
        del evaluations[_X_PLUS, _DOMAIN, _OWNER]
        with pytest.raises(KeyError):
            correct_boundary(field, evaluations)

    def test_missing_coupled_input_error_names_the_condition(self) -> None:
        field = _field(make_grid(), {_X_PLUS: InletOutletBC(_scalar(1.0))})
        with pytest.raises(ValueError, match="inletOutlet requires phi"):
            evaluate_boundaries(field, BoundaryInputs())

    def test_missing_coupled_field_error_names_the_condition(self) -> None:
        field = _field(make_grid(), {_X_PLUS: NutKWallFunctionBC()})
        with pytest.raises(ValueError, match="nutkWallFunction requires nu"):
            evaluate_boundaries(field)


def _corrected(grid: AxisProjectedGrid) -> tuple[Tensor, Tensor, Tensor]:
    field = _field(grid, {_X_PLUS: DirichletBC(_scalar(2.0))})
    values = require_boundary(correct_boundary(field))
    return (
        values.psi.domain,
        values.gradient_internal.domain,
        values.gradient_boundary.domain,
    )


@pytest.mark.gpu
def test_correct_boundary_matches_cuda() -> None:
    assert_matches_cuda(_corrected, make_grid())


def _inlet_outlet_faces(grid: AxisProjectedGrid) -> Tensor:
    corrected = correct_inlet_outlet(
        _inlet_outlet_field(grid), _phi(grid, _SIGNS)
    )
    return _x_plus(require_boundary(corrected).psi)


@pytest.mark.gpu
def test_correct_inlet_outlet_matches_cuda() -> None:
    assert_matches_cuda(_inlet_outlet_faces, make_grid())
