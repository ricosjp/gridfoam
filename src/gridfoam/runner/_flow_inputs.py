"""Bind differentiable parameters and initial fields on a fixed grid."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import torch
from torch import Tensor

from gridfoam.adjoint.flow_state import FlowState
from gridfoam.adjoint.state import TensorState
from gridfoam.boundary.conditions.basic import ZeroGradientBC
from gridfoam.boundary.correct import correct_boundary
from gridfoam.core.fields import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.core.grid.patch_faces import PatchFaces
from gridfoam.meta.config.condition import ConditionConfig
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.config.property import TransportConfig
from gridfoam.meta.field_names import PRESSURE, VELOCITY, FieldName, field_name
from gridfoam.physics.flow.viscosity import kinematic_viscosity
from gridfoam.runner.fields import create_fields, initialize_flow


@dataclass(frozen=True, eq=False)
class FlowParameters:
    """Physical inputs for one flow solve.

    Tensors retain their autograd history. Omitted values and all
    boundary types come from the case.

    Attributes
    ----------
    nu : Tensor or None
        Uniform laminar kinematic viscosity, a positive scalar of shape ``()``.
    dirichlet : mapping
        Values for existing ``fixedValue`` patches, keyed by field and
        exact patch name. Each tensor has the field's component shape
        or shape ``(patch_faces, *component_shape)`` for per-face values.
    """

    nu: Tensor | None = None
    dirichlet: Mapping[FieldName, Mapping[PatchName, Tensor]] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        frozen: dict[FieldName, Mapping[PatchName, Tensor]] = {}
        for name, patches in self.dirichlet.items():
            if not patches:
                raise ValueError(f"dirichlet entry for {name!r} has no patches")
            frozen[field_name(name)] = MappingProxyType(dict(patches))
        object.__setattr__(self, "dirichlet", MappingProxyType(frozen))

    def layout(self) -> FlowParameterLayout:
        """Positions of these parameters in a fixed-point tensor tuple."""
        return FlowParameterLayout(
            viscosity=self.nu is not None,
            dirichlet=tuple(
                (name, patch)
                for name in sorted(self.dirichlet)
                for patch in sorted(self.dirichlet[name], key=str)
            ),
        )

    def tensors(self) -> tuple[Tensor, ...]:
        """All parameter tensors, in the order of :meth:`layout`."""
        return self.layout().pack(self)


@dataclass(frozen=True)
class FlowParameterLayout:
    """Order of :class:`FlowParameters` entries in a ``TensorState``.

    Attributes
    ----------
    viscosity : bool
        Whether the first tensor holds the uniform kinematic viscosity.
    dirichlet : tuple
        Ordered ``(field, patch)`` pairs for the boundary tensors that
        follow the optional viscosity.
    """

    viscosity: bool = False
    dirichlet: tuple[tuple[FieldName, PatchName], ...] = ()

    def pack(self, parameters: FlowParameters) -> TensorState:
        """Flatten ``parameters``, which must match this layout exactly.

        Raises
        ------
        ValueError
            ``parameters`` has other entries than this layout.
        """
        if parameters.layout() != self:
            raise ValueError("parameters do not match the layout")
        values = [] if parameters.nu is None else [parameters.nu]
        values += [
            parameters.dirichlet[name][patch] for name, patch in self.dirichlet
        ]
        return tuple(values)

    def unpack(self, values: TensorState) -> FlowParameters:
        """Name the tensors of ``values`` by this layout.

        Raises
        ------
        ValueError
            The number of tensors differs from the layout.
        """
        offset = int(self.viscosity)
        if len(values) != offset + len(self.dirichlet):
            raise ValueError("parameter count does not match the layout")
        nu = values[0] if self.viscosity else None
        dirichlet: dict[FieldName, dict[PatchName, Tensor]] = {}
        for index, (name, patch) in enumerate(self.dirichlet, start=offset):
            dirichlet.setdefault(name, {})[patch] = values[index]
        return FlowParameters(nu, dirichlet)


@dataclass(frozen=True)
class FlowInputs:
    """Fixed case data for creating fresh fields at each solve or replay."""

    grid: IGrid
    conditions: dict[str, ConditionConfig]
    transport: TransportConfig

    def bind(
        self,
        initial: tuple[Tensor | None, Tensor | None],
        parameters: FlowParameters,
    ) -> tuple[FlowState, CellField]:
        """Build fresh flow fields and viscosity for this parameter binding."""
        self._check_parameters(parameters)
        fields = create_fields(
            self.grid, self.conditions, dirichlet=parameters.dirichlet
        )
        velocity, pressure = initial
        for name, label, data in (
            (VELOCITY, "initial_velocity", velocity),
            (PRESSURE, "initial_pressure", pressure),
        ):
            if data is not None:
                fields[name] = fields[name].with_data(
                    self._initial_data(label, data, fields[name])
                )
        fields, phi = initialize_flow(fields, PRESSURE)
        state = FlowState(fields[VELOCITY], fields[PRESSURE], phi)
        return state, self.viscosity(state.velocity, parameters.nu)

    def _check_cell_layout(
        self, label: str, data: Tensor, field: CellField
    ) -> None:
        shape = (self.grid.num_cells, *field.component_shape)
        if data.shape != shape:
            raise ValueError(f"{label} must have shape {shape}")
        if data.device != self.grid.device:
            raise ValueError(f"{label} must be on the grid device")

    def _initial_data(
        self, label: str, data: Tensor, field: CellField
    ) -> Tensor:
        self._check_cell_layout(label, data, field)
        if not data.is_floating_point() or not torch.isfinite(data).all():
            raise ValueError(f"{label} requires finite floating values")
        return data.to(dtype=self.grid.dtype).clone()

    def viscosity(self, velocity: CellField, nu: Tensor | None) -> CellField:
        """Keep the direct dependence on nu, including for adjoint forces."""
        viscosity = kinematic_viscosity(self.transport, velocity)
        if nu is not None:
            scalar = nu.to(dtype=self.grid.dtype)
            viscosity = viscosity.with_data(
                scalar.expand(viscosity.data.shape).clone()
            )
        return correct_boundary(
            viscosity.with_boundary_conditions(
                {patch: ZeroGradientBC() for patch in self.grid.patches}
            )
        )

    def _check_parameters(self, parameters: FlowParameters) -> None:
        tensors = parameters.tensors()
        if any(value.device != self.grid.device for value in tensors):
            raise ValueError("parameters must be on the grid device")
        nu = parameters.nu
        if nu is None:
            return
        if nu.shape != () or not nu.is_floating_point():
            raise ValueError("nu must be a floating scalar tensor")
        value = float(nu.detach())
        if not math.isfinite(value) or value <= 0:
            raise ValueError("nu must be finite and positive")

    def fixed_value_patches(self, field: str) -> tuple[PatchName, ...]:
        """List bindable patches with faces on this grid."""
        return tuple(_fixed_value_sides(self._case_field(field)))

    def dirichlet_from_cells(
        self, field: str, values: Tensor, patches: Sequence[PatchName] | None
    ) -> dict[PatchName, Tensor]:
        """Gather differentiable values from the cells touching each patch."""
        cell_field = self._case_field(field)
        allowed = _fixed_value_sides(cell_field)
        self._check_cell_layout(f"{field} cell values", values, cell_field)
        if not values.is_floating_point():
            raise ValueError(f"{field} cell values must be floating")
        result: dict[PatchName, Tensor] = {}
        for patch in allowed if patches is None else patches:
            sides = allowed.get(patch)
            if sides is None:
                raise ValueError(
                    f"{field}: {patch!r} is not a fixedValue patch with faces"
                )
            if len(sides) != 1:
                raise ValueError(
                    f"{field}: {patch!r} has faces on {len(sides)} boundary "
                    "sides; cell gathering needs exactly one"
                )
            gathered = values[sides[0].adj_cells].to(dtype=self.grid.dtype)
            if not torch.isfinite(gathered).all():
                raise ValueError(
                    f"{field}: cells adjacent to {patch!r} must be finite"
                )
            result[patch] = gathered
        return result

    def _case_field(self, field: str) -> CellField:
        if field not in self.conditions:
            raise ValueError(f"unknown case field {field!r}")
        with torch.no_grad():
            return create_fields(self.grid, self.conditions)[field_name(field)]


def _fixed_value_sides(
    cell_field: CellField,
) -> dict[PatchName, tuple[PatchFaces, ...]]:
    """Nonempty sides of bindable patches, in patch name order."""
    assert cell_field.boundary is not None
    conditions = cell_field.boundary.patches
    patches = cell_field.grid.patches
    result = {}
    for patch in sorted(patches, key=str):
        if conditions[patch].binds_value:
            sides = tuple(side for side in patches[patch] if side.num_faces)
            if sides:
                result[patch] = sides
    return result
