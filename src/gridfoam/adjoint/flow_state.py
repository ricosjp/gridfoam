"""Pack physical flow fields and their carried boundary data for replay."""

from __future__ import annotations

from dataclasses import dataclass, replace

from gridfoam.adjoint.state import TensorState
from gridfoam.core.fields import CellField, FaceField, require_boundary

_BOUNDARY_BLOCKS = (
    "psi",
    "value_internal",
    "value_boundary",
    "gradient_internal",
    "gradient_boundary",
)
_CELL_BLOCKS = 7


@dataclass(frozen=True)
class FlowState:
    """Store the fields needed to replay a steady flow iteration.

    Evaluated pressure boundaries can depend on the previous momentum
    equation. Keep their values with the state while leaving the boundary
    conditions themselves in the problem setup. All fields share a grid.
    Stationary replay omits time histories.

    Attributes
    ----------
    velocity : CellField
        Three velocity components per cell, including evaluated boundaries.
    pressure : CellField
        Scalar pressure with the current boundary evaluation.
    phi : FaceField
        Conservative face flux updated by pressure correction.
    """

    velocity: CellField
    pressure: CellField
    phi: FaceField

    def __post_init__(self) -> None:
        if (
            self.velocity.grid is not self.pressure.grid
            or self.phi.grid is not self.velocity.grid
        ):
            raise ValueError("flow state fields must share one grid")
        if (
            self.velocity.component_shape != (3,)
            or self.pressure.component_shape
            or self.phi.component_shape
        ):
            raise ValueError("flow state requires vector U and scalar p/phi")

    def tensors(self) -> TensorState:
        """Pack cell values, evaluated boundaries and all flux blocks."""
        return (
            *_pack_cell(self.velocity),
            *_pack_cell(self.pressure),
            self.phi.pack(),
        )

    def with_tensors(self, state: TensorState) -> FlowState:
        """Rebuild fields using this state's conditions and metadata.

        Parameters
        ----------
        state : TensorState
            Packed cell values, evaluated boundaries and flux blocks.

        Returns
        -------
        FlowState
            Fields rebuilt from ``state`` with this object's conditions.

        Raises
        ------
        ValueError
            ``state`` does not have the packed flow layout.
        """
        if len(state) != 2 * _CELL_BLOCKS + 1:
            raise ValueError("invalid flow tensor state layout")
        return FlowState(
            _unpack_cell(self.velocity, state[:_CELL_BLOCKS]),
            _unpack_cell(self.pressure, state[_CELL_BLOCKS : 2 * _CELL_BLOCKS]),
            FaceField.from_packed(
                self.phi.grid, state[-1], self.phi.dimension, name=self.phi.name
            ),
        )


def _pack_cell(value: CellField) -> TensorState:
    boundary = require_boundary(value)
    return (
        value.data,
        *(getattr(boundary, name).pack() for name in _BOUNDARY_BLOCKS),
        boundary.fixed_values,
    )


def _unpack_cell(template: CellField, state: TensorState) -> CellField:
    values = require_boundary(template)
    assert template.boundary is not None
    blocks = {}
    for name, data in zip(_BOUNDARY_BLOCKS, state[1:-1], strict=True):
        face = getattr(values, name)
        blocks[name] = FaceField.from_packed(
            template.grid, data, face.dimension, name=face.name
        )
    return replace(
        template,
        data=state[0],
        boundary=replace(
            template.boundary,
            values=replace(
                values,
                psi=blocks["psi"],
                value_internal=blocks["value_internal"],
                value_boundary=blocks["value_boundary"],
                gradient_internal=blocks["gradient_internal"],
                gradient_boundary=blocks["gradient_boundary"],
                fixed_values=state[-1],
            ),
        ),
        old_time=None,
        prev_iter=None,
        delta_t0=None,
    )
