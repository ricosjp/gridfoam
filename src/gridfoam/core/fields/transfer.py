"""Explicit cell-field transfer between independent grid snapshots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from scipy.spatial import cKDTree

from gridfoam.core.fields.boundary import BoundaryField
from gridfoam.core.fields.cell import CellField
from gridfoam.core.grid.interfaces import IGrid
from gridfoam.meta.config.patch_name import PatchName
from gridfoam.meta.field_names import FieldName

if TYPE_CHECKING:
    from gridfoam.boundary.conditions.interfaces import BoundaryCondition


class CellFieldTransfer:
    """Reuse one nearest-cell lookup for scalar, vector and tensor fields.

    Search uses world coordinates and a CPU spatial tree, without allocating
    an old-cell by new-cell distance matrix. Values retain their autograd
    connection and are moved to the destination dtype/device. The discrete
    choice of source cells is not differentiable with respect to geometry.

    This is a bounded, constant-preserving interpolation, not a conservative
    volume-overlap remap. It does not distinguish fluid and solid regions;
    newly exposed cells inherit the nearest old sample. Face fluxes must be
    reconstructed from velocity and corrected on the new grid.
    """

    def __init__(self, source: IGrid, target: IGrid) -> None:
        self.source, self.target = source, target
        if source.num_cells == 0:
            raise ValueError("field transfer requires a nonempty source grid")
        points = source.cell_centers.detach().to("cpu", torch.float64).numpy()
        queries = target.cell_centers.detach().to("cpu", torch.float64).numpy()
        _, indices = cKDTree(points, copy_data=True).query(queries)
        self.indices = torch.as_tensor(indices, dtype=torch.long)

    def map(
        self,
        field: CellField,
        *,
        boundary_conditions: Mapping[PatchName, BoundaryCondition]
        | None = None,
        preserve_history: bool = False,
    ) -> CellField:
        """Return a new field; boundary values must be evaluated afterwards.

        Uniform conditions are reusable when patch names agree. Supply new
        ``boundary_conditions`` for changed patches or face-wise data.
        Calculated boundary values are discarded along with geometric
        coefficients; derived fields should be recomputed by their models.

        By default old times and iteration history are reset. A caller may
        explicitly map old-time cell values too, but must then rebuild their
        boundaries and corresponding flux history before time integration.
        ``prev_iter`` is always discarded. Source fields remain unchanged.

        Parameters
        ----------
        field : CellField
            Cell field defined on the source grid of this transfer.
        boundary_conditions : Mapping or None, optional
            Target conditions, or ``None`` to reuse the source conditions.
        preserve_history : bool, optional
            Also map ``old_time`` cell values when true.

        Returns
        -------
        CellField
            Nearest-cell copy of ``field`` on the target grid.

        Raises
        ------
        ValueError
            ``field`` is not on the source grid, or conditions do not fit.
        """
        if field.grid is not self.source:
            raise ValueError(f"{field.name}: field is not on the source grid")
        boundary = self._target_boundary(field, boundary_conditions)
        indices = self.indices.to(field.data.device)
        data = field.data[indices].to(
            device=self.target.device, dtype=self.target.dtype
        )
        old = None
        if preserve_history and field.old_time is not None:
            old = self.map(
                field.old_time,
                boundary_conditions=boundary_conditions,
                preserve_history=True,
            )
        return replace(
            field,
            grid=self.target,
            data=data,
            boundary=boundary,
            old_time=old,
            delta_t0=field.delta_t0 if preserve_history else None,
            prev_iter=None,
            calculated=False,
        )

    def _target_boundary(
        self,
        field: CellField,
        conditions: Mapping[PatchName, BoundaryCondition] | None,
    ) -> BoundaryField | None:
        if conditions is None and field.boundary is not None:
            conditions = field.boundary.patches
            for condition in conditions.values():
                for value in vars(condition).values():
                    if isinstance(value, torch.Tensor) and value.ndim > len(
                        field.component_shape
                    ):
                        raise ValueError(
                            f"{field.name}: face-wise boundary data requires "
                            "new boundary_conditions after remeshing"
                        )
        if conditions is None:
            return None
        return BoundaryField.create_conditions_only(self.target, conditions)


def transfer_cell_fields(
    fields: Mapping[FieldName, CellField],
    target: IGrid,
    *,
    boundary_conditions: Mapping[
        FieldName, Mapping[PatchName, BoundaryCondition]
    ]
    | None = None,
    preserve_history: bool = False,
) -> dict[FieldName, CellField]:
    """Transfer named fields with a shared lookup; see ``CellFieldTransfer``.

    Parameters
    ----------
    fields : Mapping[FieldName, CellField]
        Named cell fields transferred together.
    target : IGrid
        Grid that receives the transferred cell values.
    boundary_conditions : Mapping or None, optional
        Per-field target conditions, or ``None`` to reuse stored ones.
    preserve_history : bool, optional
        Also transfer ``old_time`` cell values when true.

    Returns
    -------
    dict[FieldName, CellField]
        Transferred fields, empty when ``fields`` is empty.

    Raises
    ------
    ValueError
        The source grid has no cells, or a field cannot be transferred.
    """
    if not fields:
        return {}
    transfer = CellFieldTransfer(next(iter(fields.values())).grid, target)
    return {
        name: transfer.map(
            value,
            boundary_conditions=(boundary_conditions or {}).get(name),
            preserve_history=preserve_history,
        )
        for name, value in fields.items()
    }
