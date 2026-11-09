"""Spatial reductions that preserve field-value gradients, dtype and device.

Mean/min/max retain the field's physical units. A volume integral has the
field's units multiplied by volume. Results are raw tensors; unit metadata
remains on the input CellField. These functions do not average over time.
"""

from __future__ import annotations

import torch
from torch import Tensor

from gridfoam.core.fields import CellField
from gridfoam.post.regions.selection import CellSelection


def _values(
    value: CellField,
    selection: CellSelection,
    component: int | None,
    magnitude: bool,
) -> Tensor:
    if component is not None and magnitude:
        raise ValueError("choose either component or magnitude, not both")
    data = selection.values(value)
    if component is not None or magnitude:
        if data.ndim != 2:
            raise ValueError("component and magnitude require a vector field")
        if component is not None:
            if (
                isinstance(component, bool)
                or not 0 <= component < data.shape[1]
            ):
                raise ValueError(f"component {component} is outside the vector")
            return data[:, component]
        return torch.linalg.vector_norm(data, dim=1)
    return data


def _volumes(selection: CellSelection, data: Tensor) -> Tensor:
    return selection.cell_volumes.to(dtype=data.dtype).reshape(
        -1, *((1,) * (data.ndim - 1))
    )


def region_mean(
    value: CellField,
    selection: CellSelection,
    *,
    component: int | None = None,
    magnitude: bool = False,
) -> Tensor:
    """Return the volume-weighted spatial mean over selected cells.

    By default, reduce only the cell axis, preserving all component axes.
    For vectors, ``component=0`` selects the first component;
    ``magnitude=True`` averages each cell's vector magnitude, which is
    different from the magnitude of the mean vector.

    Parameters
    ----------
    value : CellField
        Field reduced over the selection.
    selection : CellSelection
        Cells included in the reduction.
    component : int or None, optional
        Vector component to reduce, ``0`` selecting the first.
    magnitude : bool, optional
        Reduce each cell's vector magnitude.

    Returns
    -------
    Tensor
        Volume-weighted mean, keeping component axes unless a vector
        option is set.

    Raises
    ------
    ValueError
        ``component`` and ``magnitude`` disagree with the field, or
        ``value`` does not belong to the selection.
    """
    data = _values(value, selection, component, magnitude)
    volumes = _volumes(selection, data)
    return (data * volumes).sum(dim=0) / volumes.sum(dim=0)


def region_integral(
    value: CellField,
    selection: CellSelection,
    *,
    component: int | None = None,
    magnitude: bool = False,
) -> Tensor:
    """Sum cell value times cell volume; vector options match region_mean.

    Parameters
    ----------
    value : CellField
        Field integrated over the selection.
    selection : CellSelection
        Cells included in the integral.
    component : int or None, optional
        Vector component to integrate, ``0`` selecting the first.
    magnitude : bool, optional
        Integrate each cell's vector magnitude.

    Returns
    -------
    Tensor
        Sum of cell value times cell volume.

    Raises
    ------
    ValueError
        ``component`` and ``magnitude`` disagree with the field, or
        ``value`` does not belong to the selection.
    """
    data = _values(value, selection, component, magnitude)
    return (data * _volumes(selection, data)).sum(dim=0)


def region_min(
    value: CellField,
    selection: CellSelection,
    *,
    component: int | None = None,
    magnitude: bool = False,
) -> Tensor:
    """Return component-wise minima, or a selected vector component/magnitude.

    Gradients reach only the minima, shared equally between tied cells.

    Parameters
    ----------
    value : CellField
        Field reduced over the selection.
    selection : CellSelection
        Cells included in the reduction.
    component : int or None, optional
        Vector component to reduce, ``0`` selecting the first.
    magnitude : bool, optional
        Reduce each cell's vector magnitude.

    Returns
    -------
    Tensor
        Component-wise minima, or the selected component or magnitude.

    Raises
    ------
    ValueError
        ``component`` and ``magnitude`` disagree with the field, or
        ``value`` does not belong to the selection.
    """
    return _values(value, selection, component, magnitude).amin(dim=0)


def region_max(
    value: CellField,
    selection: CellSelection,
    *,
    component: int | None = None,
    magnitude: bool = False,
) -> Tensor:
    """Return component-wise maxima, or a selected vector component/magnitude.

    Gradients reach only the maxima, shared equally between tied cells.

    Parameters
    ----------
    value : CellField
        Field reduced over the selection.
    selection : CellSelection
        Cells included in the reduction.
    component : int or None, optional
        Vector component to reduce, ``0`` selecting the first.
    magnitude : bool, optional
        Reduce each cell's vector magnitude.

    Returns
    -------
    Tensor
        Component-wise maxima, or the selected component or magnitude.

    Raises
    ------
    ValueError
        ``component`` and ``magnitude`` disagree with the field, or
        ``value`` does not belong to the selection.
    """
    return _values(value, selection, component, magnitude).amax(dim=0)
