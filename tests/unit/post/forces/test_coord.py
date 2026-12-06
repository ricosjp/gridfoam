"""Orthonormal bases that project forces and moments."""

from __future__ import annotations

import math

import pytest
import torch

from gridfoam.meta.config import DragLiftCoord, DragPitchCoord
from gridfoam.meta.enums import ForceCoordMode
from gridfoam.post.forces._coord import OrthonormalCoord, normalize_vector

ORIGIN = (0.0, 0.0, 0.0)


def _drag_lift(
    drag: tuple[float, float, float], lift: tuple[float, float, float]
) -> DragLiftCoord:
    return DragLiftCoord(
        mode=ForceCoordMode.DRAG_LIFT,
        drag_dir=drag,
        lift_dir=lift,
        center_of_rotation=ORIGIN,
    )


def _drag_pitch(
    drag: tuple[float, float, float], pitch: tuple[float, float, float]
) -> DragPitchCoord:
    return DragPitchCoord(
        mode=ForceCoordMode.DRAG_PITCH,
        drag_dir=drag,
        pitch_axis=pitch,
        center_of_rotation=ORIGIN,
    )


def _tensor(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def _assert_right_handed(coord: OrthonormalCoord) -> None:
    axes = (coord.e1, coord.e2, coord.e3)
    gram = torch.stack([a @ b for a in axes for b in axes]).reshape(3, 3)
    torch.testing.assert_close(gram, torch.eye(3, dtype=torch.float64))
    torch.testing.assert_close(torch.linalg.cross(coord.e1, coord.e2), coord.e3)


class TestErrorHandling:
    """Degenerate directions cannot define a basis."""

    @pytest.mark.parametrize(
        "vector",
        [
            (0.0, 0.0, 0.0),
            (float("nan"), 0.0, 1.0),
            (float("inf"), 0.0, 0.0),
        ],
        ids=["zero", "nan", "inf"],
    )
    def test_normalize_rejects_zero_or_nonfinite_vector(
        self, vector: tuple[float, float, float]
    ) -> None:
        with pytest.raises(ValueError, match="finite and independent"):
            normalize_vector(_tensor(*vector))

    @pytest.mark.parametrize(
        "coord",
        [
            _drag_lift((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            _drag_lift((1.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
            _drag_lift((1.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            _drag_pitch((0.0, 1.0, 0.0), (0.0, -3.0, 0.0)),
        ],
        ids=["zero-drag", "parallel-lift", "zero-lift", "parallel-pitch"],
    )
    def test_degenerate_or_parallel_directions_raise(
        self, coord: DragLiftCoord | DragPitchCoord
    ) -> None:
        with pytest.raises(ValueError, match="finite and independent"):
            OrthonormalCoord.from_local_coord(coord)


class TestNumerics:
    """Directions are orthogonalised against drag and normalised."""

    @pytest.mark.parametrize(
        "vector", [(3.0, 0.0, 4.0), (-2.0, 2.0, 1.0), (1e-3, 0.0, 0.0)]
    )
    def test_normalize_gives_unit_vector_along_input(
        self, vector: tuple[float, float, float]
    ) -> None:
        value = _tensor(*vector)
        unit = normalize_vector(value)
        assert float(torch.linalg.vector_norm(unit)) == pytest.approx(1.0)
        torch.testing.assert_close(
            unit * torch.linalg.vector_norm(value), value
        )

    def test_drag_lift_removes_drag_component_from_lift(self) -> None:
        coord = OrthonormalCoord.from_local_coord(
            _drag_lift((2.0, 0.0, 0.0), (1.0, 0.0, 3.0))
        )
        _assert_right_handed(coord)
        torch.testing.assert_close(coord.e1, _tensor(1.0, 0.0, 0.0))
        torch.testing.assert_close(coord.e3, _tensor(0.0, 0.0, 1.0))
        torch.testing.assert_close(coord.e2, _tensor(0.0, 1.0, 0.0))

    def test_drag_pitch_removes_drag_component_from_pitch(self) -> None:
        coord = OrthonormalCoord.from_local_coord(
            _drag_pitch((1.0, 0.0, 0.0), (0.5, 1.0, 0.0))
        )
        _assert_right_handed(coord)
        torch.testing.assert_close(coord.e2, _tensor(0.0, 1.0, 0.0))
        torch.testing.assert_close(coord.e3, _tensor(0.0, 0.0, 1.0))

    @pytest.mark.parametrize("angle", [0.3, 1.2, 2.5])
    def test_rotated_frame_is_orthonormal_and_follows_drag(
        self, angle: float
    ) -> None:
        drag = (math.cos(angle), math.sin(angle), 0.0)
        coord = OrthonormalCoord.from_local_coord(
            _drag_lift(drag, (0.0, 0.0, 1.0))
        )
        _assert_right_handed(coord)
        torch.testing.assert_close(coord.e1, _tensor(*drag))
        torch.testing.assert_close(coord.e3, _tensor(0.0, 0.0, 1.0))

    def test_pitch_and_lift_modes_agree_for_equivalent_axes(self) -> None:
        lift = OrthonormalCoord.from_local_coord(
            _drag_lift((1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        )
        pitch = OrthonormalCoord.from_local_coord(
            _drag_pitch((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        )
        for left, right in zip(
            (lift.e1, lift.e2, lift.e3),
            (pitch.e1, pitch.e2, pitch.e3),
            strict=True,
        ):
            torch.testing.assert_close(left, right)

    def test_on_device_converts_dtype_and_keeps_directions(self) -> None:
        coord = OrthonormalCoord.from_local_coord(
            _drag_lift((1.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        )
        moved = coord.on_device(dtype=torch.float32, device=torch.device("cpu"))
        for before, after in zip(
            (coord.e1, coord.e2, coord.e3),
            (moved.e1, moved.e2, moved.e3),
            strict=True,
        ):
            assert after.dtype == torch.float32
            torch.testing.assert_close(
                after.to(torch.float64), before, atol=1e-6, rtol=0
            )
