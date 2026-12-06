"""SIMPLE: residual control, Kovasznay order and CPU/CUDA agreement.

The ``slow`` Kovasznay test converges ``Re = 40`` with the exact
velocity on every wall and ``linear`` convection on 12 x 16 and
24 x 32 cells; a change that breaks the coupling, Rhie-Chow or the
convection term shows up as a lost order even when the solve still
converges.  ``verifications/analytical/kovasznay`` runs the full
study.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from torch import Tensor

from gridfoam.algorithm import Simple
from gridfoam.boundary.conditions.basic import DirichletBC
from gridfoam.fv.operators.div import gauss_div
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.enums import DomainBoundaryPatch
from gridfoam.meta.field_names import VELOCITY
from gridfoam.physics.turbulence.interfaces import ITurbulenceModel
from gridfoam.runner.runner import Runner
from gridfoam.runner.simulation import Simulation
from gridfoam.runner.state import RunState

type CaseFactory = Callable[..., GridfoamConfig]
type StepRunner = Callable[[GridfoamConfig], list[RunState]]

LOOSE = {"p": 1e20, "U": 1e20}
UNSATISFIABLE = {"p": -1.0}


_KOVASZNAY_LAMBDA = 20.0 - math.sqrt(20.0**2 + 4.0 * math.pi**2)
_KOVASZNAY_WALLS = (
    DomainBoundaryPatch.X_MINUS,
    DomainBoundaryPatch.X_PLUS,
    DomainBoundaryPatch.Y_MINUS,
    DomainBoundaryPatch.Y_PLUS,
)


def _kovasznay_velocity(centers: Tensor) -> Tensor:
    """Kovasznay's exact velocity at ``Re = 40``."""
    x_coord, y_coord = centers[:, 0], centers[:, 1]
    decay = torch.exp(_KOVASZNAY_LAMBDA * x_coord)
    velocity = torch.zeros_like(centers)
    velocity[:, 0] = 1.0 - decay * torch.cos(2.0 * math.pi * y_coord)
    velocity[:, 1] = (
        _KOVASZNAY_LAMBDA
        / (2.0 * math.pi)
        * decay
        * torch.sin(2.0 * math.pi * y_coord)
    )
    return velocity


def _kovasznay_case(directory: Path, nx: int, ny: int) -> GridfoamConfig:
    """``[-0.5, 1] x [-0.5, 1.5]``; ``_exact_walls`` sets the wall values."""
    walls = [patch.value for patch in _KOVASZNAY_WALLS]
    empty = ["domain:zMinus", "domain:zPlus"]
    solver = {"preconditioner": "diagonal", "tolerance": 1e-8, "relTol": 0.05}
    return GridfoamConfig.model_validate(
        {
            "fluxel": {
                "domain": {
                    "coordinate_system": "cartesian",
                    "lower": [-0.5, -0.5, 0.0],
                    "upper": [1.0, 1.5, 0.1],
                },
                "root_resolution": [nx, ny, 1],
                "target_level": 0,
                "n_leaf_refinement": 0,
                "ibm_type": "axis_projected",
                "motion": "static",
            },
            "simulator": {
                "control": {
                    "deltaT": 1.0,
                    "endTime": 2000,
                    "writeInterval": 100000,
                    "precision": "float64",
                    "output": {
                        "output_dir": str(directory / f"{nx}x{ny}"),
                        "base_name": "kovasznay",
                        "overwrite_file": True,
                    },
                },
                "fvSchemes": {
                    "ddtSchemes": {"default": "steadyState"},
                    "gradSchemes": {"default": "Gauss linear"},
                    "divSchemes": {
                        "default": "none",
                        "div(phi,U)": "Gauss linear",
                        "div((nuEff*dev2(T(grad(U)))))": "Gauss linear",
                    },
                    "laplacianSchemes": {"default": "Gauss linear orthogonal"},
                    "interpolationSchemes": {"default": "linear"},
                    "snGradSchemes": {"default": "orthogonal"},
                },
                "fvSolution": {
                    "solvers": {
                        "p": {"solver": "PCG", **solver},
                        "U": {"solver": "PBiCGStab", **solver},
                    },
                    "SIMPLE": {
                        "nNonOrthogonalCorrectors": 0,
                        "consistent": False,
                        "momentumPredictor": True,
                        "residualControl": {"p": 1e-6, "U": 1e-6},
                        "pRefCell": 0,
                        "pRefValue": 0,
                    },
                    "relaxationFactors": {
                        "fields": {"p": 0.3},
                        "equations": {"U": 0.7},
                    },
                },
                "conditions": {
                    "U": {
                        "dimension": "[0 1 -1 0 0 0 0]",
                        "internal": [1.0, 0.0, 0.0],
                        "boundary": {
                            "walls": {
                                "type": "fixedValue",
                                "patches": walls,
                                "value": [1.0, 0.0, 0.0],
                            },
                            "frontAndBack": {
                                "type": "empty",
                                "patches": empty,
                            },
                        },
                    },
                    "p": {
                        "dimension": "[0 2 -2 0 0 0 0]",
                        "internal": 0.0,
                        "boundary": {
                            "walls": {
                                "type": "zeroGradient",
                                "patches": walls,
                            },
                            "frontAndBack": {
                                "type": "empty",
                                "patches": empty,
                            },
                        },
                    },
                },
                "properties": {
                    "transport": {"type": "Newtonian", "nu": 1.0 / 40.0},
                    "turbulence": {
                        "simulationType": "laminar",
                        "model": "Stokes",
                    },
                },
                "device": "cpu",
            },
        }
    )


def _exact_walls(case: Simulation, index: int, time: float) -> None:
    """Replace the placeholder wall value by the exact velocity."""
    del time
    if index != 1:
        return
    grid = case.mesh.grid
    velocity = case.fields[VELOCITY]
    assert velocity.boundary is not None
    patches = dict(velocity.boundary.patches)
    for patch in _KOVASZNAY_WALLS:
        block = grid.patches[patch][0]
        faces = block.face_centers(grid.cell_centers)
        patches[patch.value] = DirichletBC(_kovasznay_velocity(faces))
    case.state = case.state.with_fields(
        {VELOCITY: velocity.with_boundary_conditions(patches)}
    ).with_initial_flow(case.pressure_name)


def _kovasznay_error(state: RunState) -> float:
    """Volume-weighted L2 norm of the in-plane velocity error."""
    grid = state.velocity.grid
    error = state.velocity.data - _kovasznay_velocity(grid.cell_centers)
    error[:, 2] = 0.0
    volume = grid.cell_volumes
    return float(
        torch.sqrt((error.square().sum(dim=1) * volume).sum() / volume.sum())
    )


class TestNumerics:
    """``residualControl`` decides when the iteration loop ends."""

    @pytest.mark.parametrize(
        ("residual", "n_steps", "converged"),
        [
            pytest.param(LOOSE, 1, True, id="loose-stops-after-one"),
            pytest.param(UNSATISFIABLE, 2, False, id="unsatisfiable-runs-all"),
        ],
    )
    def test_residual_control_decides_when_the_run_stops(
        self,
        flow_case: CaseFactory,
        completed_steps: StepRunner,
        residual: dict[str, float],
        n_steps: int,
        converged: bool,
    ) -> None:
        """A met tolerance ends the run; a negative one never can.

        ``end_time=2`` allows two iterations, so a single step proves that
        convergence, not the clock, stopped the loop.
        """
        steps = completed_steps(flow_case(residual=residual, end_time=2))
        assert len(steps) == n_steps
        assert steps[-1].converged is converged
        assert [step.index for step in steps] == list(range(1, n_steps + 1))

    def test_corrected_flux_is_divergence_free(
        self, flow_case: CaseFactory, perturbed_steps: StepRunner
    ) -> None:
        """Continuity holds to the pressure-solver tolerance.

        The flux is rebuilt from the unrelaxed pressure solution, so its
        divergence is limited only by the ``1e-8`` PCG tolerance, even
        from a start that is not solenoidal.
        """
        steps = perturbed_steps(flow_case(residual=LOOSE, end_time=2))
        state = steps[-1]
        divergence = gauss_div(state.phi.grid, state.phi)
        assert torch.isfinite(divergence).all()
        assert divergence.abs().max() < 1e-6

    @pytest.mark.slow
    def test_kovasznay_error_is_second_order(self, tmp_path: Path) -> None:
        """Halving the spacing cuts the velocity L2 error by ``> 2**1.8``."""
        errors = []
        for nx, ny in ((12, 16), (24, 32)):
            config = _kovasznay_case(tmp_path, nx, ny)
            state = Runner(config).run(before_step=_exact_walls)
            assert state.converged
            errors.append(_kovasznay_error(state))
        assert math.log2(errors[0] / errors[1]) > 1.8

    def test_with_turbulence_keeps_the_driver_and_its_settings(
        self, flow_case: CaseFactory, turbulence_model: ITurbulenceModel
    ) -> None:
        """The iteration swap is checked in ``coupling/test_iteration.py``."""
        config = flow_case()
        configured = Runner.from_config(config).prepare().algorithm
        assert isinstance(configured, Simple)
        swapped = configured.with_turbulence(turbulence_model)
        assert isinstance(swapped, Simple)
        assert swapped.iteration.turbulence is turbulence_model
        assert swapped.config is configured.config


@pytest.mark.gpu
def test_cuda_matches_cpu(
    flow_case: CaseFactory, perturbed_steps: StepRunner
) -> None:
    """Final ``U`` and ``p`` on CUDA agree with the CPU run.

    The linear solves are iterative (PCG and PBiCGStab, stopped at
    ``1e-8``), so reductions in a different order change the iterates by
    round-off that the solver tolerance does not amplify. ``1e-8`` bounds
    that difference for float64 fields of order one. Both runs share the
    output directory; ``overwrite_file`` is true.
    """
    final = {}
    for device in ("cpu", "cuda"):
        config = flow_case(residual=UNSATISFIABLE, end_time=2, device=device)
        final[device] = perturbed_steps(config)[-1]
    for name in ("velocity", "pressure"):
        torch.testing.assert_close(
            getattr(final["cuda"], name).data.cpu(),
            getattr(final["cpu"], name).data,
            rtol=1e-8,
            atol=1e-8,
        )
