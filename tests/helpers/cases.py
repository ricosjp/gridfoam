"""Small laminar channel and bundled assets used by tests."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from gridfoam.boundary.correct import correct_boundary
from gridfoam.fv.operators.flux import flux
from gridfoam.meta.config import GridfoamConfig
from gridfoam.meta.config.mesh import RefinementRegionConfig
from gridfoam.meta.field_names import PHI, VELOCITY
from gridfoam.runner.runner import Runner
from gridfoam.runner.state import StepResult

ASSETS = Path(__file__).parents[2] / "assets"
"""The bundled ``assets/`` cases."""


def load_asset(path: str, **properties: object) -> GridfoamConfig:
    """Validate a bundled case on the CPU, with extra physical properties.

    The asset's own device, which may be ``cuda``, is replaced by ``cpu``
    so the case runs where the CPU test suite does.

    Parameters
    ----------
    path : str
        Case file relative to ``assets/``, such as ``laminar/simple.yaml``.
    **properties
        Entries set in ``simulator.properties`` before validation, such as
        ``radiation={"model": "P1"}``.

    Returns
    -------
    GridfoamConfig
        The validated case.
    """
    data = yaml.safe_load((ASSETS / path).read_text())
    data["simulator"]["device"] = "cpu"
    data["simulator"]["properties"].update(properties)
    return GridfoamConfig.model_validate(data)


def refine_center(config: GridfoamConfig) -> GridfoamConfig:
    """Refine the center of a slip channel from :func:`build_flow_case`.

    The refinement box spans the whole thickness of the one-cell-thick
    channel, so the case mesh collapses the split stacks into one layer.

    Parameters
    ----------
    config : GridfoamConfig
        Slip channel on the unit square.

    Returns
    -------
    GridfoamConfig
        The same case with ``[0.25, 0.75]^2`` refined once.
    """
    region = RefinementRegionConfig(
        min=(0.25, 0.25, 0.0), max=(0.75, 0.75, 0.1), level=1
    )
    fluxel = config.fluxel.model_copy(
        update={"target_level": 1, "refinement_regions": [region]}
    )
    return config.model_copy(update={"fluxel": fluxel})


def run_perturbed(config: GridfoamConfig) -> list[StepResult]:
    """Run a slip channel from a perturbed start and return every step.

    The uniform slip-channel flow is an exact solution, so the velocity
    gets a smooth bump whose flux has an order-one divergence.

    Parameters
    ----------
    config : GridfoamConfig
        Case from :func:`build_flow_case`.

    Returns
    -------
    list of StepResult
        Each completed step.
    """
    runner = Runner.from_config(config)
    case = runner.prepare()
    velocity = case.fields[VELOCITY]
    x = velocity.grid.cell_centers
    bump = 0.3 * torch.sin(3.0 * x[:, 0]) * torch.cos(2.0 * x[:, 1])
    data = velocity.data + torch.stack(
        [bump, 0.5 * bump, torch.zeros_like(bump)], dim=1
    )
    perturbed = correct_boundary(velocity.with_data(data))
    case.state = case.state.with_fields({VELOCITY: perturbed}).with_fluxes(
        {PHI: flux(perturbed).with_name(PHI)}
    )
    return list(runner.iterate(case))


def channel_force_coeff(*, write_interval: int = 1) -> dict[str, object]:
    """Force coefficients for the two y walls of the unit channel."""
    return {
        "patches": ["domain:yMinus", "domain:yPlus"],
        "local_coord": {
            "drag_dir": [1.0, 0.0, 0.0],
            "lift_dir": [0.0, 1.0, 0.0],
            "center_of_rotation": [0.5, 0.5, 0.05],
        },
        "rho": 1.0,
        "magUInf": 1.0,
        "Aref": 1.0,
        "lRef": 1.0,
        "writeInterval": write_interval,
    }


def build_flow_case(
    directory: Path,
    *,
    algorithm: str = "SIMPLE",
    end_time: float = 1.0,
    delta_t: float = 1.0,
    ddt: str | None = None,
    residual: dict[str, float] | None = None,
    n_outer: int = 3,
    n_correctors: int = 1,
    resolution: tuple[int, int, int] = (4, 4, 1),
    upper: tuple[float, float, float] = (1.0, 1.0, 0.1),
    motion: str = "static",
    mesh_path: Path | None = None,
    device: str = "cpu",
    overwrite: bool = True,
    walls: str = "slip",
) -> GridfoamConfig:
    """Build a laminar channel case on ``directory``, slip walls by default.

    Parameters
    ----------
    directory : pathlib.Path
        Directory that receives ``output``.
    algorithm : str, optional
        ``SIMPLE``, ``PISO`` or ``PIMPLE``.
    end_time : float, optional
        ``control.endTime``. SIMPLE requires an integer value.
    delta_t : float, optional
        ``control.deltaT``. SIMPLE requires ``1``.
    ddt : str, optional
        ``ddtSchemes`` default. SIMPLE defaults to ``steadyState`` and
        the transient algorithms default to ``Euler``.
    residual : dict of str to float, optional
        Absolute ``residualControl`` tolerances. A negative value cannot
        be met.
    n_outer : int, optional
        PIMPLE ``nOuterCorrectors``.
    n_correctors : int, optional
        PISO or PIMPLE ``nCorrectors``.
    resolution : tuple of int, optional
        ``fluxel.root_resolution``.
    upper : tuple of float, optional
        Domain corner opposite the origin.
    motion : str, optional
        ``fluxel.motion``, ``static`` or ``dynamic``.
    mesh_path : pathlib.Path, optional
        Immersed surface. ``None`` builds an empty channel.
    device : str, optional
        ``cpu`` or ``cuda``.
    overwrite : bool, optional
        ``output.overwrite_file``; ``False`` refuses to replace output.
    walls : str, optional
        Velocity condition on the y walls, ``slip`` or ``noSlip``.

    Returns
    -------
    GridfoamConfig
        Case that :class:`~gridfoam.runner.Runner` can execute.

    Raises
    ------
    ValueError
        ``algorithm`` is not SIMPLE, PISO or PIMPLE.
    """
    if ddt is None:
        ddt = "steadyState" if algorithm == "SIMPLE" else "Euler"
    control: dict[str, object] = {
        "nNonOrthogonalCorrectors": 0,
        "pRefCell": 0,
        "pRefValue": 0,
    }
    if algorithm == "SIMPLE":
        block: dict[str, object] = {
            "SIMPLE": {
                **control,
                "consistent": False,
                "residualControl": {} if residual is None else residual,
            }
        }
    elif algorithm == "PISO":
        block = {"PISO": {**control, "nCorrectors": n_correctors}}
    elif algorithm == "PIMPLE":
        block = {
            "PIMPLE": {
                **control,
                "nOuterCorrectors": n_outer,
                "nCorrectors": n_correctors,
                "consistent": False,
                "residualControl": {} if residual is None else residual,
            }
        }
    else:
        raise ValueError(f"unknown algorithm {algorithm}")
    solver = {
        "preconditioner": "diagonal",
        "tolerance": 1.0e-8,
        "relTol": 0.0,
        "maxIter": 40,
    }
    data = {
        "fluxel": {
            "domain": {
                "coordinate_system": "cartesian",
                "lower": [0.0, 0.0, 0.0],
                "upper": list(upper),
            },
            "root_resolution": list(resolution),
            "target_level": 0,
            "n_leaf_refinement": 0,
            "ibm_type": "axis_projected",
            "motion": motion,
            "mesh_path": None if mesh_path is None else str(mesh_path),
        },
        "simulator": {
            "application": "incompressibleFlow",
            "device": device,
            "control": {
                "deltaT": delta_t,
                "endTime": end_time,
                "writeInterval": 1,
                "precision": "float64",
                "output": {
                    "output_dir": str(directory / "out"),
                    "base_name": "channel",
                    "overwrite_file": overwrite,
                },
            },
            "fvSchemes": {
                "ddtSchemes": {"default": ddt},
                "gradSchemes": {"default": "Gauss linear"},
                "divSchemes": {
                    "default": "none",
                    "div(phi,U)": "Gauss upwind",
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
                **block,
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
                        "inlet": {
                            "type": "fixedValue",
                            "patches": ["domain:xMinus"],
                            "value": [1.0, 0.0, 0.0],
                        },
                        "outlet": {
                            "type": "zeroGradient",
                            "patches": ["domain:xPlus"],
                        },
                        "walls": {
                            "type": walls,
                            "patches": ["domain:yMinus", "domain:yPlus"],
                        },
                        "frontAndBack": {
                            "type": "empty",
                            "patches": ["domain:zMinus", "domain:zPlus"],
                        },
                    },
                },
                "p": {
                    "dimension": "[0 2 -2 0 0 0 0]",
                    "internal": 0.0,
                    "boundary": {
                        "inlet": {
                            "type": "zeroGradient",
                            "patches": ["domain:xMinus"],
                        },
                        "outlet": {
                            "type": "fixedValue",
                            "patches": ["domain:xPlus"],
                            "value": 0.0,
                        },
                        "walls": {
                            "type": "zeroGradient",
                            "patches": ["domain:yMinus", "domain:yPlus"],
                        },
                        "frontAndBack": {
                            "type": "empty",
                            "patches": ["domain:zMinus", "domain:zPlus"],
                        },
                    },
                },
            },
            "properties": {
                "transport": {"type": "Newtonian", "nu": 0.01},
                "turbulence": {
                    "simulationType": "laminar",
                    "model": "Stokes",
                },
            },
        },
    }
    return GridfoamConfig.model_validate(data)
