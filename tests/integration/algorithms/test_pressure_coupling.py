"""One SIMPLE step honours residual control and returns a finite flux.

The case is a 4 x 4 x 1 slip channel. ``flow_case`` is shared with the
other runner tests in this directory.
"""

from __future__ import annotations

from pathlib import Path

import torch

from gridfoam.algorithm import Simple, make_flow_algorithm
from gridfoam.algorithm.result import residuals_met
from gridfoam.fv.discretization import FvDiscretization
from gridfoam.fv.operators.div import gauss_div
from gridfoam.linalg.solver_provider import SolverProvider
from gridfoam.meta.config import GridfoamConfig
from gridfoam.runner import Runner, RunState


def flow_case(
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
) -> GridfoamConfig:
    """Build a laminar slip-channel case on ``directory``.

    Parameters
    ----------
    directory : pathlib.Path
        Directory that receives ``output`` (the config itself is inline).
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

    Returns
    -------
    GridfoamConfig
        Case that :class:`~gridfoam.runner.Runner` can execute.
    """
    if ddt is None:
        ddt = "steadyState" if algorithm == "SIMPLE" else "Euler"
    control: dict[str, object] = {
        "nNonOrthogonalCorrectors": 0,
        "pRefCell": 0,
        "pRefValue": 0,
    }
    if algorithm == "SIMPLE":
        block = {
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
            "device": "cpu",
            "control": {
                "deltaT": delta_t,
                "endTime": end_time,
                "writeInterval": 1,
                "precision": "float64",
                "output": {
                    "output_dir": str(directory / "out"),
                    "base_name": "channel",
                    "overwrite_file": True,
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
                            "type": "slip",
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


def completed_steps(config: GridfoamConfig) -> list[RunState]:
    """Run ``config`` to completion and return each completed step.

    Parameters
    ----------
    config : GridfoamConfig
        Case passed to :meth:`Runner.from_config`.

    Returns
    -------
    list of RunState
        Steps yielded by :meth:`Runner.iterate`, in order.
    """
    return list(Runner.from_config(config).iterate())


def test_simple_step_meets_loose_residual_control(tmp_path: Path) -> None:
    """A loose residualControl marks one SIMPLE step converged.

    The corrected flux of the uniform channel stays finite. On this mesh
    the discrete divergence is the pressure-Poisson residual.
    """
    config = flow_case(
        tmp_path,
        residual={"p": 1.0e20, "U": 1.0e20},
    )
    scheme = FvDiscretization(config.simulator.fv_schemes)
    built = make_flow_algorithm(
        scheme,
        SolverProvider(config.simulator.fv_solution),
        config.simulator.fv_solution,
    )
    assert isinstance(built, Simple)

    states = completed_steps(config)
    assert len(states) == 1
    state = states[0]
    simple = config.simulator.fv_solution.SIMPLE
    assert simple is not None
    assert state.converged
    assert residuals_met(state.performances, simple.residual_control)
    divergence = gauss_div(state.phi.grid, state.phi)
    assert bool(torch.isfinite(divergence).all())
    assert float(divergence.abs().max()) < 1.0e-4
