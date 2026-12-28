"""Common discretization for the Taylor–Green and ABC decay studies."""

import math
from pathlib import Path

from gridfoam.meta.config import GridfoamConfig


def periodic_config(
    cells: int,
    algorithm: str,
    scheme: str,
    dt: float,
    nu: float,
    *,
    end: float,
    output: Path,
    cube: bool,
) -> GridfoamConfig:
    """Configure the same transient schemes on a periodic square or cube."""
    control = {"nNonOrthogonalCorrectors": 0, "pRefCell": 0, "pRefValue": 0.0}
    if algorithm == "PISO":
        block = {"PISO": {**control, "nCorrectors": 3}}
    else:
        block = {
            "PIMPLE": {
                **control,
                "nOuterCorrectors": 3,
                "nCorrectors": 2,
                "consistent": False,
            }
        }
    solver = {"tolerance": 1e-12, "relTol": 0.0, "maxIter": 2000}
    length = 2.0 * math.pi
    boundary = (
        {}
        if cube
        else {
            "frontAndBack": {
                "type": "empty",
                "patches": ["domain:zMinus", "domain:zPlus"],
            }
        }
    )
    data = {
        "fluxel": {
            "domain": {
                "coordinate_system": "cartesian",
                "lower": [0.0, 0.0, 0.0],
                "upper": [length, length, length if cube else 0.1],
            },
            "root_resolution": [cells, cells, cells if cube else 1],
            "target_level": 0,
            "n_leaf_refinement": 0,
            "periodic": [True, True, cube],
            "ibm_type": "axis_projected",
            "motion": "static",
        },
        "simulator": {
            "control": {
                "deltaT": dt,
                "endTime": end,
                "writeInterval": 1000000,
                "precision": "float64",
                "output": {
                    "output_dir": str(output),
                    "base_name": "abc" if cube else "tg",
                    "overwrite_file": True,
                },
            },
            "fvSchemes": {
                "ddtSchemes": {"default": scheme},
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
                    "p": {"solver": "PCG", "preconditioner": "DIC", **solver},
                    "pFinal": {
                        "solver": "PCG",
                        "preconditioner": "DIC",
                        **solver,
                    },
                    "U": {
                        "solver": "PBiCGStab",
                        "preconditioner": "DILU",
                        **solver,
                    },
                    "UFinal": {
                        "solver": "PBiCGStab",
                        "preconditioner": "DILU",
                        **solver,
                    },
                },
                **block,
                "relaxationFactors": {
                    "fields": {"p": 1.0},
                    "equations": {"U": 1.0},
                },
            },
            "conditions": {
                "U": {
                    "dimension": "[0 1 -1 0 0 0 0]",
                    "internal": [0.0, 0.0, 0.0],
                    "boundary": boundary,
                },
                "p": {
                    "dimension": "[0 2 -2 0 0 0 0]",
                    "internal": 0.0,
                    "boundary": boundary,
                },
            },
            "properties": {
                "transport": {"type": "Newtonian", "nu": nu},
                "turbulence": {"simulationType": "laminar", "model": "Stokes"},
            },
            "device": "cpu",
        },
    }
    return GridfoamConfig.model_validate(data)
