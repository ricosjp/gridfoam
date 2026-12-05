"""Boundary conditions and their evaluation."""

from gridfoam.boundary.conditions.basic import (
    CalculatedBC,
    DirichletBC,
    EmptyBC,
    NeumannBC,
    NoSlipBC,
    SlipBC,
    ZeroGradientBC,
)
from gridfoam.boundary.conditions.factory import (
    create_boundary_condition,
)
from gridfoam.boundary.conditions.flow import (
    FixedFluxPressureBC,
    InletOutletBC,
    PressureInletOutletVelocityBC,
    TotalPressureBC,
)
from gridfoam.boundary.conditions.heat import (
    ExternalWallHeatFluxTemperatureBC,
    MarshakRadiationBC,
)
from gridfoam.boundary.conditions.interfaces import (
    BoundaryCondition,
    BoundaryInputs,
    CoupledBoundaryCondition,
    Evaluation,
    LocalBoundaryCondition,
)
from gridfoam.boundary.conditions.wall import (
    AlphatWallFunctionBC,
    EpsilonWallFunctionBC,
    KqRWallFunctionBC,
    NutKWallFunctionBC,
    NutUSpaldingWallFunctionBC,
    OmegaWallFunctionBC,
)
from gridfoam.boundary.correct import (
    apply_fixed_cells,
    correct_boundary,
    correct_coupled_boundary,
    evaluate_boundaries,
    evaluate_local_boundaries,
    zero_gradient_field,
)

__all__ = [
    "AlphatWallFunctionBC",
    "BoundaryCondition",
    "BoundaryInputs",
    "CoupledBoundaryCondition",
    "Evaluation",
    "LocalBoundaryCondition",
    "CalculatedBC",
    "DirichletBC",
    "EmptyBC",
    "EpsilonWallFunctionBC",
    "ExternalWallHeatFluxTemperatureBC",
    "FixedFluxPressureBC",
    "InletOutletBC",
    "KqRWallFunctionBC",
    "MarshakRadiationBC",
    "NeumannBC",
    "NoSlipBC",
    "NutKWallFunctionBC",
    "NutUSpaldingWallFunctionBC",
    "OmegaWallFunctionBC",
    "PressureInletOutletVelocityBC",
    "SlipBC",
    "TotalPressureBC",
    "ZeroGradientBC",
    "apply_fixed_cells",
    "correct_boundary",
    "correct_coupled_boundary",
    "evaluate_boundaries",
    "evaluate_local_boundaries",
    "create_boundary_condition",
    "zero_gradient_field",
]
