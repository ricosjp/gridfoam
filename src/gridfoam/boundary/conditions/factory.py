"""Build runtime boundary conditions from their YAML configuration.

``BOUNDARY_CONDITION_BUILDERS`` maps every ``type`` value of the
``BoundaryConditionConfig`` union to the function that instantiates
the matching ``BoundaryCondition``.  Adding a condition means a
config class in ``gridfoam.meta.config.condition``, a runtime class in
one of the ``conditions`` modules and one entry in that table;
``tests/unit/boundary/conditions/test_factory.py`` checks that the
table and the ``BoundaryConditionType`` enum stay in step.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import torch

from gridfoam.boundary.conditions.basic import (
    CalculatedBC,
    DirichletBC,
    EmptyBC,
    NeumannBC,
    NoSlipBC,
    SlipBC,
    ZeroGradientBC,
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
from gridfoam.boundary.conditions.interfaces import BoundaryCondition
from gridfoam.boundary.conditions.wall import (
    AlphatWallFunctionBC,
    EpsilonWallFunctionBC,
    KqRWallFunctionBC,
    NutKWallFunctionBC,
    NutUSpaldingWallFunctionBC,
    OmegaWallFunctionBC,
)
from gridfoam.meta.config.condition import (
    AlphatWallFunctionConfig,
    BoundaryConditionConfig,
    EpsilonWallFunctionConfig,
    ExternalWallHeatFluxTemperatureConfig,
    MarshakRadiationConfig,
    NutKWallFunctionConfig,
    NutUSpaldingWallFunctionConfig,
    OmegaWallFunctionConfig,
    OptionalValueBoundaryConfig,
    TotalPressureBoundaryConfig,
    ValueBoundaryConfig,
)
from gridfoam.meta.enums import BoundaryConditionType

type Builder = Callable[..., BoundaryCondition]
"""``(cfg, dtype, device) -> BoundaryCondition`` for one ``type``."""


def _tensor(
    value: object, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    return torch.tensor(value, dtype=dtype, device=device)


def _fixed_value(
    cfg: ValueBoundaryConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    return DirichletBC(_tensor(cfg.value, dtype, device))


def _fixed_gradient(
    cfg: ValueBoundaryConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    return NeumannBC(_tensor(cfg.value, dtype, device))


def _calculated(
    cfg: ValueBoundaryConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    return CalculatedBC(_tensor(cfg.value, dtype, device))


def _inlet_outlet(
    cfg: ValueBoundaryConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    return InletOutletBC(_tensor(cfg.value, dtype, device))


def _pressure_inlet_outlet_velocity(
    cfg: OptionalValueBoundaryConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    tangential = (
        None if cfg.value is None else _tensor(cfg.value, dtype, device)
    )
    return PressureInletOutletVelocityBC(tangential)


def _total_pressure(
    cfg: TotalPressureBoundaryConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    return TotalPressureBC(_tensor(cfg.value, dtype, device), gamma=cfg.gamma)


def _nut_k_wall_function(
    cfg: NutKWallFunctionConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    return NutKWallFunctionBC(cfg.Cmu, cfg.kappa, cfg.E)


def _epsilon_wall_function(
    cfg: EpsilonWallFunctionConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    return EpsilonWallFunctionBC(cfg.Cmu, cfg.kappa, cfg.E)


def _omega_wall_function(
    cfg: OmegaWallFunctionConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    return OmegaWallFunctionBC(cfg.Cmu, cfg.kappa, cfg.E)


def _nut_u_spalding_wall_function(
    cfg: NutUSpaldingWallFunctionConfig,
    dtype: torch.dtype,
    device: torch.device,
) -> BoundaryCondition:
    return NutUSpaldingWallFunctionBC(cfg.kappa, cfg.E)


def _alphat_wall_function(
    cfg: AlphatWallFunctionConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    return AlphatWallFunctionBC(
        Cmu=cfg.Cmu, kappa=cfg.kappa, E=cfg.E, Pr=cfg.Pr, Prt=cfg.Prt
    )


def _external_wall_heat_flux_temperature(
    cfg: ExternalWallHeatFluxTemperatureConfig,
    dtype: torch.dtype,
    device: torch.device,
) -> BoundaryCondition:
    return ExternalWallHeatFluxTemperatureBC(
        mode=cfg.mode,
        Q=cfg.Q,
        q=cfg.q,
        h=cfg.h,
        Ta=cfg.Ta,
        emissivity=cfg.emissivity,
        thickness_layers=tuple(cfg.thickness_layers),
        kappa_layers=tuple(cfg.kappa_layers),
        relaxation=cfg.relaxation,
        qr_relaxation=cfg.qr_relaxation,
    )


def _marshak_radiation(
    cfg: MarshakRadiationConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    wall_e = 1.0 if cfg.emissivity <= 0.0 else cfg.emissivity
    return MarshakRadiationBC(emissivity=wall_e)


def _bare(condition: type[BoundaryCondition]) -> Builder:
    """Builder of a condition with no parameters."""

    def build(
        cfg: BoundaryConditionConfig, dtype: torch.dtype, device: torch.device
    ) -> BoundaryCondition:
        return condition()

    return build


BOUNDARY_CONDITION_BUILDERS: Mapping[BoundaryConditionType, Builder] = (
    MappingProxyType(
        {
            # -- type and patches only -------------------------------------
            BoundaryConditionType.ZERO_GRADIENT: _bare(ZeroGradientBC),
            BoundaryConditionType.EMPTY: _bare(EmptyBC),
            BoundaryConditionType.SLIP: _bare(SlipBC),
            BoundaryConditionType.NO_SLIP: _bare(NoSlipBC),
            BoundaryConditionType.FIXED_FLUX_PRESSURE: _bare(
                FixedFluxPressureBC
            ),
            BoundaryConditionType.KQR_WALL_FUNCTION: _bare(KqRWallFunctionBC),
            # -- prescribed value --------------------------------------------
            BoundaryConditionType.FIXED_VALUE: _fixed_value,
            BoundaryConditionType.FIXED_GRADIENT: _fixed_gradient,
            BoundaryConditionType.CALCULATED: _calculated,
            BoundaryConditionType.INLET_OUTLET: _inlet_outlet,
            BoundaryConditionType.PRESSURE_INLET_OUTLET_VELOCITY: (
                _pressure_inlet_outlet_velocity
            ),
            BoundaryConditionType.TOTAL_PRESSURE: _total_pressure,
            # -- wall functions ------------------------------------------------
            BoundaryConditionType.NUT_K_WALL_FUNCTION: _nut_k_wall_function,
            BoundaryConditionType.EPSILON_WALL_FUNCTION: _epsilon_wall_function,
            BoundaryConditionType.OMEGA_WALL_FUNCTION: _omega_wall_function,
            BoundaryConditionType.NUT_U_SPALDING_WALL_FUNCTION: (
                _nut_u_spalding_wall_function
            ),
            BoundaryConditionType.ALPHAT_WALL_FUNCTION: _alphat_wall_function,
            # -- heat and radiation ------------------------------------------
            BoundaryConditionType.EXTERNAL_WALL_HEAT_FLUX_TEMPERATURE: (
                _external_wall_heat_flux_temperature
            ),
            BoundaryConditionType.MARSHAK_RADIATION: _marshak_radiation,
        }
    )
)
"""Runtime builder of every ``BoundaryConditionType``."""


def create_boundary_condition(
    cfg: BoundaryConditionConfig, dtype: torch.dtype, device: torch.device
) -> BoundaryCondition:
    """Instantiate a condition from its YAML configuration.

    Parameters
    ----------
    cfg : BoundaryConditionConfig
        YAML boundary-condition entry.
    dtype : torch.dtype
        Dtype passed to the registered builder.
    device : torch.device
        Device passed to the registered builder.

    Returns
    -------
    BoundaryCondition
        Condition built for ``cfg.type``.

    Raises
    ------
    ValueError
        ``cfg.type`` has no registered builder.
    """
    builder = BOUNDARY_CONDITION_BUILDERS.get(cfg.type)
    if builder is None:
        raise ValueError(f"boundary condition {cfg.type} has no builder")
    return builder(cfg, dtype, device)
