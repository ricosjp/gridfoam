"""Connect optional post-processing reports to completed simulation steps."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

from torch import Tensor

from gridfoam.meta.config import GridfoamConfig, PostProcessingConfig
from gridfoam.meta.field_names import (
    INCIDENT_RADIATION,
    NU_EFF,
    PHI,
    TEMPERATURE,
    VELOCITY,
    FieldName,
    field_name,
)
from gridfoam.physics.heat.boussinesq import absolute_pressure
from gridfoam.physics.turbulence.transport.registry import (
    model_info,
    solves_transport,
)
from gridfoam.post._csv import CsvSeries
from gridfoam.post.diagnostics import DiagnosticsCollector
from gridfoam.post.forces import ForceEvaluator
from gridfoam.post.forces.evaluator import COEFFICIENT_COLUMNS
from gridfoam.post.regions import RegionEvaluator
from gridfoam.runner.interfaces import ICase
from gridfoam.runner.state import RunState

if TYPE_CHECKING:
    from gridfoam.runner.simulation import Simulation


def output_paths(config: GridfoamConfig) -> list[Path]:
    """Return enabled report paths for the runner's overwrite checks.

    Parameters
    ----------
    config : GridfoamConfig
        Case whose post-processing flags select report files.

    Returns
    -------
    list of Path
        Enabled report paths under the case output directory.
    """
    post = config.simulator.post_processing
    if post is None:
        return []
    root = config.simulator.control.output.output_dir
    return [
        root / name
        for enabled, name in (
            (post.force_coeff is not None, "coefficients.csv"),
            (post.continuity_error is not None, "continuity_error.csv"),
            (post.solver_info is not None, "solver_info.csv"),
            (post.region_statistics is not None, "regions.csv"),
        )
        if enabled
    ]


class PostProcessor:
    """Own report writers; numerical fields remain owned by the simulation.

    Parameters
    ----------
    case : Simulation
        Prepared case whose fields select the reported quantities.

    Raises
    ------
    ValueError
        ``solverInfo`` names a field the case does not have.
    """

    def __init__(self, case: Simulation) -> None:
        sim = case.config.simulator
        self._scheme = case.scheme
        self.config = sim.post_processing or PostProcessingConfig()
        output = sim.control.output
        self.forces = None
        self._coefficients = None
        self.regions = (
            None
            if self.config.region_statistics is None
            else RegionEvaluator(case.mesh.grid, self.config.region_statistics)
        )
        # Validate query fields and component choices before creating reports.
        samples = (
            {} if self.regions is None else self.regions.evaluate(case.fields)
        )
        self._region_shapes = {
            name: tuple(value.shape) for name, value in samples.items()
        }
        region_header = ["time"]
        for name, shape in self._region_shapes.items():
            if not shape:
                region_header.append(name)
            else:
                region_header.extend(
                    f"{name}[{','.join(map(str, indices))}]"
                    for indices in product(*(range(size) for size in shape))
                )
        if self.config.force_coeff is not None:
            self.forces = ForceEvaluator(
                case.mesh.grid, self.config.force_coeff, case.scheme
            )
        selected: list[FieldName] = [
            field_name(spec.field) for spec in sim.equations
        ]
        if case.algorithm is not None:
            selected = [VELOCITY, case.pressure_name, *selected]
            properties = sim.flow_properties
            if solves_transport(properties.turbulence):
                selected.extend(model_info(properties.turbulence).transported)
            if properties.boussinesq is not None:
                selected.append(TEMPERATURE)
            if case.radiation is not None:
                selected.append(INCIDENT_RADIATION)
        if (
            self.config.solver_info is not None
            and self.config.solver_info.fields is not None
        ):
            selected = [
                field_name(name) for name in self.config.solver_info.fields
            ]
        components = {}
        for name in selected:
            if name not in case.fields:
                raise ValueError(f"solverInfo: unknown field {name!r}")
            components[name] = math.prod(case.fields[name].component_shape)
        self.diagnostics = DiagnosticsCollector(self.config, output, components)
        if self.forces is not None:
            self._coefficients = CsvSeries(
                output.output_dir / "coefficients.csv",
                ["time", *COEFFICIENT_COLUMNS],
                overwrite=output.overwrite_file,
            )
        self._regions = (
            None
            if self.regions is None
            else CsvSeries(
                output.output_dir / "regions.csv",
                region_header,
                overwrite=output.overwrite_file,
            )
        )

    def record(self, case: ICase, state: RunState, *, final: bool) -> RunState:
        """Collect diagnostics and evaluate scheduled forces and regions.

        Parameters
        ----------
        case : ICase
            Case that produced ``state``; supplies the current grid.
        state : RunState
            Completed step to diagnose and, when scheduled, to sample.
        final : bool
            Whether this step ends the run and forces scheduled output.

        Returns
        -------
        RunState
            ``state`` with forces, continuity and region samples attached.

        Raises
        ------
        ValueError
            A region statistic changes shape during the run.
        """
        self.diagnostics.record_step(
            state.index,
            time=state.time,
            delta_t=state.delta_t,
            phi=state.fluxes.get(PHI),
            performances=state.performances,
            final=final,
        )
        force_result = None
        cfg = self.config.force_coeff
        if cfg is not None and (final or state.index % cfg.write_interval == 0):
            assert self.forces is not None and self._coefficients is not None
            if self.forces.grid is not case.mesh.grid:
                self.forces = ForceEvaluator(case.mesh.grid, cfg, self._scheme)
            pressure = state.pressure
            heat = case.config.simulator.flow_properties.boussinesq
            if heat is not None:
                pressure = absolute_pressure(
                    pressure, state.fields[TEMPERATURE], heat
                )
            force_result = self.forces.evaluate(
                pressure,
                state.velocity,
                state.fields[NU_EFF],
                time=state.time,
            )
            self._coefficients.append(force_result.csv_row())
        return replace(
            state,
            forces=force_result,
            continuity=self.diagnostics.last_continuity,
            regions=self._record_regions(case, state, final=final),
        )

    def _record_regions(
        self, case: ICase, state: RunState, *, final: bool
    ) -> dict[str, Tensor]:
        config = self.config.region_statistics
        if config is None or (
            not final and state.index % config.write_interval
        ):
            return {}
        assert self.regions is not None and self._regions is not None
        if self.regions.grid is not case.mesh.grid:
            self.regions = RegionEvaluator(case.mesh.grid, config)
        results = self.regions.evaluate(state.fields)
        if {name: tuple(value.shape) for name, value in results.items()} != (
            self._region_shapes
        ):
            raise ValueError(
                "regionStatistics: result shapes changed during run"
            )
        self._regions.append(
            [
                state.time,
                *(
                    float(component.item())
                    for value in results.values()
                    for component in value.reshape(-1)
                ),
            ]
        )
        return results
