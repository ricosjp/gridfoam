"""Connect optional post-processing reports to completed simulation steps."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

from torch import Tensor

from gridfoam.meta.config import GridfoamConfig, PostProcessingConfig
from gridfoam.meta.field_names import (
    NU_EFF,
    PHI,
    TEMPERATURE,
    FieldName,
    field_name,
)
from gridfoam.physics.heat.buoyancy import absolute_pressure
from gridfoam.post.csv_series import CsvSeries
from gridfoam.post.diagnostics.collector import DiagnosticsCollector
from gridfoam.post.forces.evaluator import (
    COEFFICIENT_COLUMNS,
    ForceEvaluator,
    ForceResult,
)
from gridfoam.post.regions.evaluator import RegionEvaluator
from gridfoam.post.regions.interfaces import IRegion
from gridfoam.runner.interfaces import ICase
from gridfoam.runner.state import StepResult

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
            (
                post.solver_info is not None
                and post.solver_info.region_residuals,
                "region_residuals.csv",
            ),
            (post.region_statistics is not None, "regions.csv"),
        )
        if enabled
    ]


class PostProcessor:
    """Collect diagnostics, evaluate forces and regions, and write reports.

    Parameters
    ----------
    case : Simulation
        Prepared case whose fields select the reported quantities.
    regions : mapping of str to IRegion, optional
        Named regions available to ``regionStatistics`` queries.

    Raises
    ------
    ValueError
        ``solverInfo`` names a field the case does not have, or a query
        names a region not in ``regions``.
    """

    def __init__(
        self, case: Simulation, regions: Mapping[str, IRegion] | None = None
    ) -> None:
        sim = case.config.simulator
        self._named_regions = dict(regions or {})
        self._scheme = case.scheme
        self.config = sim.post_processing or PostProcessingConfig()
        output = sim.control.output
        self.forces = None
        self._coefficients = None
        self.regions = (
            None
            if self.config.region_statistics is None
            else RegionEvaluator(
                case.mesh.grid,
                self.config.region_statistics,
                self._named_regions,
            )
        )
        # Validate query fields and component choices before creating reports.
        samples = (
            {} if self.regions is None else self.regions.evaluate(case.fields)
        )
        self._region_shapes = {
            name: tuple(value.shape) for name, value in samples.items()
        }
        if self.config.force_coeff is not None:
            self.forces = ForceEvaluator(
                case.mesh.grid, self.config.force_coeff, case.scheme
            )
        self.diagnostics = DiagnosticsCollector(
            self.config, output, _reported_components(self.config, case)
        )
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
                _region_header(self._region_shapes),
                overwrite=output.overwrite_file,
            )
        )

    def record(
        self, case: ICase, state: StepResult, *, final: bool
    ) -> StepResult:
        """Collect diagnostics and evaluate scheduled forces and regions.

        Parameters
        ----------
        case : ICase
            Case that produced ``state``; supplies the current grid.
        state : StepResult
            Completed step to diagnose and, when scheduled, to sample.
        final : bool
            Whether this step ends the run and forces scheduled output.

        Returns
        -------
        StepResult
            ``state`` with forces, continuity and region samples attached.

        Raises
        ------
        ValueError
            A region statistic changes shape during the run.
        """
        self.diagnostics.record_step(
            state.index,
            grid_id=state.grid_id,
            time=state.time,
            delta_t=state.delta_t,
            phi=state.fluxes.get(PHI),
            records=state.records,
            final=final,
        )
        return replace(
            state,
            forces=self._record_forces(case, state, final=final),
            continuity=self.diagnostics.last_continuity,
            regions=self._record_regions(case, state, final=final),
        )

    def _record_forces(
        self, case: ICase, state: StepResult, *, final: bool
    ) -> ForceResult | None:
        config = self.config.force_coeff
        if config is None or (
            not final and state.index % config.write_interval
        ):
            return None
        assert self.forces is not None and self._coefficients is not None
        if self.forces.grid is not case.mesh.grid:
            self.forces = ForceEvaluator(case.mesh.grid, config, self._scheme)
        pressure = state.pressure
        heat = case.config.simulator.flow_properties.boussinesq
        if heat is not None:
            pressure = absolute_pressure(
                pressure, state.fields[TEMPERATURE], heat
            )
        result = self.forces.evaluate(
            pressure, state.velocity, state.fields[NU_EFF], time=state.time
        )
        self._coefficients.append(result.csv_row())
        return result

    def _record_regions(
        self, case: ICase, state: StepResult, *, final: bool
    ) -> dict[str, Tensor]:
        config = self.config.region_statistics
        if config is None or (
            not final and state.index % config.write_interval
        ):
            return {}
        assert self.regions is not None and self._regions is not None
        if self.regions.grid is not case.mesh.grid:
            self.regions = RegionEvaluator(
                case.mesh.grid, config, self._named_regions
            )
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


def _region_header(shapes: Mapping[str, tuple[int, ...]]) -> list[str]:
    """CSV columns: time, then each region value flattened in C order."""
    header = ["time"]
    for name, shape in shapes.items():
        if not shape:
            header.append(name)
        else:
            header.extend(
                f"{name}[{','.join(map(str, indices))}]"
                for indices in product(*(range(size) for size in shape))
            )
    return header


def _reported_components(
    config: PostProcessingConfig, case: Simulation
) -> dict[FieldName, int]:
    """Component count of each ``solverInfo`` field.

    The modules' reported fields are used unless ``solverInfo`` names
    its own.

    Raises
    ------
    ValueError
        ``solverInfo`` names a field the case does not have.
    """
    selected: list[FieldName] = [
        name
        for module in case.modules
        for name, requirement in module.fields().items()
        if requirement.reported
    ]
    if config.solver_info is not None and config.solver_info.fields is not None:
        selected = [field_name(name) for name in config.solver_info.fields]
    components = {}
    for name in selected:
        if name not in case.fields:
            raise ValueError(f"solverInfo: unknown field {name!r}")
        components[name] = math.prod(case.fields[name].component_shape)
    return components
