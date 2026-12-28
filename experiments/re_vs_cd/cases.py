"""The shared physical problem and the two solver input formats."""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import BaseModel, PositiveFloat

from gridfoam.meta.config import GridfoamConfig

from .results import RESIDUAL

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
TEMPLATES = ROOT / "templates"
STUDIES = ("comparison", "validation", "grid")
MESHES = {"coarse": 2, "medium": 3, "fine": 4}

_ENV = Environment(
    loader=FileSystemLoader(TEMPLATES),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    trim_blocks=True,
    lstrip_blocks=True,
)


def diagnostic_root() -> Path:
    """The single study/mesh directory used by the optional field viewers."""
    return Path(
        os.environ.get("GRIDFOAM_DRAG_INPUT", OUTPUTS / "comparison/coarse")
    )


class Shape(BaseModel):
    name: Literal["sphere", "cylinder", "cube"]
    mesh_path: Path
    magU_ref: PositiveFloat
    A_ref: PositiveFloat
    L_ref: PositiveFloat


class Parameters(BaseModel):
    case: list[Shape]
    Re: list[PositiveFloat]

    def by_name(self, name: str) -> Shape:
        return next(shape for shape in self.case if shape.name == name)


def parameters() -> Parameters:
    return Parameters.model_validate(
        yaml.safe_load((ROOT / "data/parameters.yml").read_text())
    )


@dataclass(frozen=True)
class Trial:
    """One condition shared by both solvers. All lengths are in diameters."""

    shape: Shape
    re: float
    study: str
    mesh: str
    steps: int | None = None

    @property
    def nu(self) -> float:
        return self.shape.magU_ref * self.shape.L_ref / self.re

    @property
    def transient(self) -> bool:
        return self.shape.name == "cylinder" and self.re > 47

    @property
    def dt(self) -> float:
        if self.transient:
            return 0.025 * self.shape.L_ref / self.shape.magU_ref
        return 1.0

    @property
    def count(self) -> int:
        return self.steps or (4800 if self.transient else 5000)

    @property
    def bounds(self) -> tuple[tuple[int, int, float], tuple[int, int, float]]:
        x, y = (15, 15) if self.study == "validation" else (8, 4)
        z = 0.5 if self.shape.name == "cylinder" else y
        return (-x, -y, -z), (2 * x, y, z)

    def directory(self, root: Path, solver: str) -> Path:
        return (
            root
            / self.study
            / self.mesh
            / self.shape.name
            / solver
            / f"re_{self.re:g}"
        )

    def context(self) -> dict:
        lower, upper = self.bounds
        # A D-wide root cell can miss the sphere in snappyHexMesh.
        resolution = [
            int(2 * (b - a)) for a, b in zip(lower, upper, strict=True)
        ]
        return {
            "case_name": self.shape.name,
            "mesh_name": self.shape.mesh_path.name,
            "mesh_path": self.shape.mesh_path.as_posix(),
            "magU_ref": self.shape.magU_ref,
            "A_ref": self.shape.A_ref,
            "L_ref": self.shape.L_ref,
            "nu": self.nu,
            "lower": list(lower),
            "upper": list(upper),
            "resolution": resolution,
            "level": MESHES[self.mesh],
            "transient": self.transient,
            "dt": self.dt,
            "steps": self.count,
            "end": self.dt * self.count,
            "residual": RESIDUAL,
            "relax_p": 1 if self.transient else 0.3,
            "relax_u": 1 if self.transient else 0.7,
        }


def gridfoam_config(trial: Trial, target: Path, device: str) -> GridfoamConfig:
    template = _ENV.get_template("gridfoam/config.j2")
    rendered = template.render(
        **trial.context(), output_dir=str(target), device=device
    )
    return GridfoamConfig.model_validate(yaml.safe_load(rendered))


def render_openfoam(trial: Trial, target: Path) -> None:
    """Render into a new directory, without reusing an old mesh or log."""

    shutil.copytree(TEMPLATES / "openfoam", target)
    context = trial.context()

    for path in target.rglob("*"):
        if path.is_file():
            template = _ENV.get_template(
                "openfoam/" + path.relative_to(target).as_posix()
            )
            path.write_text(template.render(**context))
    surface = target / "constant/triSurface"
    surface.mkdir()
    shutil.copy2(trial.shape.mesh_path, surface)
