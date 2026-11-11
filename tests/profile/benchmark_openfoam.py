"""Run the OpenFOAM motorBike example on a temporary copy."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from tests.profile.case import REPO_DIR, Resolution

OPENFOAM_CASE_DIR = REPO_DIR / "examples" / "motorBike_laminar" / "openfoam"
OPENFOAM_DEVICE_NAME = "OpenFOAM 6 ranks"
STAGED_ITEMS = ("Allrun", "Allclean", "system", "constant", "0.orig")
GENERATED_CONSTANT = ("polyMesh", "triSurface", "extendedFeatureEdgeMesh")
BLOCK_MESH_RE = re.compile(r"(hex\s*\(0 1 2 3 4 5 6 7\)\s*)\(\d+ \d+ \d+\)")
END_TIME_RE = re.compile(r"(?m)^(endTime\s+)[^;]+;")
DELTA_T_RE = re.compile(r"(?m)^deltaT\s+([^;]+);")
CELLS_RE = re.compile(r"^\s*cells:\s+(\d+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class OpenFoamResult:
    """Wall time and size of one OpenFOAM run.

    Attributes
    ----------
    elapsed_s : float
        Wall time of ``Allrun``.
    n_cells : int
        Cells of the final mesh.
    """

    elapsed_s: float
    n_cells: int


def patch_block_mesh(text: str, resolution: Resolution) -> str:
    """Replace the hex block resolution of a ``blockMeshDict``.

    Parameters
    ----------
    text : str
        Dictionary contents.
    resolution : tuple of int
        Cells along x, y and z.

    Returns
    -------
    str
        Patched contents.

    Raises
    ------
    ValueError
        The dictionary has no single-block hex entry.
    """
    nx, ny, nz = resolution
    patched, count = BLOCK_MESH_RE.subn(
        rf"\g<1>({nx} {ny} {nz})", text, count=1
    )
    if count != 1:
        raise ValueError("blockMeshDict has no hex block to patch")
    return patched


def patch_end_time(text: str, end_time: float) -> str:
    """Replace ``endTime`` in a ``controlDict``.

    Parameters
    ----------
    text : str
        Dictionary contents.
    end_time : float
        New end time.

    Returns
    -------
    str
        Patched contents.

    Raises
    ------
    ValueError
        The dictionary has no ``endTime`` entry.
    """
    patched, count = END_TIME_RE.subn(rf"\g<1>{end_time:g};", text, count=1)
    if count != 1:
        raise ValueError("controlDict has no endTime to patch")
    return patched


def read_delta_t(text: str) -> float:
    """Read ``deltaT`` from a ``controlDict``.

    Parameters
    ----------
    text : str
        Dictionary contents.

    Returns
    -------
    float
        Time step.

    Raises
    ------
    ValueError
        The dictionary has no ``deltaT`` entry.
    """
    match = DELTA_T_RE.search(text)
    if match is None:
        raise ValueError("controlDict has no deltaT")
    return float(match.group(1))


def parse_cells(text: str) -> int | None:
    """Read the last ``cells:`` count from ``checkMesh`` output.

    Parameters
    ----------
    text : str
        ``checkMesh`` stdout or ``log.checkMesh``.

    Returns
    -------
    int or None
        Cell count, or ``None`` when absent.
    """
    matches = CELLS_RE.findall(text)
    return int(matches[-1]) if matches else None


class OpenFoamCase:
    """OpenFOAM motorBike run on a staged copy of the example case.

    ``Allrun``, ``Allclean``, ``system``, ``constant`` and ``0.orig`` are
    copied to a temporary directory beside a ``data`` symlink, so the
    example directory is never modified.

    Parameters
    ----------
    resolution : tuple of int
        ``blockMeshDict`` hex resolution.
    end_time : float, optional
        ``controlDict`` endTime, or the example value when omitted.
    source : Path, optional
        Example case directory.
    work_dir : Path, optional
        Parent of the temporary staging directory.
    """

    def __init__(
        self,
        resolution: Resolution,
        *,
        end_time: float | None = None,
        source: Path = OPENFOAM_CASE_DIR,
        work_dir: Path | None = None,
    ) -> None:
        self.resolution = resolution
        self.end_time = end_time
        self.source = Path(source)
        self.work_dir = work_dir

    @staticmethod
    def available(source: Path = OPENFOAM_CASE_DIR) -> bool:
        """Whether ``blockMesh`` is on PATH and the example has ``Allrun``.

        Parameters
        ----------
        source : Path, optional
            Example case directory.

        Returns
        -------
        bool
            ``True`` when the case can run.
        """
        return (
            shutil.which("blockMesh") is not None
            and (Path(source) / "Allrun").is_file()
        )

    def stage(self, root: Path) -> Path:
        """Copy and patch the example case under ``root``.

        Parameters
        ----------
        root : Path
            Empty directory that receives ``openfoam`` and ``data``.

        Returns
        -------
        Path
            Staged case directory.
        """
        case_dir = root / "openfoam"
        case_dir.mkdir(parents=True)
        for name in STAGED_ITEMS:
            src = self.source / name
            dst = case_dir / name
            if src.is_dir():
                ignore = (
                    shutil.ignore_patterns(*GENERATED_CONSTANT)
                    if name == "constant"
                    else None
                )
                shutil.copytree(src, dst, ignore=ignore)
            elif src.exists():
                shutil.copy2(src, dst)
        data = (self.source.parent / "data").resolve()
        (root / "data").symlink_to(data, target_is_directory=True)

        block_mesh = case_dir / "system" / "blockMeshDict"
        block_mesh.write_text(
            patch_block_mesh(block_mesh.read_text(), self.resolution)
        )
        if self.end_time is not None:
            control = case_dir / "system" / "controlDict"
            control.write_text(
                patch_end_time(control.read_text(), self.end_time)
            )
        return case_dir

    def run(self) -> OpenFoamResult:
        """Stage, clean and run the case, timing ``Allrun``.

        Returns
        -------
        OpenFoamResult
            Wall time and cell count.

        Raises
        ------
        subprocess.CalledProcessError
            ``Allclean``, ``Allrun`` or ``checkMesh`` failed.
        RuntimeError
            No cell count was found.
        """
        with tempfile.TemporaryDirectory(
            prefix="gridfoam-openfoam-", dir=self.work_dir
        ) as tmp:
            case_dir = self.stage(Path(tmp))
            subprocess.run(["./Allclean"], cwd=case_dir, check=True)
            start = time.perf_counter()
            subprocess.run(["./Allrun"], cwd=case_dir, check=True)
            elapsed_s = time.perf_counter() - start
            return OpenFoamResult(elapsed_s, _count_cells(case_dir))


def _count_cells(case_dir: Path) -> int:
    log = case_dir / "log.checkMesh"
    n_cells = parse_cells(log.read_text()) if log.exists() else None
    if n_cells is None:
        result = subprocess.run(
            ["checkMesh", "-constant"],
            cwd=case_dir,
            check=True,
            capture_output=True,
            text=True,
        )
        n_cells = parse_cells(result.stdout)
    if n_cells is None:
        raise RuntimeError(f"no cell count found for {case_dir}")
    return n_cells
