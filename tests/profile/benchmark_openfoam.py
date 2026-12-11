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
# Allrun decomposes with this dictionary.
DECOMPOSE_PAR_DICT = Path("system") / "decomposeParDict.6"
STAGED_ITEMS = ("Allrun", "Allclean", "system", "constant", "0.orig")
GENERATED_CONSTANT = ("polyMesh", "triSurface", "extendedFeatureEdgeMesh")
BLOCK_MESH_RE = re.compile(r"(hex\s*\(0 1 2 3 4 5 6 7\)\s*)\(\d+ \d+ \d+\)")
END_TIME_RE = re.compile(r"(?m)^(endTime\s+)[^;]+;")
DELTA_T_RE = re.compile(r"(?m)^deltaT\s+([^;]+);")
CELLS_RE = re.compile(r"^\s*cells:\s+(\d+)\s*$", re.MULTILINE)
N_SUBDOMAINS_RE = re.compile(r"(?m)^\s*numberOfSubdomains\s+(\d+)\s*;")
EXECUTION_TIME_RE = re.compile(r"(?m)^ExecutionTime\s*=\s*([0-9.eE+-]+)\s*s")


@dataclass(frozen=True)
class OpenFoamResult:
    """Wall time and size of one OpenFOAM run.

    Attributes
    ----------
    elapsed_s : float
        Wall time of ``Allrun``: meshing, decomposition, potentialFoam,
        the solver, reconstruction and VTK output.
    solve_s : float
        Last ``ExecutionTime`` of ``log.simpleFoam``: the solver run
        alone, including its start-up, as rank-0 CPU time.
    n_cells : int
        Cells of the final mesh.
    """

    elapsed_s: float
    solve_s: float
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


def parse_n_subdomains(text: str) -> int:
    """Read ``numberOfSubdomains`` from a ``decomposeParDict``.

    Parameters
    ----------
    text : str
        Dictionary contents.

    Returns
    -------
    int
        Number of MPI ranks.

    Raises
    ------
    ValueError
        The dictionary has no ``numberOfSubdomains`` entry.
    """
    match = N_SUBDOMAINS_RE.search(text)
    if match is None:
        raise ValueError("decomposeParDict has no numberOfSubdomains")
    return int(match.group(1))


def openfoam_n_procs(source: Path = OPENFOAM_CASE_DIR) -> int:
    """MPI ranks that ``Allrun`` uses for the example case.

    Parameters
    ----------
    source : Path, optional
        Example case directory.

    Returns
    -------
    int
        ``numberOfSubdomains`` of :data:`DECOMPOSE_PAR_DICT`.
    """
    return parse_n_subdomains((Path(source) / DECOMPOSE_PAR_DICT).read_text())


def openfoam_device_name(n_procs: int) -> str:
    """Device label of an OpenFOAM run on ``n_procs`` ranks.

    Parameters
    ----------
    n_procs : int
        MPI ranks, or 1 for a serial run.

    Returns
    -------
    str
        Label such as ``"OpenFOAM 6 ranks"`` or ``"OpenFOAM serial"``.
    """
    if n_procs == 1:
        return "OpenFOAM serial"
    return f"OpenFOAM {n_procs} ranks"


def parse_execution_time(text: str) -> float | None:
    """Read the last ``ExecutionTime`` of a solver log.

    Parameters
    ----------
    text : str
        Contents of ``log.simpleFoam``.

    Returns
    -------
    float or None
        Seconds, or ``None`` when the log has no time step.
    """
    matches = EXECUTION_TIME_RE.findall(text)
    return float(matches[-1]) if matches else None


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
    serial : bool, optional
        Run ``Allrun -serial`` in one process instead of on the MPI ranks
        of :data:`DECOMPOSE_PAR_DICT`.
    """

    def __init__(
        self,
        resolution: Resolution,
        *,
        end_time: float | None = None,
        source: Path = OPENFOAM_CASE_DIR,
        work_dir: Path | None = None,
        serial: bool = False,
    ) -> None:
        self.resolution = resolution
        self.end_time = end_time
        self.source = Path(source)
        self.work_dir = work_dir
        self.serial = serial

    @property
    def n_procs(self) -> int:
        """Processes the run uses: 1 when serial, else the MPI ranks."""
        return 1 if self.serial else openfoam_n_procs(self.source)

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
            No solver time or cell count was found.
        """
        with tempfile.TemporaryDirectory(
            prefix="gridfoam-openfoam-", dir=self.work_dir
        ) as tmp:
            case_dir = self.stage(Path(tmp))
            subprocess.run(["./Allclean"], cwd=case_dir, check=True)
            allrun = ["./Allrun", "-serial"] if self.serial else ["./Allrun"]
            start = time.perf_counter()
            subprocess.run(allrun, cwd=case_dir, check=True)
            elapsed_s = time.perf_counter() - start
            return OpenFoamResult(
                elapsed_s, _solve_time(case_dir), _count_cells(case_dir)
            )


def _solve_time(case_dir: Path) -> float:
    log = case_dir / "log.simpleFoam"
    solve_s = parse_execution_time(log.read_text()) if log.exists() else None
    if solve_s is None:
        raise RuntimeError(f"no ExecutionTime found in {log}")
    return solve_s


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
