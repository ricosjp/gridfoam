"""Use the same physical time for PIMPLE snapshots."""

from pathlib import Path

from experiments.re_vs_cd.plot_slices import (
    _find_final_openfoam_time,
    _gridfoam_samples,
)


def test_transient_times_are_not_indices(tmp_path: Path):
    for name in ("0", "0.15", "constant", "postProcessing"):
        (tmp_path / name).mkdir()
    (tmp_path / "cylinder_cells.pvd").write_text(
        '<VTKFile><Collection><DataSet timestep="0.15" '
        'file="cylinder_000006.vtu"/></Collection></VTKFile>'
    )
    assert _find_final_openfoam_time(tmp_path) == 0.15
    assert set(_gridfoam_samples(tmp_path, "cylinder")) == {0.15}
