"""Run the RANS (kOmegaSST) Ahmed-body case from the repository root."""

from __future__ import annotations

import pathlib

from gridfoam.runner import Runner

_CASE = pathlib.Path("examples/ahmed_body_rans/gridfoam/case.yaml")


def main() -> None:
    """Run the case. Paths in the YAML are relative to the repository root.

    Raises
    ------
    SystemExit
        The current directory is not the repository root.
    """
    if not _CASE.is_file():
        raise SystemExit("run from the repository root")
    Runner.from_config(_CASE).run()


if __name__ == "__main__":
    main()
