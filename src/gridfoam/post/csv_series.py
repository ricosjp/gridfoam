"""Small CSV series with bounded memory and no handles held between steps."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path


class CsvSeries:
    """Write a header once and flush each appended row by closing its file."""

    def __init__(
        self, path: Path, header: Sequence[str], *, overwrite: bool = True
    ) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open(
            "w" if overwrite else "x", newline="", encoding="utf-8"
        ) as stream:
            csv.writer(stream).writerow(header)

    def append(self, row: Sequence[object]) -> None:
        """Append one row and close the file to flush its contents.

        Parameters
        ----------
        row : sequence of object
            Cells written as one CSV record.
        """
        self.extend((row,))

    def extend(self, rows: Iterable[Sequence[object]]) -> None:
        """Stream a batch of rows through one file handle.

        Parameters
        ----------
        rows : iterable of sequences
            CSV records in output order.
        """
        with self.path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(rows)
