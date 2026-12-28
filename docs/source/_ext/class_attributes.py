"""Render NumPy field descriptions once, with the matching attribute."""

import re
from dataclasses import dataclass
from importlib import import_module

from numpydoc.docscrape import NumpyDocString
from sphinx.application import Sphinx


@dataclass(frozen=True)
class FieldDescriptions:
    """A pickleable lookup for the Sphinx autosummary template context."""

    def __getitem__(self, fullname: str) -> dict[str, str]:
        """Expand grouped entries such as 'owner, neighbour'."""
        module, _, name = fullname.rpartition(".")
        cls = getattr(import_module(module), name)
        doc = NumpyDocString(cls.__doc__ or "")
        return {
            field.strip(): "\n".join(entry.desc)
            for entry in doc["Attributes"]
            for field in entry.name.split(",")
        }


def omit_inline_list(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: object,
    lines: list[str],
) -> None:
    """Leave the field descriptions to the generated class template."""
    if (
        what == "class"
        and "Attributes" in lines
        and app.env.docname.endswith("/" + name)
    ):
        doc = NumpyDocString("\n".join(lines))
        doc["Attributes"] = []
        lines[:] = str(doc).splitlines()


def format_constructor(
    app: Sphinx,
    what: str,
    name: str,
    obj: object,
    options: object,
    signature: str | None,
    return_annotation: str | None,
) -> tuple[str, str | None] | None:
    """Keep generated defaults parseable so Sphinx can link parameter types."""
    if what != "class" or signature is None:
        return None
    signature = re.sub(r"(=\s*)<factory>", r"\1...", signature)
    signature = re.sub(r"(=\s*)<function ([\w.]+)>", r"\1\2", signature)
    return signature, return_annotation


def setup(app: Sphinx) -> dict[str, bool]:
    """Process the class docstring before numpydoc formats the sections."""
    app.connect("autodoc-process-signature", format_constructor)
    app.connect("autodoc-process-docstring", omit_inline_list, priority=400)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
