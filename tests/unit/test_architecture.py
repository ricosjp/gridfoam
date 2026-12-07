"""Structural rules every ``gridfoam`` class and module follows.

Classes inherit only interfaces: a base defined in ``gridfoam`` may declare
abstract methods and constant class attributes, but no concrete methods.
Behavior is shared by composition instead.

Modules import a name from the module that defines it, not from a package
``__init__``; only the vocabulary packages in ``_VOCABULARY`` are exempt.
"""

from __future__ import annotations

import ast
import enum
import importlib
import inspect
import pkgutil
from collections.abc import Iterator
from pathlib import Path

import pydantic

import gridfoam.algorithm  # noqa: F401  # isort: skip  (import-cycle entry)
import gridfoam

# Bases that still carry implementation, with the classes built on them.
# Remove an entry once the base is turned into an interface or composed.
_ALLOWED: dict[str, frozenset[str]] = {}


def _gridfoam_classes() -> Iterator[type]:
    seen: set[type] = set()
    for info in pkgutil.walk_packages(gridfoam.__path__, "gridfoam."):
        if info.name.endswith("__main__"):
            continue
        module = importlib.import_module(info.name)
        for value in vars(module).values():
            if (
                inspect.isclass(value)
                and value.__module__.startswith("gridfoam")
                and value not in seen
            ):
                seen.add(value)
                yield value


def _concrete_methods(base: type) -> list[str]:
    """Methods ``base`` itself implements, ignoring dunder methods."""
    names = []
    for name, value in vars(base).items():
        if name.startswith("__") and name.endswith("__"):
            continue
        if isinstance(value, (classmethod, staticmethod)):
            value = value.__func__
        elif isinstance(value, property):
            value = value.fget
        if callable(value) and not getattr(
            value, "__isabstractmethod__", False
        ):
            names.append(name)
    return names


def _implementation_bases() -> dict[str, set[str]]:
    """Each ``gridfoam`` base with concrete methods, and its subclasses."""
    found: dict[str, set[str]] = {}
    exempt = (pydantic.BaseModel, enum.Enum, BaseException)
    for cls in _gridfoam_classes():
        if issubclass(cls, exempt):
            continue
        for base in cls.__bases__:
            if base.__module__.startswith("gridfoam") and _concrete_methods(
                base
            ):
                key = f"{base.__module__}.{base.__qualname__}"
                found.setdefault(key, set()).add(cls.__qualname__)
    return found


class TestInheritance:
    """Classes inherit only interfaces, with no stale exceptions."""

    def test_classes_inherit_only_interfaces(self) -> None:
        found = _implementation_bases()
        unexpected = {
            base: sorted(children - _ALLOWED.get(base, frozenset()))
            for base, children in found.items()
            if children - _ALLOWED.get(base, frozenset())
        }
        assert not unexpected, (
            "inherit an interface and compose shared behavior instead: "
            f"{unexpected}"
        )

    def test_allowed_exceptions_are_still_needed(self) -> None:
        # Shrink _ALLOWED when a base is refactored, so it cannot regrow.
        found = _implementation_bases()
        stale = {
            base: sorted(children - found.get(base, set()))
            for base, children in _ALLOWED.items()
            if children - found.get(base, set())
        }
        assert not stale, f"remove these from _ALLOWED: {stale}"


# Packages imported through their exports, because almost every module uses
# them. See "Import from the owning module" in the architecture guidelines.
_VOCABULARY = frozenset({"gridfoam.core.fields", "gridfoam.meta.config"})

_SRC = Path(gridfoam.__file__).resolve().parent.parent


def _dotted(path: Path) -> str:
    return ".".join(path.relative_to(_SRC).with_suffix("").parts)


def _package_imports() -> list[str]:
    """``from <package> import <name>`` outside a package ``__init__``.

    Importing a submodule by name from its package is allowed; only names
    re-exported by the package ``__init__`` are reported.
    """
    root = Path(gridfoam.__file__).resolve().parent
    files = sorted(root.rglob("*.py"))
    packages = {
        _dotted(path.parent) for path in files if path.name == "__init__.py"
    }
    modules = {_dotted(path) for path in files} | packages
    found = []
    for path in files:
        if path.name == "__init__.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                not isinstance(node, ast.ImportFrom)
                or node.level != 0
                or node.module not in packages
                or node.module in _VOCABULARY
            ):
                continue
            names = [
                alias.name
                for alias in node.names
                if f"{node.module}.{alias.name}" not in modules
            ]
            if names:
                found.append(
                    f"{path.relative_to(_SRC)}:{node.lineno}: "
                    f"from {node.module} import {', '.join(names)}"
                )
    return found


class TestImports:
    """Names come from their owning module, not a package ``__init__``."""

    def test_names_are_imported_from_their_owning_module(self) -> None:
        found = _package_imports()
        assert not found, (
            "import these names from the module that defines them:\n"
            + "\n".join(found)
        )
