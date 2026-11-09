"""Discrete finite-volume operators (``fvm`` / ``fvc`` kernels).

Import from the concrete submodule (e.g. ``gridfoam.fv.operators.grad``)
rather than this package root so ``interpolate`` can load ``grad``
without a circular import through ``div`` / surface schemes.
"""
