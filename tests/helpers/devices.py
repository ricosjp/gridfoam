"""Compare a numerical result on CPU with the same call on CUDA."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest
import torch
from torch import Tensor


def assert_matches_cuda[T](
    function: Callable[..., T],
    *args: object,
    rtol: float = 1e-10,
    atol: float = 1e-10,
    **kwargs: object,
) -> None:
    """Run ``function`` on CPU and CUDA and require the results to agree.

    Arguments that implement ``to`` are moved. Tensors are compared after
    the CUDA result is copied back to CPU. A tuple result compares each
    entry. Objects with a ``data`` tensor, such as a field, compare that
    tensor.

    Parameters
    ----------
    function : callable
        Numerical operation. It must accept the moved arguments.
    *args
        Positional inputs. Grids and tensors are moved per device.
    rtol, atol : float, optional
        Relative and absolute tolerances. Iterative solvers may need a
        wider band; the caller records that reason in the test docstring.
    **kwargs
        Keyword inputs passed through unchanged.

    Raises
    ------
    pytest.skip.Exception
        CUDA is not available.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    cpu = function(*_move(args, "cpu"), **kwargs)
    cuda = function(*_move(args, "cuda"), **kwargs)
    _assert_close(cuda, cpu, rtol=rtol, atol=atol)


def assert_case_matches_cuda[T](
    run: Callable[[str], T], *, rtol: float, atol: float
) -> None:
    """Run a whole case on CPU and CUDA and require the results to agree.

    Use this instead of :func:`assert_matches_cuda` when the inputs are
    built from a configuration on the device, such as a ``Runner`` case.

    Parameters
    ----------
    run : callable
        ``run(device)`` builds and runs the case on ``device`` and returns
        what :func:`assert_matches_cuda` compares.
    rtol, atol : float
        Relative and absolute tolerances; the caller records why.

    Raises
    ------
    pytest.skip.Exception
        CUDA is not available.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    _assert_close(run("cuda"), run("cpu"), rtol=rtol, atol=atol)


def _move(values: Sequence[object], device: str) -> tuple[object, ...]:
    moved: list[object] = []
    for value in values:
        if isinstance(value, Tensor):
            moved.append(value.to(device))
        elif hasattr(value, "to"):
            moved.append(value.to(device))
        else:
            moved.append(value)
    return tuple(moved)


def _assert_close(
    cuda: object,
    cpu: object,
    *,
    rtol: float,
    atol: float,
) -> None:
    if isinstance(cuda, Tensor) and isinstance(cpu, Tensor):
        torch.testing.assert_close(
            cuda.detach().cpu(),
            cpu.detach().cpu(),
            rtol=rtol,
            atol=atol,
        )
        return
    if isinstance(cuda, tuple) and isinstance(cpu, tuple):
        if len(cuda) != len(cpu):
            raise AssertionError("CPU and CUDA returned different lengths")
        for cuda_item, cpu_item in zip(cuda, cpu, strict=True):
            _assert_close(cuda_item, cpu_item, rtol=rtol, atol=atol)
        return
    cuda_data = getattr(cuda, "data", None)
    cpu_data = getattr(cpu, "data", None)
    if isinstance(cuda_data, Tensor) and isinstance(cpu_data, Tensor):
        _assert_close(cuda_data, cpu_data, rtol=rtol, atol=atol)
        return
    raise TypeError(
        "assert_matches_cuda expects a tensor, a tuple of tensors, "
        "or an object with a data tensor"
    )
