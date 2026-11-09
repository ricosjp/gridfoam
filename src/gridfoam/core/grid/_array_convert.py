import numpy as np
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor


def to_float(
    values: np.ndarray, *, dtype: torch.dtype, device: torch.device
) -> Float[Tensor, "*"]:
    """Copy a NumPy array to a floating tensor.

    Always copies so fluxel buffers are not pinned.

    Parameters
    ----------
    values : np.ndarray
        NumPy array that is copied into the result.
    dtype : torch.dtype
        Floating-point dtype of the copied tensor.
    device : torch.device
        Device that stores the copied tensor.

    Returns
    -------
    torch.Tensor
        Floating-point copy of ``values``.
    """
    return torch.tensor(np.asarray(values), dtype=dtype, device=device)


def to_index(values: np.ndarray, *, device: torch.device) -> Int[Tensor, "*"]:
    """Copy a NumPy array to an integer tensor.

    Always copies so fluxel buffers are not pinned.

    Parameters
    ----------
    values : np.ndarray
        NumPy array that is copied into the result.
    device : torch.device
        Device that stores the copied tensor.

    Returns
    -------
    torch.Tensor
        Integer copy of ``values`` with dtype ``torch.long``.
    """
    return torch.tensor(np.asarray(values), dtype=torch.long, device=device)


def to_bool(values: np.ndarray, *, device: torch.device) -> Bool[Tensor, "*"]:
    """Copy a NumPy array to a boolean tensor.

    Always copies so fluxel buffers are not pinned.

    Parameters
    ----------
    values : np.ndarray
        NumPy array that is copied into the result.
    device : torch.device
        Device that stores the copied tensor.

    Returns
    -------
    torch.Tensor
        Boolean copy of ``values``.
    """
    return torch.tensor(np.asarray(values), dtype=torch.bool, device=device)
