"""Pieces shared by the estimators: operator handling, test vectors, downdating."""

from typing import Callable, NamedTuple, Optional, Union

import torch

Matvec = Callable[[torch.Tensor], torch.Tensor]
# A square tensor (dense or sparse), any object with ``.shape`` and ``@``, or a
# function mapping an (n, k) block of vectors to the (n, k) block A @ V.
Operator = Union[torch.Tensor, Matvec]


class TraceEstimate(NamedTuple):
    estimate: float
    stderr: float


def as_matvec(
    A: Operator,
    n: Optional[int],
    dtype: Optional[torch.dtype],
    device: Optional[Union[torch.device, str]],
) -> tuple[Matvec, int, torch.dtype, torch.device]:
    """Normalize ``A`` to a checked block matvec plus its size, dtype and device."""
    if hasattr(A, "shape") and hasattr(A, "__matmul__"):
        if len(A.shape) != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"A must be square, got shape {tuple(A.shape)}")
        if n is not None and n != A.shape[0]:
            raise ValueError(f"n={n} does not match A of shape {tuple(A.shape)}")
        n = A.shape[0]
        dtype = dtype or getattr(A, "dtype", None)
        device = device or getattr(A, "device", None)
        apply = lambda V: A @ V
    elif callable(A):
        if n is None:
            raise ValueError("n is required when A is a function")
        apply = A
    else:
        raise TypeError(f"A must be a square matrix or a function, got {type(A).__name__}")

    dtype = dtype or torch.get_default_dtype()
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"only float32 and float64 are supported, got {dtype}")
    device = torch.device(device or "cpu")

    def matvec(V: torch.Tensor) -> torch.Tensor:
        out = apply(V)
        if out.shape != V.shape:
            raise ValueError(
                f"A mapped a block of shape {tuple(V.shape)} to {tuple(out.shape)}"
            )
        return out

    return matvec, n, dtype, device


def sphere_vectors(
    n: int,
    k: int,
    dtype: torch.dtype,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """k independent vectors, uniform on the sphere of radius sqrt(n)."""
    omega = torch.randn(n, k, dtype=dtype, device=device, generator=generator)
    return omega * (n**0.5 / torch.linalg.norm(omega, dim=0, keepdim=True))


def leave_one_out_directions(R: torch.Tensor) -> torch.Tensor:
    """Unit vectors s_i orthogonal to every column of R except the i-th.

    If Y = QR, removing column i of Y removes the direction Q s_i from range(Q).
    The s_i are the normalized columns of R^{-T}.
    """
    eye = torch.eye(R.shape[0], dtype=R.dtype, device=R.device)
    S = torch.linalg.solve_triangular(R.T, eye, upper=False)
    norms = torch.linalg.norm(S, dim=0, keepdim=True)
    if not torch.isfinite(norms).all():
        # R is exactly singular, or the solve overflowed. Clamping the singular
        # values gives finite directions that are orthogonal to working precision.
        U, sigma, Vh = torch.linalg.svd(R)
        top = sigma[0] if sigma[0] > 0 else torch.ones_like(sigma[0])
        S = U @ (Vh * (top / sigma.clamp(min=torch.finfo(R.dtype).eps * top))[:, None])
        norms = torch.linalg.norm(S, dim=0, keepdim=True)
    return S / norms


def residual_scale(n: int, W: torch.Tensor, dSW: torch.Tensor) -> torch.Tensor:
    """Rescale each held-out vector's residual to its expected squared length.

    W = Q^T Omega and dSW = diag(S^T W), so the denominator is the squared length
    of omega_i after projecting out the (k-1)-dimensional leave-one-out subspace.
    """
    k = W.shape[1]
    return (n - k + 1) / (n - (W * W).sum(dim=0) + dSW**2)


def summarize(samples: torch.Tensor) -> TraceEstimate:
    """Mean and standard error; the error is inf when one sample can't provide it."""
    k = samples.numel()
    stderr = (samples.std() / k**0.5).item() if k > 1 else float("inf")
    return TraceEstimate(samples.mean().item(), stderr)
