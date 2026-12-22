"""RBF kernel matrices applied to blocks of vectors without being stored."""

from importlib.util import find_spec
from typing import Optional, Union

import torch


def rbf_matmul_torch(
    X: torch.Tensor, V: torch.Tensor, chunk: Optional[int] = None
) -> torch.Tensor:
    """exp(-|x_i - x_j|^2 / 2) @ V in plain PyTorch, forming ``chunk`` rows at a time."""
    n = X.shape[0]
    chunk = chunk or max(1, 2**28 // n)
    sq = (X * X).sum(dim=1)
    out = torch.empty_like(V)
    for i in range(0, n, chunk):
        rows = slice(i, i + chunk)
        D = torch.addmm(sq[rows, None] + sq, X[rows], X.T, alpha=-2).clamp_(min=0)
        torch.mm(D.mul_(-0.5).exp_(), V, out=out[rows])
    return out


class RBFOperator:
    """K = outputscale * exp(-|x_i - x_j|^2 / (2 lengthscale^2)) + noise * I.

    Supports ``K @ V`` for V of shape (n,) or (n, k), so it can be passed directly to
    the trace estimators. Memory use is O(n (d + k)); K is recomputed on every product.

    ``X`` is (n, d) and ``lengthscale`` is a number or a (d,) tensor. ``backend`` is
    "triton" (CUDA and float32 only) or "torch"; by default Triton is used where it can be.
    """

    def __init__(
        self,
        X: torch.Tensor,
        lengthscale: Union[float, torch.Tensor] = 1.0,
        outputscale: float = 1.0,
        noise: float = 0.0,
        backend: Optional[str] = None,
    ):
        if X.ndim != 2:
            raise ValueError(f"X must have shape (n, d), got {tuple(X.shape)}")
        if X.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"only float32 and float64 are supported, got {X.dtype}")
        can_use_triton = X.is_cuda and X.dtype == torch.float32 and find_spec("triton")
        if backend is None:
            backend = "triton" if can_use_triton else "torch"
        elif backend not in ("triton", "torch"):
            raise ValueError(f"backend must be 'triton' or 'torch', got {backend!r}")
        elif backend == "triton" and not can_use_triton:
            raise ValueError("the triton backend needs triton and a float32 X on a CUDA device")

        self.shape = (X.shape[0], X.shape[0])
        self.dtype, self.device = X.dtype, X.device
        self.outputscale, self.noise, self.backend = outputscale, noise, backend
        # K depends only on differences. Centering keeps |x|^2 small, which limits
        # cancellation in |x|^2 + |y|^2 - 2 x.y.
        self.X = (X - X.mean(dim=0)) / lengthscale

    def __matmul__(self, V: torch.Tensor) -> torch.Tensor:
        if V.ndim == 1:
            return (self @ V[:, None])[:, 0]
        if V.ndim != 2 or V.shape[0] != self.shape[0]:
            raise ValueError(f"can't multiply {self.shape} by {tuple(V.shape)}")
        if V.dtype != self.dtype or V.device != self.device:
            raise ValueError(
                f"V is {V.dtype} on {V.device}, but X is {self.dtype} on {self.device}"
            )
        if self.backend == "triton":
            from tracerx.kernels.rbf_triton import rbf_matmul_triton as matmul
        else:
            matmul = rbf_matmul_torch
        out = matmul(self.X, V).mul_(self.outputscale)
        return out.add_(V, alpha=self.noise) if self.noise else out
