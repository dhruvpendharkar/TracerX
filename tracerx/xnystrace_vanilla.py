"""XNysTrace in plain PyTorch (Epperly, Tropp & Webber, arXiv:2301.07825)."""

from typing import Optional, Union

import torch

from tracerx._common import (
    Matvec,
    Operator,
    TraceEstimate,
    as_matvec,
    leave_one_out_directions,
    residual_scale,
    sphere_vectors,
    summarize,
)


def _shifted_cholesky(
    Y: torch.Tensor, omega: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Factor omega^T (A + nu I) omega = L L^T, with nu at rounding-error level."""
    n = Y.shape[0]
    nu = torch.finfo(Y.dtype).eps * torch.linalg.norm(Y).item() / n**0.5
    for _ in range(3):
        Y_nu = Y + nu * omega
        H = omega.T @ Y_nu
        L, info = torch.linalg.cholesky_ex((H + H.T) / 2)
        if info.item() == 0:
            return Y_nu, L, nu
        nu *= 10
    raise ValueError(
        "omega^T A omega is not positive definite. XNysTrace needs a symmetric "
        "positive semidefinite A (use xtrace_torch otherwise). If A is one, m may "
        "be too close to n; try a smaller m"
    )


def _held_out_scale(omega: torch.Tensor) -> torch.Tensor:
    """Resphering factors: (n - m + 1) / |omega_i projected off the other columns|^2."""
    n, m = omega.shape
    if 4 * m > n:
        # The columns are too close to dependent to square their condition number.
        Q, R = torch.linalg.qr(omega)
        W = Q.T @ omega
        return residual_scale(n, W, (leave_one_out_directions(R) * W).sum(dim=0))
    # Those squared lengths are the reciprocals of diag((omega^T omega)^{-1}).
    eye = torch.eye(m, dtype=omega.dtype, device=omega.device)
    L = torch.linalg.cholesky(omega.T @ omega)
    L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
    return (n - m + 1) * (L_inv * L_inv).sum(dim=0)


def _xnystrace_samples(matvec: Matvec, omega: torch.Tensor) -> torch.Tensor:
    """One trace estimate per test vector, each built from the other m - 1.

    Uses the Cholesky form from Epperly's thesis (arXiv:2512.15929, section 14.6),
    which avoids the QR factorizations of the original paper's implementation.
    """
    n, m = omega.shape
    Y = matvec(omega)
    if not Y.any():
        return torch.zeros(m, dtype=omega.dtype, device=omega.device)

    # Nystrom approximation of A + nu I, as F F^T.
    Y, L, nu = _shifted_cholesky(Y, omega)
    F = torch.linalg.solve_triangular(L.T, Y, upper=True, left=False)
    del Y

    # Leaving out column i subtracts z_i z_i^T from that approximation.
    eye = torch.eye(m, dtype=omega.dtype, device=omega.device)
    L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
    Z = (F @ L_inv) / torch.linalg.norm(L_inv, dim=0, keepdim=True)

    held_out = (Z * omega).sum(dim=0) ** 2 * _held_out_scale(omega)
    return (F * F).sum() - (Z * Z).sum(dim=0) + held_out - nu * n


@torch.no_grad()
def xnystrace_torch(
    A: Operator,
    m: int,
    *,
    n: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
    device: Optional[Union[torch.device, str]] = None,
    generator: Optional[torch.Generator] = None,
) -> TraceEstimate:
    """Estimate tr(A) for symmetric positive semidefinite A using ``m`` products.

    Takes the same arguments as :func:`tracerx.xtrace_torch`, but applies A once,
    to a single block of ``m`` vectors. Symmetry is assumed, not checked. A
    ValueError is raised if A is found not to be positive semidefinite.

    Returns ``(estimate, stderr)``; ``stderr`` is inf for m = 1.
    """
    matvec, n, dtype, device = as_matvec(A, n, dtype, device)
    if not 1 <= m <= n:
        raise ValueError(f"m must be between 1 and n = {n}, got {m}")
    return summarize(_xnystrace_samples(matvec, sphere_vectors(n, m, dtype, device, generator)))
