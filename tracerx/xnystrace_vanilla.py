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
        "omega^T A omega is not positive definite; XNysTrace needs a symmetric "
        "positive semidefinite A (use xtrace_torch otherwise)"
    )


def _xnystrace_samples(matvec: Matvec, omega: torch.Tensor) -> torch.Tensor:
    """One trace estimate per test vector, each built from the other m - 1."""
    n, m = omega.shape
    Y = matvec(omega)
    if not Y.any():
        return torch.zeros(m, dtype=omega.dtype, device=omega.device)

    # Nystrom approximation of A + nu I, as (Q B)(Q B)^T.
    Y, L, nu = _shifted_cholesky(Y, omega)
    Q, R = torch.linalg.qr(Y)
    B = torch.linalg.solve_triangular(L.T, R, upper=True, left=False)

    # Leaving out column i subtracts (Q s_i)(Q s_i)^T from that approximation.
    eye = torch.eye(m, dtype=omega.dtype, device=omega.device)
    L_inv = torch.linalg.solve_triangular(L, eye, upper=False)
    S = (B @ L_inv) / torch.linalg.norm(L_inv, dim=0, keepdim=True)
    dSW = (S * (Q.T @ omega)).sum(dim=0)

    Q_omega, R_omega = torch.linalg.qr(omega)
    W_omega = Q_omega.T @ omega
    dSW_omega = (leave_one_out_directions(R_omega) * W_omega).sum(dim=0)
    scale = residual_scale(n, W_omega, dSW_omega)

    return (B * B).sum() - (S * S).sum(dim=0) + dSW**2 * scale - nu * n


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
