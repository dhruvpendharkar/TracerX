"""XTrace in plain PyTorch (Epperly, Tropp & Webber, arXiv:2301.07825)."""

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


def _xtrace_samples(matvec: Matvec, omega: torch.Tensor) -> torch.Tensor:
    """One trace estimate per test vector, each built from the other k - 1."""
    Y = matvec(omega)
    Q, R = torch.linalg.qr(Y)
    Z = matvec(Q)

    W = Q.T @ omega
    H = Q.T @ Z
    T = Z.T @ omega
    HW = H @ W
    S = leave_one_out_directions(R)

    dSW = (S * W).sum(dim=0)
    dSHS = (S * (H @ S)).sum(dim=0)
    dTW = (T * W).sum(dim=0)
    dWHW = (W * HW).sum(dim=0)
    dSRmHW = (S * (R - HW)).sum(dim=0)
    dTmHRS = ((T - H.T @ W) * S).sum(dim=0)

    residual = dWHW - dTW + dTmHRS * dSW + dSW**2 * dSHS + dSW * dSRmHW
    return torch.trace(H) - dSHS + residual * residual_scale(omega.shape[0], W, dSW)


@torch.no_grad()
def xtrace_torch(
    A: Operator,
    m: int,
    *,
    n: Optional[int] = None,
    dtype: Optional[torch.dtype] = None,
    device: Optional[Union[torch.device, str]] = None,
    generator: Optional[torch.Generator] = None,
) -> TraceEstimate:
    """Estimate tr(A) for any real square A using at most ``m`` products with A.

    ``A`` is a square matrix (dense or sparse), an object with ``.shape`` and
    ``@``, or a function mapping an (n, k) block V to A @ V. A function also needs
    ``n``, plus ``dtype`` and ``device`` if they aren't the default dtype and CPU.

    The products come in two blocks of ``m // 2``. Returns ``(estimate, stderr)``;
    ``stderr`` is inf for m < 4, where there is only one sample.
    """
    matvec, n, dtype, device = as_matvec(A, n, dtype, device)
    k = m // 2
    if not 1 <= k <= n:
        raise ValueError(f"m must be between 2 and 2n = {2 * n}, got {m}")
    return summarize(_xtrace_samples(matvec, sphere_vectors(n, k, dtype, device, generator)))
