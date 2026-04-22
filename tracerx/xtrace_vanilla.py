import torch

def _generate_test_vectors(N: int, k: int, device: torch.device) -> torch.Tensor:
    omega = torch.randn(N, k, device=device)
    omega = omega / torch.linalg.norm(omega, dim=0, keepdim=True)
    return omega * (N ** 0.5)

def xtrace_torch(A: torch.Tensor, m: int) -> tuple[float, float]:
    N = A.shape[0]
    k = m // 2

    omega = _generate_test_vectors(N, k, device=A.device)
    Y = A @ omega
    Q, R = torch.linalg.qr(Y)
    Z = A @ Q
    W = Q.T @ omega
    H = Q.T @ Z
    T = Z.T @ omega

    I = torch.eye(k, dtype=A.dtype, device=A.device)
    S_raw = torch.linalg.solve_triangular(R.T, I, upper=False)
    S = S_raw / torch.linalg.norm(S_raw, dim=0, keepdim=True)

    col_norms_W_sq = (W * W).sum(dim=0)
    dSW = (S * W).sum(dim=0)
    col_norms_S = torch.linalg.norm(S, dim=0)
    scale = (N - k + 1) / (N - col_norms_W_sq + (dSW.abs() * col_norms_S) ** 2)

    HW = H @ W
    dSHS   = (S * (H @ S)).sum(dim=0)
    dTW    = (T * W).sum(dim=0)
    dWHW   = (W * HW).sum(dim=0)
    dSRmHW = (S * (R - HW)).sum(dim=0)
    dTmHRS = ((T - H.T @ W) * S).sum(dim=0)

    trH = torch.trace(H)
    estimates = (
        trH
        - dSHS
        + (
            dWHW
            - dTW
            + dTmHRS * dSW
            + dSW.abs() ** 2 * dSHS
            + dSW * dSRmHW
        ) * scale
    )

    trace_est = estimates.mean().item()
    err_est = (estimates.std() / (k ** 0.5)).item()
    return trace_est, err_est