import __main__

import torch

def generate_trace_matrix(N, k, device=None):
    omega = torch.rand(N, k, device=device)
    omega_norm = omega / torch.norm(omega, dim=0, keepdim=True)
    return omega_norm * (N ** 0.5)

def main(**kwargs):
    if kwargs:
        A = kwargs.get("A")
        m = kwargs.get("m")
        N = kwargs.get("N")
        k = m//2
        print(f"Running vanilla xtrace with NxN matrix and m = {m}")
        #step 1
        omega = generate_trace_matrix(N, k, device=A.device)
        #step 2
        Y = A @ omega
        #step 3
        Q, R = torch.linalg.qr(Y)
        #step 4
        Z = A @ Q
        W = Q.T @ omega
        H = Q.T @ Z
        T = Z.T @ omega
        #step 5
        I = torch.eye(m//2, dtype=A.dtype, device=A.device)
        S_raw = torch.linalg.solve_triangular(R.T, I, upper=False)
        S = S_raw / torch.linalg.norm(S_raw, dim=0, keepdim=True)
        #step 6
        col_norms_W_sq = (W * W).sum(dim=0)                  
        dSW = (S * W).sum(dim=0)                               
        col_norms_S = torch.linalg.norm(S, dim=0)           
        scale = (N - k + 1) / (N - col_norms_W_sq + (dSW.abs() * col_norms_S) ** 2)
        #step 7
        HW = H @ W
        dSHS  = (S * (H @ S)).sum(dim=0)      
        dTW   = (T * W).sum(dim=0)         
        dWHW  = (W * HW).sum(dim=0)           
        dSRmHW  = (S * (R - HW)).sum(dim=0)  
        dTmHRS  = ((T - H.T @ W) * S).sum(dim=0)
        #step 8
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
        #step 9/10
        trace_est = estimates.mean().item()
        err_est = (estimates.std() / (k ** 0.5)).item()
        return trace_est, err_est

if __name__ == "__main__":
    N = 5000
    m = 20
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    A = torch.rand(N, N, device=device)
    trace_est, err_est = main(A=A, m=m, N=N)
    print(f"Trace estimate: {trace_est:.4f}, Error estimate: {err_est:.4f}")