"""Triton kernel for exp(-|x_i - x_j|^2 / 2) @ V.

Each program owns ROWS rows and COLS columns of the output. It sweeps over all n points
in tiles, computing a ROWS x TILE piece of K in registers and multiplying it by the
matching rows of V straight away, so K never reaches GPU memory.

The constants below were tuned on an RTX A6000. Nearby choices can be 10x slower, so
re-measure (benchmarks/profile_gpu.py rbf) before changing them.
"""

import torch
import triton
import triton.language as tl

ROWS, TILE = 64, 32
MAX_COLS = 128
# V is padded to a multiple of this many columns. Triton generates faster code when the
# row stride is a multiple of 16, which outweighs the extra work.
COL_MULTIPLE = 16
TILES_PER_SUM = 32
# Up to this dimension, sum squared differences directly. It is the more accurate
# option, but too slow beyond here (2.8x slower than dot products at d = 14).
MAX_DIFFERENCE_DIM = 10


@triton.jit
def _rbf_kernel(
    x_ptr,  # (d, n): one contiguous row per coordinate
    sq_ptr,  # (n,): |x_i|^2, read only when DIFFERENCES is false
    v_ptr,  # (n, k)
    out_ptr,  # (n, k)
    n,
    k,
    D: tl.constexpr,
    D_PADDED: tl.constexpr,
    DIFFERENCES: tl.constexpr,
    ROWS: tl.constexpr,
    TILE: tl.constexpr,
    COLS: tl.constexpr,
    TILES_PER_SUM: tl.constexpr,
):
    i = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.program_id(1) * COLS + tl.arange(0, COLS)
    i_mask, c_mask = i < n, c < k

    if not DIFFERENCES:
        dims = tl.arange(0, D_PADDED)
        xi = tl.load(
            x_ptr + dims[None, :] * n + i[:, None],
            mask=i_mask[:, None] & (dims[None, :] < D),
            other=0.0,
        )
        sq_i = tl.load(sq_ptr + i, mask=i_mask, other=0.0)

    # Two-level summation: adding n terms in one chain would lose accuracy as n grows.
    total = tl.zeros((ROWS, COLS), dtype=tl.float32)
    for start in range(0, n, TILE * TILES_PER_SUM):
        partial = tl.zeros((ROWS, COLS), dtype=tl.float32)
        for j0 in range(start, min(start + TILE * TILES_PER_SUM, n), TILE):
            j = j0 + tl.arange(0, TILE)
            j_mask = j < n
            if DIFFERENCES:
                dist = tl.zeros((ROWS, TILE), dtype=tl.float32)
                for dim in tl.static_range(D):
                    a = tl.load(x_ptr + dim * n + i, mask=i_mask, other=0.0)
                    b = tl.load(x_ptr + dim * n + j, mask=j_mask, other=0.0)
                    diff = a[:, None] - b[None, :]
                    dist += diff * diff
            else:
                xj = tl.load(
                    x_ptr + dims[:, None] * n + j[None, :],
                    mask=j_mask[None, :] & (dims[:, None] < D),
                    other=0.0,
                )
                sq_j = tl.load(sq_ptr + j, mask=j_mask, other=0.0)
                cross = tl.dot(xi, xj, input_precision="ieee")
                dist = tl.maximum(sq_i[:, None] + sq_j[None, :] - 2.0 * cross, 0.0)
            v = tl.load(
                v_ptr + j[:, None] * k + c[None, :],
                mask=j_mask[:, None] & c_mask[None, :],
                other=0.0,
            )
            # Triton's default here is TF32, which leaves errors near 1e-3.
            partial += tl.dot(tl.exp(-0.5 * dist), v, input_precision="ieee")
        total += partial

    tl.store(
        out_ptr + i[:, None] * k + c[None, :], total, mask=i_mask[:, None] & c_mask[None, :]
    )


def rbf_matmul_triton(X: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """exp(-|x_i - x_j|^2 / 2) @ V for float32 CUDA tensors X (n, d) and V (n, k)."""
    (n, d), k = X.shape, V.shape[1]
    padding = -k % COL_MULTIPLE
    if padding:
        V = torch.nn.functional.pad(V, (0, padding))
        return rbf_matmul_triton(X, V)[:, :k].contiguous()
    if n * max(k, triton.next_power_of_2(d)) >= 2**31:
        raise ValueError(f"n={n}, d={d}, k={k} overflows the kernel's 32-bit offsets")
    cols = min(triton.next_power_of_2(k), MAX_COLS)
    out = torch.empty((n, k), dtype=V.dtype, device=V.device)
    grid = (triton.cdiv(n, ROWS), triton.cdiv(k, cols))
    _rbf_kernel[grid](
        X.T.contiguous(),
        (X * X).sum(dim=1),
        V.contiguous(),
        out,
        n,
        k,
        D=d,
        D_PADDED=max(triton.next_power_of_2(d), 16),
        DIFFERENCES=d <= MAX_DIFFERENCE_DIM,
        ROWS=ROWS,
        TILE=TILE,
        COLS=cols,
        TILES_PER_SUM=TILES_PER_SUM,
        num_warps=4,
        num_stages=2,
    )
    return out
