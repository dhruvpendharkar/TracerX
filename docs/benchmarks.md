# Benchmarks

Measured in December 2026 on one NVIDIA RTX A6000 (48 GB) with PyTorch 2.14, CUDA 12.6,
Triton 3.8 and KeOps 2.3. The GPU was idle at the start of each run, on a shared machine.
Points are Gaussian, scaled by `1/sqrt(d)`, and everything is float32. Times are medians after
a warm-up run, so they leave out compilation.

**These results predate two changes:** padding blocks to a multiple of 16 columns, and the
Cholesky-based XNysTrace. Expect different times for block widths such as 1, 50, 100 and 200,
and for every XNysTrace row. In a prototype with 96 vectors, the Cholesky version cut XNysTrace
from 310 to 56 ms on a sparse matrix (n = 1,000,000) and from 741 to 688 ms on an RBF matrix
(n = 200,000).

To reproduce them:

```bash
pip install -e ".[bench]"
python benchmarks/profile_gpu.py rbf      # RBF products
python benchmarks/profile_gpu.py trace    # full trace estimates
python benchmarks/profile_gpu.py stages   # where estimator time goes
python benchmarks/profile_gpu.py qr       # QR methods
```

## RBF products

Milliseconds for one `K @ V`, where K is n x n over d-dimensional points and V has k columns.
"Chunked" is a PyTorch implementation that forms 8,192 rows of K at a time.

| n | d | k | Triton | KeOps | Chunked | Speedup over KeOps |
|---:|---:|---:|---:|---:|---:|---:|
| 50,000 | 3 | 100 | 36.0 | 127.2 | 190.5 | 3.5x |
| 50,000 | 10 | 100 | 51.2 | 80.5 | 190.6 | 1.6x |
| 50,000 | 50 | 100 | 54.7 | 253.0 | 192.2 | 4.6x |
| 200,000 | 10 | 1 | 440.4 | 105.2 | 2,794.3 | 0.24x |
| 200,000 | 10 | 16 | 215.3 | 242.4 | 2,823.4 | 1.1x |
| 200,000 | 10 | 50 | 410.7 | 448.7 | 2,859.1 | 1.1x |
| 200,000 | 10 | 100 | 821.7 | 1,202.4 | 3,049.7 | 1.5x |
| 200,000 | 10 | 200 | 1,860.5 | 4,283.4 | 3,333.1 | 2.3x |

Relative errors against float64 were 5e-7 to 7e-7 for Triton, 4e-7 to 8e-7 for KeOps and 7e-7
to 3e-6 for chunked PyTorch.

KeOps supports many more kernels, automatic differentiation and other features. This compares
one operation only. [xgemm](https://arxiv.org/abs/2612.00062) also computes Gaussian products
without storing the matrix, but we haven't tested it; its package page doesn't list the A6000.

## Full trace estimates

Seconds to estimate tr(K) for an RBF matrix in 10 dimensions. The exact answer is n, which
makes the estimates easy to check.

| n | m | Estimator | Triton | KeOps | Estimate (Triton) | Peak memory |
|---:|---:|---|---:|---:|---:|---:|
| 200,000 | 200 | XTrace | 1.67 | 2.41 | 200,034 ± 124 | 0.4 GB |
| 200,000 | 200 | XNysTrace | 2.01 | 4.40 | 199,981 ± 91 | 0.8 GB |
| 1,000,000 | 100 | XTrace | 20.5 | not run | 1,003,660 ± 2,660 | 1.1 GB |
| 1,000,000 | 100 | XNysTrace | 21.9 | not run | 999,303 ± 1,641 | 2.1 GB |

The n = 1,000,000 rows are single timed runs.

## Where estimator time goes

Share of time with m = 100. Shares were stable between runs, but absolute times varied by up to
about 2x, so only shares are shown.

| Matrix | n | Estimator | Products | QR | Rest |
|---|---:|---|---:|---:|---:|
| Dense, in memory | 50,000 | XTrace | 87% | 9% | 4% |
| Dense, in memory | 50,000 | XNysTrace | 63% | 31% | 6% |
| RBF, Triton | 100,000 | XTrace | 95% | 4% | 1% |
| RBF, Triton | 100,000 | XNysTrace | 87% | 12% | 1% |
| 3D Laplacian, sparse | 4,096,000 | XTrace | 17% | 79% | 4% |
| 3D Laplacian, sparse | 4,096,000 | XNysTrace | 2% | 95% | 4% |

## QR methods

CholeskyQR2 is a popular fast alternative to `torch.linalg.qr` for tall matrices. TracerX
doesn't use it, because it breaks down in float32 on ill-conditioned blocks. Those are what you
get when the spectrum decays quickly, which is where these estimators do best.

| Rows | Columns | Condition number | `torch.linalg.qr` | CholeskyQR2 |
|---:|---:|---:|---:|---:|
| 1,000,000 | 50 | 10 | 110 ms | 32 ms |
| 1,000,000 | 50 | 1,000,000 | 173 ms | failed |
| 1,000,000 | 200 | 10 | 540 ms | 193 ms |
| 1,000,000 | 200 | 1,000,000 | 657 ms | failed |
