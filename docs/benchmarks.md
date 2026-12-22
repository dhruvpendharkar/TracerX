# Benchmarks

Unless marked otherwise, these were measured in December 2026 on one NVIDIA RTX 6000 Ada
(48 GB) with PyTorch 2.14, CUDA 12.6, Triton 3.8 and KeOps 2.3. The GPU ran nothing else, but
other GPUs in the machine were busy. Points are Gaussian, scaled by `1/sqrt(d)`, and everything
is float32. Times are medians after a warm-up run, so they leave out compilation. Repeated runs
of the same product differed by up to about 10%.

To reproduce them:

```bash
pip install -e ".[bench]"
python benchmarks/profile_gpu.py trace    # full trace estimates
python benchmarks/profile_gpu.py million  # one full estimate at n = 1,000,000
python benchmarks/profile_gpu.py rbf      # RBF products on their own
python benchmarks/profile_gpu.py stages   # where estimator time goes
python benchmarks/profile_gpu.py qr       # QR methods
```

## Full trace estimates

Seconds for a complete estimate, split into time spent multiplying by K and everything else. All
rows use the same estimator code; only the product changes. `m` is the number of random vectors.
XNysTrace applies the matrix to all of them at once, and XTrace to half of them, twice.

| Estimate | n | d | m | Product | Total | In products | Everything else | Peak memory |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| tr(K), XNysTrace | 200,000 | 10 | 100 | TracerX | 0.40 | 0.39 | 0.007 | 0.4 GB |
| | | | | KeOps | 0.51 | 0.50 | 0.004 | 0.4 GB |
| | | | | PyTorch | 2.44 | 2.44 | 0.005 | 19.8 GB |
| tr(K), XNysTrace | 200,000 | 10 | 200 | TracerX | 0.83 | 0.82 | 0.011 | 0.7 GB |
| | | | | KeOps | 1.87 | 1.86 | 0.010 | 0.7 GB |
| | | | | PyTorch | 2.58 | 2.57 | 0.011 | 20.0 GB |
| tr(K), XNysTrace | 200,000 | 3 | 200 | TracerX | 0.75 | 0.74 | 0.012 | 0.7 GB |
| | | | | KeOps | 1.82 | 1.81 | 0.010 | 0.7 GB |
| | | | | PyTorch | 2.59 | 2.58 | 0.011 | 20.0 GB |
| tr(K), XNysTrace | 200,000 | 50 | 200 | TracerX | 1.15 | 1.14 | 0.011 | 0.8 GB |
| | | | | KeOps | 2.16 | 2.15 | 0.014 | 0.8 GB |
| | | | | PyTorch | 2.60 | 2.59 | 0.011 | 20.0 GB |
| tr(K), XTrace | 200,000 | 10 | 200 | TracerX | 0.91 | 0.89 | 0.019 | 0.5 GB |
| | | | | KeOps | 1.06 | 1.04 | 0.019 | 0.4 GB |
| | | | | PyTorch | 4.90 | 4.88 | 0.018 | 20.0 GB |
| tr(K²), XNysTrace | 200,000 | 10 | 200 | TracerX | 1.78 | 1.77 | 0.012 | 0.8 GB |
| | | | | KeOps | 3.91 | 3.90 | 0.014 | 0.7 GB |
| | | | | PyTorch | 5.19 | 5.18 | 0.011 | 20.2 GB |
| tr(K), XNysTrace | 1,000,000 | 10 | 200 | TracerX | 30.18 | 30.10 | 0.074 | 3.4 GB |
| | | | | KeOps | 56.17 | 56.10 | 0.070 | 3.4 GB |
| | | | | PyTorch | 65.26 | 65.19 | 0.074 | 27.4 GB |

The n = 1,000,000 rows are single timed runs. "PyTorch" forms K in blocks of up to 8,192 rows.
Smaller blocks would use less memory.

These traces have known answers, so the estimates can be checked. tr(K) is exactly n. tr(K²) is
the sum of the squared entries of K, which one extra product gives. TracerX's estimates:

| Trace | n | d | m | Estimator | Estimate | Exact |
|---|---:|---:|---:|---|---:|---:|
| tr(K) | 200,000 | 10 | 200 | XNysTrace | 199,975 ± 99 | 200,000 |
| tr(K) | 200,000 | 10 | 200 | XTrace | 199,938 ± 117 | 200,000 |
| tr(K) | 1,000,000 | 10 | 200 | XNysTrace | 999,404 ± 459 | 1,000,000 |
| tr(K²) | 200,000 | 10 | 200 | XNysTrace | 7,450,566,656 ± 41,649 | 7,450,511,019 |

`stderr` is a guide to the size of the error, not a bound.

## RBF products on their own

This is the step that dominates the estimates above, timed by itself over a range of widths.
Milliseconds for one `K @ V`, where K is n x n over d-dimensional points and V has k columns.
"Chunked" is a PyTorch implementation that forms 8,192 rows of K at a time.

| n | d | k | Triton | KeOps | Chunked | Speedup over KeOps |
|---:|---:|---:|---:|---:|---:|---:|
| 50,000 | 3 | 100 | 19.0 | 53.1 | 153.5 | 2.8x |
| 50,000 | 10 | 100 | 25.9 | 38.1 | 153.4 | 1.5x |
| 50,000 | 50 | 100 | 28.7 | 132.5 | 153.8 | 4.6x |
| 200,000 | 10 | 1 | 103.5 | 60.1 | 2,317.0 | 0.58x |
| 200,000 | 10 | 16 | 117.9 | 125.1 | 2,348.8 | 1.1x |
| 200,000 | 10 | 50 | 251.4 | 233.0 | 2,356.6 | 0.93x |
| 200,000 | 10 | 100 | 455.6 | 519.5 | 2,456.5 | 1.1x |
| 200,000 | 10 | 200 | 900.3 | 1,941.0 | 2,589.6 | 2.2x |

Relative errors against float64 were about 6e-7 for Triton and 4e-7 to 8e-7 for KeOps, except
for a single vector, where they were 3e-6 and 2e-6. For chunked PyTorch they were 6e-7 to 3e-6.

KeOps supports many more kernels, automatic differentiation and other features. This compares
one operation only. [xgemm](https://arxiv.org/abs/2612.00062) also computes Gaussian products
without storing the matrix, but we haven't tested it; its package page lists neither GPU used
here.

### RTX A6000

These were measured with an earlier version of the kernel, before blocks were padded to a
multiple of 16 columns. All rows use d = 10 and n = 200,000.

| k | Triton (earlier version) | KeOps | Speedup over KeOps |
|---:|---:|---:|---:|
| 1 | 440.4 | 105.2 | 0.24x |
| 16 | 215.3 | 242.4 | 1.1x |
| 50 | 410.7 | 448.7 | 1.1x |
| 100 | 821.7 | 1,202.4 | 1.5x |
| 200 | 1,860.5 | 4,283.4 | 2.3x |

## Where estimator time goes

Share of time with m = 100. XNysTrace has no QR here; its Cholesky factorizations and triangular
solves are under "Rest".

| Matrix | n | Estimator | Products | QR | Rest |
|---|---:|---|---:|---:|---:|
| Dense, in memory | 50,000 | XTrace | 87% | 11% | 2% |
| Dense, in memory | 50,000 | XNysTrace | 93% | 0% | 7% |
| RBF, Triton | 100,000 | XTrace | 95% | 4% | 1% |
| RBF, Triton | 100,000 | XNysTrace | 97% | 0% | 3% |
| 3D Laplacian, sparse | 4,096,000 | XTrace | 11% | 85% | 3% |
| 3D Laplacian, sparse | 4,096,000 | XNysTrace | 7% | 0% | 93% |

## QR methods

CholeskyQR2 is a popular fast alternative to `torch.linalg.qr` for tall matrices. XTrace
doesn't use it, because it breaks down in float32 on ill-conditioned blocks. Those are what you
get when the spectrum decays quickly, which is where these estimators do best.

| Rows | Columns | Condition number | `torch.linalg.qr` | CholeskyQR2 |
|---:|---:|---:|---:|---:|
| 1,000,000 | 50 | 10 | 55 ms | 9 ms |
| 1,000,000 | 50 | 1,000,000 | 53 ms | failed |
| 1,000,000 | 200 | 10 | 184 ms | 58 ms |
| 1,000,000 | 200 | 1,000,000 | 185 ms | failed |
