# TracerX

Fast stochastic trace estimation in PyTorch for matrices that are too large to store.

TracerX estimates tr(A) when you can only multiply by A: matrix functions, inverses, or
kernel matrices with a million rows. It combines two parts:

- **Estimators.** [XTrace and XNysTrace](https://arxiv.org/abs/2301.07825) (Epperly, Tropp &
  Webber), which get more accuracy from each matrix-vector product than plain Hutchinson
  estimation when the spectrum decays. Both report an error estimate.
- **A Triton GPU kernel** that multiplies an RBF kernel matrix by a block of vectors without
  ever storing the matrix.

On blocks of 100 or more vectors, the kernel was 1.5-4.6x faster than KeOps in our RTX A6000
benchmarks, with similar accuracy. On the same GPU, XNysTrace estimates the trace of a
1,000,000 x 1,000,000 RBF matrix in 22 seconds with 2.1 GB of GPU memory. Stored in float32,
that matrix would take 4 TB.

> **Status:** early release (0.1). The estimators work with any operator. The Triton kernel
> covers RBF matrices in float32 on one NVIDIA GPU, and has only been tuned on an RTX A6000.

## Performance

One product `K @ V` with an RBF matrix, n = 200,000 points in 10 dimensions, RTX A6000:

| Vectors in V | TracerX (Triton) | KeOps 2.3 | Chunked PyTorch |
|---:|---:|---:|---:|
| 1 | 440 ms | **105 ms** | 2,794 ms |
| 16 | **215 ms** | 242 ms | 2,823 ms |
| 50 | **411 ms** | 449 ms | 2,859 ms |
| 100 | **822 ms** | 1,202 ms | 3,050 ms |
| 200 | **1,861 ms** | 4,283 ms | 3,333 ms |

A full XNysTrace estimate with 200 vectors takes 2.0 s, against 4.4 s with KeOps. Relative
errors are below 1e-6, level with KeOps. **For fewer than about 16 vectors at a time, use
[KeOps](https://github.com/getkeops/keops).** Block widths that are multiples of 16 run
fastest. We haven't compared against every alternative, notably xgemm (listed
[below](#related-projects)). See [benchmarks](docs/benchmarks.md) for other
sizes, the method and how to reproduce these numbers.

## Install

```bash
git clone https://github.com/dhruvpendharkar/TracerX.git
cd TracerX
pip install -e .
```

You need Python 3.10+ and PyTorch 2.0+. The estimators run on CPU or GPU. The Triton kernel
also needs an NVIDIA GPU and the `triton` package, which PyTorch's Linux CUDA builds include.

## Quick start

Estimate the trace of an inverse without forming it:

```python
import torch
from tracerx import xnystrace_torch

X = torch.randn(1000, 1000)
L = torch.linalg.cholesky(X @ X.T + 1000 * torch.eye(1000))

# Any function mapping an (n, k) block V to A @ V will do.
estimate, stderr = xnystrace_torch(lambda V: torch.cholesky_solve(V, L), m=100, n=1000)
print(f"{estimate:.4f} +/- {stderr:.4f}")
```

Estimate tr(K²) for a kernel matrix with 100,000 rows, on the GPU:

```python
import torch
from tracerx import RBFOperator, xnystrace_torch

points = torch.randn(100_000, 10, device="cuda")
K = RBFOperator(points, lengthscale=2.0, noise=0.1)
estimate, stderr = xnystrace_torch(lambda V: K @ (K @ V), m=100, n=100_000, device="cuda")
```

## Which estimator?

| | `xnystrace_torch` | `xtrace_torch` |
|---|---|---|
| Matrix | symmetric positive semidefinite | any real square matrix |
| Products with A | one block of `m` vectors | two blocks of `m // 2` |
| Choose it when | it applies; it's usually more accurate for the same `m` | A is nonsymmetric or indefinite |

You may not need either one. If you can read the diagonal of A, `torch.trace(A)` is exact and
cheaper. If the eigenvalues of A are all similar, Hutchinson's estimator does just as well.

## Documentation

- [Usage guide](docs/usage.md): operators, precision, error estimates and the full API
- [Design](docs/design.md): how the kernel works and why it's built this way
- [Benchmarks](docs/benchmarks.md): results, method and where estimator time goes
- [Contributing](CONTRIBUTING.md): development setup and ideas for contributions

## Roadmap

1. Automatic padding to the fastest block widths, and a Cholesky-based XNysTrace. In a
   prototype, that was 5.5x faster on a sparse matrix.
2. Matérn kernels and rectangular products `K(X, Y) @ V`
3. Block conjugate gradients and derivative products, for Gaussian process training
   (`tr(K⁻¹ ∂K/∂θ)`)
4. Tuning for other GPUs, and a comparison with xgemm on hardware it supports

## Related projects

- [XTrace](https://github.com/eepperly/XTrace): the authors' reference MATLAB code
- [torch_linops](https://github.com/cvxgrp/torch_linops): XTrace and XNysTrace in PyTorch.
  Given the same matrix product, its estimators ran as fast as TracerX's.
- [curvlinops](https://github.com/f-dangel/curvlinops) and
  [skerch](https://github.com/andres-fr/skerch): PyTorch libraries with related estimators
- [traceax](https://github.com/mancusolab/traceax) and
  [matfree](https://github.com/pnkraemer/matfree): XTrace and XNysTrace in JAX
- [KeOps](https://github.com/getkeops/keops): on-the-fly products for many kernels, with
  automatic differentiation
- [xgemm](https://arxiv.org/abs/2612.00062): on-the-fly Gaussian kernel products in CUDA for
  JAX, with bandwidth derivatives. Its package page lists A100 and RTX PRO 6000 support.

## Citation

If you use the estimators, please cite the paper that introduced them:

```bibtex
@article{epperly2024xtrace,
  title   = {{XTrace}: Making the Most of Every Sample in Stochastic Trace Estimation},
  author  = {Epperly, Ethan N. and Tropp, Joel A. and Webber, Robert J.},
  journal = {SIAM Journal on Matrix Analysis and Applications},
  volume  = {45},
  number  = {1},
  pages   = {1--23},
  year    = {2024}
}
```

## License

[MIT](LICENSE)
