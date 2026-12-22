# TracerX

**Estimate the trace of a kernel matrix that is too large to store, on one GPU.**

TracerX estimated the trace of a 1,000,000 x 1,000,000 kernel matrix in 30 seconds, using 3.4 GB
of GPU memory. Storing that matrix would take 4 TB. The same estimate took 56 seconds with KeOps
and 65 seconds with plain PyTorch.

## Stochastic Trace Estimation and Motivation

Randomized Numerical Linear Algebra (RandNLA) is a powerful tool for dealing with large scale computations involving matrices. TracerX deals with a class of problems involving stochastic trace estimation, aiming to provide accurate trace estimates for very large matrices. We provide examples of use cases below:

Take $n$ data points $x_1, \dots, x_n \in \mathbb{R}^d$. Their **kernel matrix** $K$ holds the
similarity of every pair of points. TracerX supports the widely used RBF (Gaussian) kernel:

$$K_{ij} = \exp\left(-\frac{\lVert x_i - x_j \rVert^2}{2\ell^2}\right)$$

Many methods need the **trace** of a matrix $A$ built from $K$, which is the sum of its diagonal:

$$\mathrm{tr}(A) = \sum_{i=1}^{n} A_{ii}, \qquad \text{for example } A = K^2 \text{ or } A = K^{-1}\,\frac{\partial K}{\partial \ell}$$

The second example appears in the gradient used to train Gaussian processes. In cases like these,
you can't read off the diagonal of $A$, and with a million points you can't even store $K$. What
you can do is multiply $A$ by some vectors.

**Stochastic trace estimation** needs only that. It multiplies $A$ by $m$ random vectors, with $m$
far smaller than $n$, and turns the result into an estimate of the trace with an error bar.

## What TracerX gives you

1. **Two trace estimators**, `xnystrace_torch` and `xtrace_torch`. They implement XNysTrace and
   XTrace ([Epperly, Tropp & Webber](https://arxiv.org/abs/2301.07825)), which can need far fewer
   vectors than the classic Hutchinson estimator. They work with any matrix you can multiply by.
2. **A fast GPU kernel for the expensive step**, `RBFOperator`. It multiplies $K$ by a block of
   vectors, computing the entries of $K$ as it goes and never storing them. It is written in
   [Triton](https://github.com/triton-lang/triton).

Here is one estimate of $\mathrm{tr}(K)$ with XNysTrace:

| Step | What happens | Share of the time |
|---|---|---:|
| 1 | Draw $m$ random vectors, $\Omega \in \mathbb{R}^{n \times m}$ | under 3%, with step 3 |
| 2 | **Compute $Y = K\Omega$, using all $n^2$ entries of $K$** | **over 97%** |
| 3 | Combine $Y$ and $\Omega$ into an estimate and its error | under 3%, with step 1 |

Nearly all the time goes into step 2, so that is the step the Triton kernel speeds up.

## Performance

**Seconds for a complete trace estimate**, from random vectors to final answer. Every column runs
the same TracerX estimator. Only the method for computing the product with $K$ changes, so the
differences show what the kernel contributes.

| Estimate | $n$ | $d$ | $m$ | TracerX kernel | KeOps | PyTorch | Faster than KeOps | Faster than PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $\mathrm{tr}(K)$, XNysTrace | 1,000,000 | 10 | 200 | **30.2** | 56.2 | 65.3 | 1.9x | 2.2x |
| $\mathrm{tr}(K)$, XNysTrace | 200,000 | 10 | 200 | **0.83** | 1.87 | 2.58 | 2.3x | 3.1x |
| $\mathrm{tr}(K)$, XNysTrace | 200,000 | 3 | 200 | **0.75** | 1.82 | 2.59 | 2.4x | 3.5x |
| $\mathrm{tr}(K)$, XNysTrace | 200,000 | 50 | 200 | **1.15** | 2.16 | 2.60 | 1.9x | 2.3x |
| $\mathrm{tr}(K)$, XNysTrace | 200,000 | 10 | 100 | **0.40** | 0.51 | 2.44 | 1.3x | 6.1x |
| $\mathrm{tr}(K)$, XTrace | 200,000 | 10 | 200 | **0.91** | 1.06 | 4.90 | 1.2x | 5.4x |
| $\mathrm{tr}(K^2)$, XNysTrace | 200,000 | 10 | 200 | **1.78** | 3.91 | 5.19 | 2.2x | 2.9x |

Here $n$ is the number of points, $d$ their dimension and $m$ the number of random vectors.
Measured on one NVIDIA RTX 6000 Ada in float32. [KeOps](https://github.com/getkeops/keops) is the
leading library for this kind of product. PyTorch forms $K$ in blocks of rows, because the whole
matrix doesn't fit in memory.

- **Accuracy is the same in every column.** For $n$ = 1,000,000, TracerX estimated 999,404 ± 459.
- **We picked traces with known answers** so the estimates can be checked: $\mathrm{tr}(K) = n$
  exactly. In real use, $A$ is a function of $K$, such as the $K^2$ row. Each multiplication by
  $K^2$ takes two by $K$, so the time doubles and the speedup carries over.
- **The advantage needs many vectors at once.** It grows with $m$, and below about 100 vectors
  per product, KeOps is as fast or faster. XTrace splits $m$ into two smaller products, which is
  why it gains less.

See [benchmarks](docs/benchmarks.md) for timings of the product alone, results on an RTX A6000,
and how to reproduce all of this. We haven't compared against every alternative, notably xgemm
(listed [below](#related-projects)).

## Install

```bash
git clone https://github.com/dhruvpendharkar/TracerX.git
cd TracerX
pip install -e .
```

You need Python 3.10+ and PyTorch 2.0+. The estimators run on CPU or GPU. The Triton kernel
also needs an NVIDIA GPU and the `triton` package, which PyTorch's Linux CUDA builds include.

## Quick start

Estimate $\mathrm{tr}(K^2)$ for 100,000 points on the GPU. `V` is the block of random vectors, which
the estimator creates and passes to your function:

```python
import torch
from tracerx import RBFOperator, xnystrace_torch

points = torch.randn(100_000, 10, device="cuda")
K = RBFOperator(points, lengthscale=2.0)

estimate, stderr = xnystrace_torch(lambda V: K @ (K @ V), m=200, n=100_000, device="cuda")
print(f"{estimate:.4g} +/- {stderr:.2g}")
```

The estimators aren't limited to kernel matrices. Here is the trace of an inverse, on the CPU,
without computing the inverse:

```python
import torch
from tracerx import xnystrace_torch

X = torch.randn(1000, 1000)
L = torch.linalg.cholesky(X @ X.T + 1000 * torch.eye(1000))

estimate, stderr = xnystrace_torch(lambda V: torch.cholesky_solve(V, L), m=100, n=1000)
print(f"{estimate:.4f} +/- {stderr:.4f}")
```

## Is it right for you?

**Which estimator?** Use `xnystrace_torch` if $A$ is symmetric positive semidefinite, as kernel
matrices and their inverses are. Use `xtrace_torch` for any other real square matrix.

**When you don't need TracerX:** if you can read the diagonal of $A$, sum it with
`torch.trace(A)`, which is exact.

## Contributing

A few impactful lines of work remain open in improving TracerX, most notably expanding the kernel types supported, experimentations on other Nvidia hardware, and building out auto-differentiation support.

## Documentation

- [Usage guide](docs/usage.md): ways to describe your matrix, choosing `m`, and the full API
- [Design](docs/design.md): how the kernel works and why it's built this way
- [Benchmarks](docs/benchmarks.md): all results, the method, and how to reproduce them
- [Contributing](CONTRIBUTING.md): development setup and ideas for contributions

## Related projects

- [XTrace](https://github.com/eepperly/XTrace): the authors' reference MATLAB code
- [torch_linops](https://github.com/cvxgrp/torch_linops): XTrace and XNysTrace in PyTorch.
  TracerX's XTrace runs at the same speed as theirs when both use the same matrix product.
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
