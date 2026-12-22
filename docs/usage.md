# Usage guide

## Describing your matrix

Both estimators take the matrix `A` in any of these forms:

| Form | Also pass |
|---|---|
| A dense or sparse `torch.Tensor` | nothing |
| An object with `.shape` and `@`, such as `RBFOperator` | nothing, if it has `.dtype` and `.device` |
| A function mapping an `(n, k)` block `V` to `A @ V` | `n`, plus `dtype` and `device` if they aren't torch's default dtype and the CPU |

The function must return a tensor of the same shape as `V`. It is always called with a block,
so make it handle many columns at once; that is where the speed comes from.

```python
import torch
from tracerx import xtrace_torch

A = torch.randn(1000, 1000)
P = torch.randn(1000, 1000)
estimate, stderr = xtrace_torch(lambda V: A @ (P @ V), m=100, n=1000)  # tr(AP)
```

## Choosing the budget `m`

`m` is the number of matrix-vector products, and nearly all of the cost. If `stderr` is too
large, increase `m`. For matrices with a rapidly decaying spectrum, the error falls much
faster than the usual 1/sqrt(m).

`xtrace_torch` rounds an odd `m` down, and its limit is `2n`. The limit for `xnystrace_torch` is
`n`, but stay well below it: with `m` equal to `n`, rounding can make it raise an error for a
valid matrix. The estimators are meant for `m` much smaller than `n`.

## Reading the error estimate

Each call returns a `TraceEstimate(estimate, stderr)`, which unpacks like a tuple. `stderr` is
the standard error across the leave-one-out samples. Those samples share data, so treat it as
a good guide to the size of the error, not as a strict confidence interval.

With only one sample (`m < 4` for XTrace, `m = 1` for XNysTrace), `stderr` is `inf`.

## Repeatable results

Pass a `torch.Generator` on the same device as the matrix:

```python
import torch
from tracerx import xtrace_torch

A = torch.randn(500, 500)
first = xtrace_torch(A, 50, generator=torch.Generator().manual_seed(0))
again = xtrace_torch(A, 50, generator=torch.Generator().manual_seed(0))
assert first == again
```

## RBF kernel matrices

`RBFOperator` represents
`K = outputscale * exp(-|x_i - x_j|² / (2 lengthscale²)) + noise * I`:

```python
import torch
from tracerx import RBFOperator

points = torch.randn(5000, 3)
K = RBFOperator(points, lengthscale=torch.tensor([0.5, 1.0, 2.0]), outputscale=1.5, noise=0.01)
V = torch.randn(5000, 100)
KV = K @ V
```

It uses the Triton kernel when `points` is a float32 tensor on a CUDA device and Triton is
installed. Otherwise it uses chunked PyTorch, which gives the same answers much more slowly.
Check `K.backend` to see which one you have, or pass `backend="triton"` to get an error
instead of a silent fallback.

To get the most from the GPU:

- **Use wide blocks, in multiples of 16.** The kernel is built for about 50 vectors or more,
  and 112 columns run faster than 100. Wide blocks are processed 128 columns at a time.
- **Expect a pause on first use.** Triton compiles a version for each dimension `d` and block
  width (16, 32, 64 or 128 columns), then caches it on disk.
- **Use float64 if you need more than about six digits.** That means the slower PyTorch path.

The trace of `K` itself is just `n * (outputscale + noise)`. The estimators are useful for
functions of `K`, such as `K²` or an inverse applied by an iterative solver.

## API

### `xtrace_torch(A, m, *, n=None, dtype=None, device=None, generator=None)`

Estimates tr(A) for any real square A using at most `m` products, in two blocks of `m // 2`.

### `xnystrace_torch(A, m, *, n=None, dtype=None, device=None, generator=None)`

Estimates tr(A) for symmetric positive semidefinite A using one block of `m` products. It
raises `ValueError` if it finds that A isn't positive semidefinite. It doesn't check symmetry,
and a nonsymmetric A gives a wrong answer without warning.

### `RBFOperator(X, lengthscale=1.0, outputscale=1.0, noise=0.0, backend=None)`

| Argument | Meaning |
|---|---|
| `X` | `(n, d)` points, float32 or float64 |
| `lengthscale` | a number, or a `(d,)` tensor with one value per dimension |
| `outputscale` | multiplies the RBF part |
| `noise` | added to the diagonal |
| `backend` | `"triton"`, `"torch"` or `None` to choose automatically |

`K @ V` accepts `V` of shape `(n,)` or `(n, k)`, with the same dtype and device as `X`.

## Limitations

- Real float32 and float64 only; no complex or half precision.
- Gradients aren't tracked: estimates come back as Python floats, and the Triton product
  isn't differentiable.
- `RBFOperator` is square, runs on a single GPU, and supports only the RBF kernel.
