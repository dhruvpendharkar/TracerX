# Design

## Where the time goes

XTrace and XNysTrace do three things: multiply A by a block of vectors, factorize
the result, and combine a few small matrices. For a kernel matrix computed on the fly, the
products dominate. They take about 95% of the time even with the Triton kernel, so that is what
TracerX accelerates. The rest stays in plain PyTorch.

For a dense matrix in memory, the product is an ordinary matrix multiplication, which the
vendor library already does well. For very sparse matrices, the factorization dominates instead; see the
[benchmarks](benchmarks.md#where-estimator-time-goes).

## The estimators

A simple approach would hold out each test vector in turn, build a low-rank approximation from
the others, and use the held-out vector to estimate what's left. Doing that directly would
need a factorization per vector. The estimators get every leave-one-out result from one
factorization using algebraic shortcuts. The tests compare those shortcuts with the direct
calculation.

XTrace gets there with a QR factorization. If its triangular factor is exactly singular, as
with some low-rank matrices, the shortcut divides by zero, and TracerX falls back to a clamped
singular value decomposition.

XNysTrace uses the Cholesky form from [Epperly's thesis](https://arxiv.org/abs/2512.15929),
which avoids the QR factorizations in the original paper's code. When `m` is more than a
quarter of `n`, the test vectors are too close to dependent for one of the Cholesky steps, so
that step uses QR instead.

## The Triton kernel

[`rbf_triton.py`](../tracerx/kernels/rbf_triton.py) computes `exp(-|x_i - x_j|² / 2) @ V`. Each
GPU program owns 64 rows and up to 128 columns of the output. It sweeps over all the points 32
at a time, and for each step it:

1. computes a 64 x 32 tile of K,
2. multiplies the tile by the matching 32 rows of V, and
3. adds the result to a running sum.

K never reaches GPU memory. The choices that matter most:

- **Full float32 products.** On NVIDIA GPUs with tensor cores, Triton's `tl.dot` defaults to TF32, a faster
  format with a shorter mantissa. It ran about 1.7x faster on an RTX A6000, but left relative errors near
  1e-3. The kernel asks for `"ieee"` precision, and the tests fail if that is removed.
- **Two-level summation.** Adding n terms in one long chain loses accuracy as n grows. Summing
  in groups of 1,024 points cut the error from 5e-6 to 7e-7 at n = 65,536, with no clear cost.
- **Two distance formulas.** Up to 10 dimensions, the kernel sums squared differences
  directly, which is the more accurate way. That was already 2.8x slower than the alternative
  at 14 dimensions, so above 10 it uses `|x|² + |y|² - 2 x·y`. The points are centered first
  to limit cancellation, but expect slightly larger errors when the lengthscale is very short
  compared with the spread of the data.
- **Fixed tile sizes.** They were tuned on an RTX A6000. Performance is not smooth: some
  nearby choices ran more than 10x slower there. Other GPUs, including the RTX 6000 Ada, may
  prefer other values.

## Block widths

Triton generates faster code when the number of columns is a multiple of 16, so the kernel's
wrapper pads each block with zero columns and trims the result. Milliseconds before and after,
for n = 200,000 and d = 10 on an RTX 6000 Ada (averages of two runs):

| Columns | 1 | 16 | 50 | 100 | 128 | 200 |
|---|---:|---:|---:|---:|---:|---:|
| Without padding | 186 | 114 | 240 | 481 | 427 | 965 |
| With padding | 99 | 112 | 228 | 415 | 422 | 823 |

A single vector still costs almost as much as 16. The cause hasn't been found.
