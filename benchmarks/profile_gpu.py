"""GPU benchmarks behind docs/benchmarks.md.

    python benchmarks/profile_gpu.py stages   # where estimator time goes, per operator
    python benchmarks/profile_gpu.py qr       # torch.linalg.qr against CholeskyQR2
    python benchmarks/profile_gpu.py rbf      # RBF products: Triton, KeOps and chunked PyTorch
    python benchmarks/profile_gpu.py trace    # full trace estimates, by product backend
    python benchmarks/profile_gpu.py million  # one full estimate at n = 1,000,000

Times are medians after a warm-up run, in milliseconds unless marked otherwise.
"""

import argparse
import statistics
import time
from collections import defaultdict

import torch

from tracerx import RBFOperator, xnystrace_torch, xtrace_torch
from tracerx.kernels.rbf import rbf_matmul_torch
from tracerx.kernels.rbf_triton import rbf_matmul_triton

DEV = "cuda"


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def median_ms(fn, repeats=3):
    fn()
    times = []
    for _ in range(repeats):
        start = clock()
        fn()
        times.append(clock() - start)
    return 1e3 * statistics.median(times)


def laplacian_3d(side):
    """7-point Laplacian on a side^3 grid, as CSR."""
    n = side**3
    idx = torch.arange(n, device=DEV)
    x, y, z = idx // side**2, idx // side % side, idx % side
    rows, cols, vals = [idx], [idx], [torch.full((n,), 6.0, device=DEV)]
    for coord, step in ((x, side**2), (y, side), (z, 1)):
        i = idx[coord < side - 1]
        rows += [i, i + step]
        cols += [i + step, i]
        vals += [torch.full((2 * len(i),), -1.0, device=DEV)]
    A = torch.sparse_coo_tensor(
        torch.stack([torch.cat(rows), torch.cat(cols)]), torch.cat(vals), (n, n)
    )
    return A.coalesce().to_sparse_csr()


def stages():
    def dense(n):
        A = torch.randn(n, n // 10, device=DEV)
        return n, (A @ A.T).__matmul__

    def rbf(n):
        X = torch.randn(n, 10, device=DEV)
        return n, RBFOperator(X).__matmul__

    def sparse(side):
        A = laplacian_3d(side)
        return side**3, lambda V: A @ V

    cases = [
        ("dense", dense, 20_000, 100),
        ("dense", dense, 50_000, 100),
        ("dense", dense, 50_000, 1000),
        ("rbf", rbf, 100_000, 100),
        ("sparse", sparse, 100, 100),
        ("sparse", sparse, 160, 100),
    ]
    print(f"{'operator':8s} {'n':>9s} {'m':>5s} {'estimator':10s} {'total':>9s}  apply    qr   rest")
    for name, make, size, m in cases:
        n, apply = make(size)
        for label, estimator in (("XTrace", xtrace_torch), ("XNysTrace", xnystrace_torch)):
            spent = defaultdict(float)

            def timed(key, fn):
                def wrapped(*args):
                    start = clock()
                    out = fn(*args)
                    spent[key] += clock() - start
                    return out

                return wrapped

            run = lambda op: estimator(op, m, n=n, device=DEV)
            run(apply)
            qr = torch.linalg.qr
            torch.linalg.qr = timed("qr", qr)
            try:
                start = clock()
                for _ in range(3):
                    run(timed("apply", apply))
                total = clock() - start
            finally:
                torch.linalg.qr = qr
            a, q = spent["apply"] / total, spent["qr"] / total
            print(
                f"{name:8s} {n:9d} {m:5d} {label:10s} {1e3 * total / 3:9.1f}  "
                f"{a:5.1%} {q:5.1%} {1 - a - q:5.1%}",
                flush=True,
            )
        del apply
        torch.cuda.empty_cache()


def cholesky_qr2(Y):
    R = None
    for _ in range(2):
        L, info = torch.linalg.cholesky_ex(Y.T @ Y)
        if info.item():
            return None
        Y = torch.linalg.solve_triangular(L.T, Y, upper=True, left=False)
        R = L.T if R is None else L.T @ R
    return Y, R


def qr():
    def loss(Q):
        eye = torch.eye(Q.shape[1], device=DEV, dtype=Q.dtype)
        return torch.linalg.norm(Q.T @ Q - eye).item()

    print(f"{'n':>9s} {'k':>4s} {'cond':>6s} {'torch qr':>9s} {'cholqr2':>9s}  |Q'Q - I| torch, cholqr2")
    for n, k in ((100_000, 50), (1_000_000, 50), (1_000_000, 200)):
        for cond in (1e1, 1e6):
            Y = torch.randn(n, k, device=DEV) * torch.logspace(
                0, -torch.log10(torch.tensor(cond)).item(), k, device=DEV
            )
            Y = Y @ torch.linalg.qr(torch.randn(k, k, device=DEV))[0]
            reference = median_ms(lambda: torch.linalg.qr(Y))
            errors = [f"{loss(torch.linalg.qr(Y)[0]):.0e}"]
            result = cholesky_qr2(Y)
            if result is None:
                fast = "failed"
            else:
                fast = f"{median_ms(lambda: cholesky_qr2(Y)):.1f}"
                errors.append(f"{loss(result[0]):.0e}")
            print(f"{n:9d} {k:4d} {cond:6.0e} {reference:9.1f} {fast:>9s}  {', '.join(errors)}", flush=True)


def load_keops():
    """RBF product through KeOps, or None if it isn't installed."""
    try:
        from pykeops.torch import LazyTensor
    except ImportError:
        print("pykeops not installed; skipping KeOps")
        return None

    def keops(X, V):
        K = (-((LazyTensor(X[:, None]) - LazyTensor(X[None])) ** 2).sum(-1) / 2).exp()
        return K @ V

    return keops


def rbf():
    methods = {
        "Triton": lambda X, V: RBFOperator(X, backend="triton") @ V,
        "KeOps": load_keops(),
        "chunked": lambda X, V: rbf_matmul_torch(X, V, chunk=8192),
    }
    methods = {name: fn for name, fn in methods.items() if fn}
    print(f"{'n':>8s} {'d':>3s} {'k':>4s} " + " ".join(f"{m:>9s}" for m in methods) + "  rel. error vs float64")
    for n, d, k in (
        (50_000, 3, 100),
        (50_000, 10, 100),
        (50_000, 50, 100),
        (200_000, 10, 1),
        (200_000, 10, 16),
        (200_000, 10, 50),
        (200_000, 10, 100),
        (200_000, 10, 200),
    ):
        generator = torch.Generator(DEV).manual_seed(0)
        # Scaling by sqrt(d) keeps typical distances, and so K's entries, comparable.
        X = torch.randn(n, d, device=DEV, generator=generator) / d**0.5
        V = torch.randn(n, k, device=DEV, generator=generator)
        Xd = X.double()
        exact = torch.exp(-torch.cdist(Xd[:2000], Xd) ** 2 / 2) @ V.double()
        times, errors = [], []
        for fn in methods.values():
            times.append(f"{median_ms(lambda: fn(X, V)):9.1f}")
            error = torch.linalg.norm(fn(X, V)[:2000].double() - exact) / torch.linalg.norm(exact)
            errors.append(f"{error.item():.0e}")
        print(f"{n:8d} {d:3d} {k:4d} {' '.join(times)}  {', '.join(errors)}", flush=True)


def timed_estimate(estimator, product, n, m, applications=1):
    """Run one estimate; return its result, total seconds and seconds spent in products."""
    in_products = 0.0

    def operator(V):
        nonlocal in_products
        start = clock()
        for _ in range(applications):
            V = product(V)
        in_products += clock() - start
        return V

    start = clock()
    result = estimator(operator, m, n=n, device=DEV)
    return result, clock() - start, in_products


def compare_estimates(cases, repeats, warm_up=True):
    """Time full trace estimates that differ only in how K @ V is computed."""
    keops = load_keops()
    backends = {
        "TracerX": rbf_matmul_triton,
        "KeOps": keops,
        "PyTorch": lambda X, V: rbf_matmul_torch(X, V, chunk=min(8192, 2**31 // len(X))),
    }
    print(
        f"{'trace':6s} {'estimator':9s} {'n':>8s} {'d':>3s} {'m':>4s} {'product':8s} "
        f"{'total s':>8s} {'products':>8s} {'rest':>6s} {'mem GB':>6s}  estimate (exact)"
    )
    for power, label, n, d, m in cases:
        estimator = {"XTrace": xtrace_torch, "XNysTrace": xnystrace_torch}[label]
        X = torch.randn(n, d, device=DEV) / d**0.5
        X -= X.mean(dim=0)
        # tr(K) = n. The entries of K squared form an RBF matrix with points scaled by
        # sqrt(2), and tr(K^2) is their sum.
        ones = torch.ones(n, 1, device=DEV)
        exact = n if power == 1 else rbf_matmul_triton(X * 2**0.5, ones).double().sum().item()
        for name, product in backends.items():
            if product is None:
                continue
            run = lambda: timed_estimate(estimator, lambda V: product(X, V), n, m, power)
            if warm_up:
                run()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            runs = sorted((run() for _ in range(repeats)), key=lambda r: r[1])
            (estimate, stderr), total, products = runs[len(runs) // 2]
            print(
                f"tr(K^{power}) {label:9s} {n:8d} {d:3d} {m:4d} {name:8s} {total:8.2f} "
                f"{products:8.2f} {total - products:6.3f} "
                f"{torch.cuda.max_memory_allocated() / 1e9:6.1f}  "
                f"{estimate:.0f} +/- {stderr:.0f} ({exact:.0f})",
                flush=True,
            )


def trace():
    compare_estimates(
        [
            (1, "XNysTrace", 200_000, 10, 100),
            (1, "XNysTrace", 200_000, 10, 200),
            (1, "XNysTrace", 200_000, 3, 200),
            (1, "XNysTrace", 200_000, 50, 200),
            (1, "XTrace", 200_000, 10, 200),
            (2, "XNysTrace", 200_000, 10, 200),
        ],
        repeats=3,
    )


def million():
    # Compile and cache everything at a small size, then time each large run once.
    compare_estimates([(1, "XNysTrace", 32_000, 10, 200)], repeats=1)
    compare_estimates([(1, "XNysTrace", 1_000_000, 10, 200)], repeats=1, warm_up=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("section", choices=["stages", "qr", "rbf", "trace", "million"])
    section = parser.parse_args().section
    print(f"{torch.cuda.get_device_name()}, torch {torch.__version__}")
    torch.manual_seed(0)
    with torch.no_grad():
        {"stages": stages, "qr": qr, "rbf": rbf, "trace": trace, "million": million}[section]()
