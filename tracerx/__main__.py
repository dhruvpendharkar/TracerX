"""Demo: ``python -m tracerx`` estimates the trace of a matrix it never forms."""

import argparse

import torch

from tracerx import xnystrace_torch, xtrace_torch


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m tracerx", description=__doc__)
    parser.add_argument("--n", type=int, default=5000, help="matrix size")
    parser.add_argument("--m", type=int, default=20, help="matrix-vector products")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # A = X X^T, applied through X, with a decaying spectrum and a known trace.
    generator = torch.Generator(args.device).manual_seed(args.seed)
    rank = min(args.n, 500)
    X = torch.randn(args.n, rank, device=args.device, generator=generator)
    X /= torch.arange(1, rank + 1, device=args.device)
    exact = (X * X).sum().item()

    print(f"n={args.n} m={args.m} device={args.device}  exact trace {exact:.4f}")
    for name, estimator in (("XTrace", xtrace_torch), ("XNysTrace", xnystrace_torch)):
        estimate, stderr = estimator(
            lambda V: X @ (X.T @ V), args.m, n=args.n, device=args.device, generator=generator
        )
        print(f"{name:10s} {estimate:.4f} +/- {stderr:.4f}  (actual error {abs(estimate - exact):.4f})")


if __name__ == "__main__":
    main()
