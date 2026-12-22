from importlib.util import find_spec

import pytest
import torch

from tracerx import xnystrace_torch, xtrace_torch
from tracerx.kernels import RBFOperator

F32, F64 = torch.float32, torch.float64
needs_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() and find_spec("triton")), reason="needs CUDA and triton"
)


def randn(*shape, seed=0, dtype=F64, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=F64, generator=g).to(device, dtype)


def dense_rbf(X, lengthscale=1.0):
    X = X.double() / lengthscale
    return torch.exp(-((X[:, None] - X[None]) ** 2).sum(-1) / 2)


def rel_error(actual, expected):
    return (torch.linalg.norm(actual.double() - expected) / torch.linalg.norm(expected)).item()


def test_torch_backend_matches_dense():
    X, V = randn(300, 4), randn(300, 7, seed=1)
    lengthscale = torch.tensor([0.5, 1.0, 2.0, 3.0], dtype=F64)
    op = RBFOperator(X, lengthscale, outputscale=2.5, noise=0.1)
    expected = (2.5 * dense_rbf(X, lengthscale) + 0.1 * torch.eye(300, dtype=F64)) @ V
    assert op.backend == "torch"
    assert rel_error(op @ V, expected) < 1e-12
    assert rel_error(op @ V[:, 0], expected[:, 0]) < 1e-12


def test_estimators_accept_operator():
    X = randn(400, 2)
    op = RBFOperator(X, noise=0.01)
    g = torch.Generator().manual_seed(0)
    assert xnystrace_torch(op, 100, generator=g).estimate == pytest.approx(404, rel=1e-3)
    assert xtrace_torch(op, 100, generator=g).estimate == pytest.approx(404, rel=1e-3)


@pytest.mark.parametrize(
    "make",
    [
        lambda: RBFOperator(torch.ones(4)),
        lambda: RBFOperator(torch.ones(4, 2, dtype=torch.int64)),
        lambda: RBFOperator(torch.ones(4, 2), backend="cupy"),
        lambda: RBFOperator(torch.ones(4, 2), backend="triton"),
        lambda: RBFOperator(torch.ones(4, 2)) @ torch.ones(5, 2),
        lambda: RBFOperator(torch.ones(4, 2)) @ torch.ones(4, 2, dtype=F64),
    ],
)
def test_bad_input(make):
    with pytest.raises(ValueError):
        make()


# Sizes straddle the tile edges: 64 rows, 32 points, 1024 points per partial sum,
# 16 to 128 columns, and the switch of distance formula after d = 10.
@needs_triton
@pytest.mark.parametrize(
    "n,d,k",
    [
        (1, 1, 1),
        (31, 3, 16),
        (64, 3, 17),
        (65, 10, 128),
        (1000, 10, 129),
        (1024, 11, 128),
        (1025, 11, 200),
        (3000, 10, 50),
        (3000, 50, 100),
        (3000, 1, 300),
    ],
)
def test_triton_matches_dense(n, d, k):
    X, V = randn(n, d, dtype=F32, device="cuda") / d**0.5, randn(n, k, seed=1, dtype=F32, device="cuda")
    op = RBFOperator(X)
    assert op.backend == "triton"
    # 5e-6 is far below the 1e-3 error that TF32 dot products would give.
    assert rel_error(op @ V, dense_rbf(X) @ V.double()) < 5e-6


@needs_triton
def test_triton_handles_strided_input_and_leaves_it_alone():
    X = randn(500, 6, dtype=F32, device="cuda")[:, ::2]
    V = randn(20, 500, seed=1, dtype=F32, device="cuda").T
    X0, V0 = X.clone(), V.clone()
    op = RBFOperator(X, 0.7, outputscale=2.0, noise=0.5)
    expected = 2 * dense_rbf(X, 0.7) @ V.double() + 0.5 * V.double()
    assert rel_error(op @ V, expected) < 5e-6
    assert rel_error(op @ V[:, 0], expected[:, 0]) < 5e-6
    assert torch.equal(X, X0) and torch.equal(V, V0)


@needs_triton
@pytest.mark.parametrize("d", [3, 20])
def test_triton_with_far_offset_and_short_lengthscale(d):
    X = randn(2000, d, dtype=F32, device="cuda") + 100
    V = randn(2000, 32, seed=1, dtype=F32, device="cuda")
    lengthscale = 0.1 * d**0.5
    op = RBFOperator(X, lengthscale)
    assert rel_error(op @ V, dense_rbf(X, lengthscale) @ V.double()) < 2e-5


@needs_triton
def test_trace_of_matrix_function_on_gpu():
    X = randn(3000, 3, dtype=F32, device="cuda")
    op = RBFOperator(X)
    exact = dense_rbf(X).square().sum().item()  # tr(K^2) = |K|_F^2
    g = torch.Generator("cuda").manual_seed(0)
    est, err = xnystrace_torch(lambda V: op @ (op @ V), 100, n=3000, device="cuda", generator=g)
    assert est == pytest.approx(exact, rel=1e-3)
