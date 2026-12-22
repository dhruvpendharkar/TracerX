import math

import pytest
import torch

from tracerx import xnystrace_torch, xtrace_torch
from tracerx._common import leave_one_out_directions, sphere_vectors, summarize
from tracerx.xnystrace_vanilla import _xnystrace_samples
from tracerx.xtrace_vanilla import _xtrace_samples

N = 200
F64 = torch.float64
CPU = torch.device("cpu")
BOTH = pytest.mark.parametrize("estimator", [xtrace_torch, xnystrace_torch])


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def psd(eigenvalues, seed=0):
    n = len(eigenvalues)
    U = torch.linalg.qr(torch.randn(n, n, dtype=F64, generator=gen(seed)))[0]
    return (U * eigenvalues) @ U.T


J = torch.arange(N, dtype=F64)
PSD = {"flat": psd(3 - 2 * J / N), "poly": psd((1 + J) ** -2), "exp": psd(0.9**J)}
NONSYMMETRIC = torch.randn(N, N, dtype=F64, generator=gen(1))


def drop(M, i):
    return torch.cat([M[:, :i], M[:, i + 1 :]], dim=1)


def held_out_term(A_residual, omega, i, basis):
    """omega_i^T A_residual omega_i, omega_i projected off basis and rescaled."""
    n, k = omega.shape
    r = omega[:, i] - basis @ (basis.T @ omega[:, i])
    r = r * (n - k + 1) ** 0.5 / torch.linalg.norm(r)
    return r @ A_residual @ r


# The estimators' formulas are algebraic shortcuts for these direct definitions.


@pytest.mark.parametrize("k", [2, 20])
@pytest.mark.parametrize("A", [*PSD.values(), NONSYMMETRIC], ids=[*PSD, "nonsymmetric"])
def test_xtrace_matches_brute_force(A, k):
    omega = sphere_vectors(N, k, F64, CPU, gen())
    expected = []
    for i in range(k):
        Q = torch.linalg.qr(A @ drop(omega, i))[0]
        expected.append(torch.trace(Q.T @ A @ Q) + held_out_term(A, omega, i, Q))
    actual = _xtrace_samples(lambda V: A @ V, omega)
    torch.testing.assert_close(actual, torch.stack(expected), rtol=1e-9, atol=0)


# The last two budgets fall on either side of the switch from Cholesky to QR.
@pytest.mark.parametrize("m", [2, 20, 50, 51])
@pytest.mark.parametrize("A", PSD.values(), ids=PSD)
def test_xnystrace_matches_brute_force(A, m):
    omega = sphere_vectors(N, m, F64, CPU, gen())
    expected = []
    for i in range(m):
        O = drop(omega, i)
        A_nys = A @ O @ torch.linalg.solve(O.T @ A @ O, O.T @ A)
        basis = torch.linalg.qr(O)[0]
        expected.append(torch.trace(A_nys) + held_out_term(A - A_nys, omega, i, basis))
    actual = _xnystrace_samples(lambda V: A @ V, omega)
    torch.testing.assert_close(actual, torch.stack(expected), rtol=1e-9, atol=0)


@BOTH
def test_unbiased_with_calibrated_error(estimator):
    A = PSD["poly"]
    runs = torch.tensor([estimator(A, 12, generator=gen(s)) for s in range(400)], dtype=F64)
    errors = runs[:, 0] - torch.trace(A)
    assert abs(errors.mean()) < 4 * errors.std() / len(errors) ** 0.5
    # The reported error should track the real one, not match it exactly.
    assert 0.3 < runs[:, 1].square().mean().sqrt() / errors.square().mean().sqrt() < 3


def test_summarize_is_mean_and_standard_error():
    # Sample variance of 1, 2, 3, 4 is 5/3, so the standard error is sqrt(5/12).
    result = summarize(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=F64))
    assert result == pytest.approx((2.5, math.sqrt(5 / 12)))


@BOTH
def test_operator_forms_agree(estimator):
    class Op:
        shape, dtype, device = (N, N), F64, CPU

        def __matmul__(self, V):
            return A @ V

    A = torch.diag(1 + J)
    expected = estimator(A, 20, generator=gen())
    for form, kwargs in [
        (A.to_sparse_coo(), {}),
        (A.to_sparse_csr(), {}),
        (Op(), {}),
        (lambda V: A @ V, {"n": N, "dtype": F64}),
    ]:
        assert estimator(form, 20, generator=gen(), **kwargs) == pytest.approx(expected, rel=1e-9)


@BOTH
def test_trace_of_inverse_without_forming_it(estimator):
    A = psd(1 + J**2)
    L = torch.linalg.cholesky(A)
    est, err = estimator(
        lambda V: torch.cholesky_solve(V, L), 80, n=N, dtype=F64, generator=gen()
    )
    exact = (1 / (1 + J**2)).sum().item()
    assert est == pytest.approx(exact, rel=1e-2)
    assert abs(est - exact) < 10 * err


@BOTH
@pytest.mark.parametrize("dtype,rtol", [(torch.float32, 1e-5), (F64, 1e-12)])
@pytest.mark.parametrize("rank", [1, 5])
@pytest.mark.parametrize("axis_aligned", [True, False])
def test_low_rank_is_exact(estimator, dtype, rtol, rank, axis_aligned):
    d = torch.where(J < rank, 1 + J, 0)
    A = (torch.diag(d) if axis_aligned else psd(d)).to(dtype)
    est, _ = estimator(A, 60, generator=gen())
    assert est == pytest.approx(d.sum().item(), rel=rtol)


@BOTH
@pytest.mark.parametrize("dtype,rtol", [(torch.float32, 1e-5), (F64, 1e-12)])
def test_large_block_on_low_rank(estimator, dtype, rtol):
    X = torch.randn(1500, 10, dtype=dtype, generator=gen())
    est, _ = estimator(lambda V: X @ (X.T @ V), 800, n=1500, dtype=dtype, generator=gen())
    assert est == pytest.approx((X * X).sum().item(), rel=rtol)


@BOTH
def test_zero_matrix(estimator):
    assert estimator(torch.zeros(N, N), 20) == (0.0, 0.0)


def test_leave_one_out_fallback_directions_are_orthogonal():
    R = torch.triu(torch.randn(12, 12, dtype=F64, generator=gen()))
    R[5, 5] = 0
    R[9:] = 0
    S = leave_one_out_directions(R)
    off_diagonal = R.T @ S
    off_diagonal.fill_diagonal_(0)
    assert off_diagonal.abs().max() < 1e-12
    torch.testing.assert_close(torch.linalg.norm(S, dim=0), torch.ones(12, dtype=F64))


@pytest.mark.parametrize("estimator,m", [(xtrace_torch, 2 * N), (xnystrace_torch, N)])
def test_full_budget_is_exact(estimator, m):
    A = PSD["flat"]
    assert estimator(A, m, generator=gen())[0] == pytest.approx(torch.trace(A).item(), rel=1e-9)


@pytest.mark.parametrize("estimator,m", [(xtrace_torch, 2), (xtrace_torch, 3), (xnystrace_torch, 1)])
def test_single_sample_reports_infinite_error(estimator, m):
    est, err = estimator(PSD["flat"], m, generator=gen())
    assert math.isfinite(est) and err == math.inf


@BOTH
def test_generator_controls_randomness(estimator):
    A = PSD["flat"]
    assert estimator(A, 10, generator=gen(3)) == estimator(A, 10, generator=gen(3))
    assert estimator(A, 10, generator=gen(3)) != estimator(A, 10, generator=gen(4))


def test_xnystrace_rejects_indefinite():
    with pytest.raises(ValueError, match="positive semidefinite"):
        xnystrace_torch(PSD["flat"] - 2 * torch.eye(N, dtype=F64), 20, generator=gen())


@BOTH
@pytest.mark.parametrize(
    "A,m,kwargs,error",
    [
        (torch.ones(3, 4), 2, {}, ValueError),
        (torch.ones(4), 2, {}, ValueError),
        (torch.eye(4), 0, {}, ValueError),
        (torch.eye(4), 10, {}, ValueError),
        (torch.eye(4), 2, {"n": 5}, ValueError),
        (torch.eye(4, dtype=torch.int64), 2, {}, ValueError),
        (torch.eye(4, dtype=torch.complex64), 2, {}, ValueError),
        (lambda V: V, 2, {}, ValueError),
        (lambda V: V[:2], 2, {"n": 4}, ValueError),
        ("not a matrix", 2, {}, TypeError),
    ],
)
def test_bad_input(estimator, A, m, kwargs, error):
    with pytest.raises(error):
        estimator(A, m, **kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@BOTH
@pytest.mark.parametrize("dtype,rtol", [(torch.float32, 1e-5), (F64, 1e-12)])
def test_cuda(estimator, dtype, rtol):
    def cuda_gen():
        return torch.Generator("cuda").manual_seed(0)

    # Singular on purpose, to cover the fallback path with the GPU solvers.
    d = torch.where(J < 5, 1 + J, 0).to("cuda", dtype)
    est, _ = estimator(torch.diag(d), 60, generator=cuda_gen())
    assert est == pytest.approx(d.sum().item(), rel=rtol)

    A = PSD["poly"].to("cuda", dtype)
    est, err = estimator(A, 80, generator=cuda_gen())
    exact = torch.trace(A).item()
    assert est == pytest.approx(exact, rel=1e-2)
    assert abs(est - exact) < 10 * err
    from_function = estimator(
        lambda V: A @ V, 80, n=N, dtype=dtype, device="cuda", generator=cuda_gen()
    )
    assert from_function == pytest.approx((est, err), rel=1e-3)
