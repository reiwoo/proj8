import numpy as np
import pytest
from numpy.testing import assert_allclose

from main import ALPHA, f
from src.analysis import solve_dense, solve_sparse
from src.matrices import build_dense_matrix, build_rhs, build_sparse_matrix

SIZES = [1, 2, 8, 14]


@pytest.mark.parametrize("n", SIZES)
def test_manufactured_solution(n):
    matrix = build_sparse_matrix(n, ALPHA)
    exact = np.linspace(0.25, 1.25, n)
    rhs = matrix @ exact
    numeric = solve_sparse(matrix, rhs)
    assert_allclose(numeric, exact, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("n", SIZES)
def test_residual_is_small(n):
    matrix = build_sparse_matrix(n, ALPHA)
    _, rhs = build_rhs(n, f)
    solution = solve_sparse(matrix, rhs)
    assert np.linalg.norm(matrix @ solution - rhs) < 1e-11


def test_variant_function():
    x = np.array([0.0, 0.5])
    assert_allclose(f(x), [1.0, 1.25], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("n", SIZES)
def test_dense_and_sparse_solvers_match(n):
    _, rhs = build_rhs(n, f)
    dense = solve_dense(build_dense_matrix(n, ALPHA), rhs)
    sparse = solve_sparse(build_sparse_matrix(n, ALPHA), rhs)
    assert_allclose(sparse, dense, rtol=1e-10, atol=1e-12)