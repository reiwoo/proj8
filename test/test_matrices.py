import numpy as np
from numpy.testing import assert_allclose
from src.matrices import build_dense_matrix, build_sparse_matrix
import pytest

ALPHA = 0.6
def test_matrix_structure():
    expected = np.array([
        [2.6, -1.0, 0.0],
        [-1.0, 2.6, -1.0],
        [0.0, -1.0, 2.6],
    ])
    dense = build_dense_matrix(3, ALPHA)
    sparse = build_sparse_matrix(3, ALPHA)

    assert dense.shape == (3, 3)
    assert sparse.shape == (3, 3)
    assert sparse.format == "csr"
    for matrix in (dense, sparse.toarray()):
        assert_allclose(matrix, expected, rtol=1e-10, atol=1e-12)
        assert_allclose(matrix, matrix.T, rtol=0, atol=0)

@pytest.mark.parametrize("n", [1, 2, 5, 8, 10, 14])
def test_sparse_nnz(n):
    matrix = build_sparse_matrix(n, ALPHA)
    assert matrix.shape == (n, n)
    assert matrix.nnz == 3 * n - 2


@pytest.mark.parametrize("n", [1, 2, 8, 14])
def test_dense_and_sparse_match(n):
    assert_allclose(build_sparse_matrix(n, ALPHA).toarray(),
                    build_dense_matrix(n, ALPHA),
                    rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("builder", [build_dense_matrix, build_sparse_matrix])
@pytest.mark.parametrize("n, alpha", [(0, 0.6), (-1, 0.6), (3, 0.0), (3, -0.6)])
def test_invalid_parameters(builder, n, alpha):
    with pytest.raises(ValueError):
        builder(n, alpha)

@pytest.mark.parametrize("n, expected", [(1, [[2.6]]),(2, [[2.6, -1.0], [-1.0, 2.6]]),])
def test_small_matrices(n, expected):
    for matrix in (build_dense_matrix(n, ALPHA), build_sparse_matrix(n, ALPHA).toarray()):
        assert matrix.shape == (n, n)
        assert_allclose(matrix, expected, rtol=1e-10, atol=1e-12)
