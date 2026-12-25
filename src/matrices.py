import numpy as np
from scipy.sparse import diags_array

def check(n, alpha=None):
    if n < 1:    ##!
        raise ValueError("must N >= 1")    
    if alpha is not None and not alpha > 0:
        raise ValueError("must alpha > 0")

def build_rhs(n, f):
    """Вернуть x и одномерный вектор b длины n."""
    check(n)
    x = np.arange(1, n + 1) / (n + 1)
    b = np.asarray(f(x), dtype=float)
    if b.shape != (n,):
        raise ValueError("rhs should look like (n,)")
    if not np.all(np.isfinite(b)):
        raise ValueError("rhs in nan or inf")
    return x, b

def build_dense_matrix(n, alpha):
    check(n, alpha)
    main = np.full(n, 2.0 + alpha)
    off = np.full(n - 1, -1.0)
    return np.diag(main) + np.diag(off, k=-1) + np.diag(off, k=1)

def build_sparse_matrix(n, alpha):
    """Вернуть CSR sparse array формы (n, n)."""
    check(n, alpha)
    main = np.full(n, 2.0 + alpha)
    off = np.full(n - 1, -1.0)
    return diags_array((off, main, off), offsets=(-1, 0, 1), shape=(n, n), format="csr")

def check_matrices(n, alpha):
    if n > 320:
        raise ValueError("only for small matrices")
    dense = build_dense_matrix(n, alpha)
    sparse = build_sparse_matrix(n, alpha)
    return (sparse.shape == (n, n) and sparse.nnz == 3 * n - 2
            and sparse.format == "csr"
            and np.array_equal(sparse.toarray(), dense))