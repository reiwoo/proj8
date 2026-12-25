import numpy as np
from statistics import median
from time import perf_counter
from scipy.sparse.linalg import spsolve
from .matrices import build_dense_matrix, build_rhs, build_sparse_matrix

def residual_metrics(matrix, solution, rhs):
    abs_res = float(np.linalg.norm(matrix @ solution - rhs))
    rhs_norm = float(np.linalg.norm(rhs))
    rel_res = abs_res / rhs_norm
    return abs_res, rel_res

def solve_dense(matrix, rhs):
    return np.linalg.solve(matrix, rhs)

def solve_sparse(matrix, rhs):
    return spsolve(matrix, rhs)

def dense_memory_bytes(n):
    return 8 * n ** 2

def csr_memory_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes

def median_time(func, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = func()
        times.append(perf_counter() - start)
    return result, median(times)

def benchmark_variant(alpha, f, sizes, dense_limit=5000, repeats=3):
    methods = (
        ("dense", "ndarray", build_dense_matrix, solve_dense),
        ("sparse", "CSR", build_sparse_matrix, solve_sparse),
    )
    rows = []
    for n in sizes:
        _, b = build_rhs(n, f)
        for method, matrix_type, build, solve in methods:
            if method == "dense" and n > dense_limit:
                continue
            A, build_time = median_time(lambda: build(n, alpha), repeats)
            u, solve_time = median_time(lambda: solve(A, b), repeats)
            abs_res, rel_res = residual_metrics(A, u, b)
            memory = (dense_memory_bytes(n) if method == "dense"
                      else csr_memory_bytes(A))
            rows.append({
                "N": n, "method": method, "matrix_type": matrix_type,
                "nnz": A.nnz if method == "sparse" else int(np.count_nonzero(A)),
                "abs_residual": abs_res, "rel_residual": rel_res,
                "build_time_s": build_time, "solve_time_s": solve_time,
                "memory_bytes": memory,
            })
    return rows