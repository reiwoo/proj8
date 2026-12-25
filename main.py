import numpy as np
import csv
from pathlib import Path
from src.analysis import (benchmark_variant, dense_memory_bytes, solve_dense, solve_sparse)
from src.matrices import (build_dense_matrix, build_rhs, build_sparse_matrix, check_matrices)
import matplotlib.pyplot as plt

VARIANT = 4
ALPHA = 0.60
SIZES = [80, 160, 320, 1000, 5000, 20000]
SMALL_N = SIZES[0]
RESULTS = Path(__file__).parent / "results"

def f(x):
    return 1 + x * (1 - x)

def small_comparison():
    _, b = build_rhs(SIZES[0], f)
    A_dense = build_dense_matrix(SIZES[0], ALPHA)
    A_csr = build_sparse_matrix(SIZES[0], ALPHA)
    print(f"Variant {VARIANT}, alpha = {ALPHA}")
    print("A:", A_csr.shape, "nnz =", A_csr.nnz, A_csr.dtype, A_csr.format)
    print("Equal?:", check_matrices(SIZES[0], ALPHA))
    same = np.allclose(solve_dense(A_dense, b), solve_sparse(A_csr, b), rtol=1e-10, atol=1e-12)
    print("res equal?:", same)

def save_plot(rows, path):
    csr = [r for r in rows if r["method"] == "sparse"]
    n = [r["N"] for r in csr]
    plt.figure(figsize=(12, 8))
    plt.loglog(n, [dense_memory_bytes(k) for k in n], "o-", label="dense, 8N^2")
    plt.loglog(n, [r["memory_bytes"] for r in csr], "s-", label="CSR")
    plt.xlabel("Size of N")
    plt.ylabel("Memory in bytes")
    plt.title("Memory needed to save matrix")
    plt.grid(True)
    plt.legend()
    plt.savefig(path, dpi=300)
    plt.close()

def save_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def main():
    RESULTS.mkdir(exist_ok=True)
    small_comparison()
    rows = benchmark_variant(ALPHA, f, SIZES)
    save_csv(rows, RESULTS / "experiment.csv")
    save_plot(rows, RESULTS / "memory.png")

    print(f"\n{'N':>6} {'method':>7} {'type':>8} {'nnz':>6} {'abs':>9} {'rel':>9} "
          f"{'build, ms':>11} {'solve, ms':>9} {'memory, bytes':>10}")
    for r in rows:
        print(f"{r['N']:>6} {r['method']:>7} {r['matrix_type']:>8} {r['nnz']:>6} "
              f"{r['abs_residual']:9.2e} {r['rel_residual']:9.2e} "
              f"{r['build_time_s'] * 1e3:11.4f} {r['solve_time_s'] * 1e3:9.4f} "
              f"{r['memory_bytes']:>10}")

if __name__ == "__main__":
    main()