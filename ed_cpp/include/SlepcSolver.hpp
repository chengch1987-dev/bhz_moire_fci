#pragma once

#include "SparseMatrixBuilder.hpp"

#include <vector>

struct SlepcEigenResult {
    std::vector<double> eigenvalues;
    double max_residual;
    int num_converged;
};

SlepcEigenResult solve_hermitian_smallest_eigenvalues_with_slepc(
    const SparseMatrixBuilder& builder,
    int num_eigs,
    double tolerance = 1e-12,
    int max_iter = 1000
);
