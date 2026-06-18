#pragma once

#include "SparseMatrixBuilder.hpp"

#include <complex>
#include <vector>

struct SlepcEigenResult {
    std::vector<double> eigenvalues;
    double max_residual;
    int num_converged;
};

struct SlepcEigenvectorResult {
    std::vector<double> eigenvalues;
    std::vector<std::vector<std::complex<double>>> eigenvectors;
    double max_residual;
    int num_converged;
};

SlepcEigenResult solve_hermitian_smallest_eigenvalues_with_slepc(
    const SparseMatrixBuilder& builder,
    int num_eigs,
    double tolerance = 1e-12,
    int max_iter = 1000
);

SlepcEigenvectorResult solve_hermitian_smallest_eigenpairs_with_slepc(
    const SparseMatrixBuilder& builder,
    int num_eigs,
    double tolerance = 1e-12,
    int max_iter = 1000
);
