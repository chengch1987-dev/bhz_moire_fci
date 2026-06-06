#pragma once

#include "SparseMatrixBuilder.hpp"

#include <complex>
#include <vector>

struct SparseEigenResult {
    std::vector<double> eigenvalues;
    std::vector<std::vector<std::complex<double>>> eigenvectors;
    int nconv;
    int niter;
    double residual_norm_estimate;
};

SparseEigenResult diagonalize_sparse_hermitian_lowest(
    const SparseMatrixBuilder& builder,
    int num_eigs,
    int ncv,
    int max_iter,
    double tolerance
);

double max_sparse_hermiticity_error(const SparseMatrixBuilder& builder);
