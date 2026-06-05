#pragma once

#include "SparseMatrixBuilder.hpp"

#include <Eigen/Dense>

#include <complex>
#include <vector>

struct DenseEigenResult {
    std::vector<double> eigenvalues;
    std::vector<std::vector<std::complex<double>>> eigenvectors;
};

Eigen::MatrixXcd to_eigen_dense_hermitian(const SparseMatrixBuilder& builder);

double max_hermiticity_error(const Eigen::MatrixXcd& H);

DenseEigenResult diagonalize_dense_hermitian(
    const SparseMatrixBuilder& builder,
    int num_eigs = -1,
    double hermiticity_tolerance = 1e-10
);
