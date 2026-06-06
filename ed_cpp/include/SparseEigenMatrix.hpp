#pragma once

#include "SparseMatrixBuilder.hpp"

#include <Eigen/Sparse>

#include <complex>

Eigen::SparseMatrix<std::complex<double>> to_eigen_sparse(const SparseMatrixBuilder& builder);
