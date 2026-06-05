#include "DenseDiagonalization.hpp"

#include <algorithm>
#include <stdexcept>

Eigen::MatrixXcd to_eigen_dense_hermitian(const SparseMatrixBuilder& builder) {
    const auto& entries = builder.entries();
    Eigen::MatrixXcd matrix = Eigen::MatrixXcd::Zero(builder.nrows(), builder.ncols());
    for (const auto& entry : entries) {
        matrix(entry.row, entry.col) = entry.value;
    }
    return matrix;
}

double max_hermiticity_error(const Eigen::MatrixXcd& H) {
    if (H.rows() != H.cols()) {
        throw std::invalid_argument("Hermiticity check requires a square matrix");
    }

    double max_error = 0.0;
    for (Eigen::Index row = 0; row < H.rows(); ++row) {
        for (Eigen::Index col = 0; col < H.cols(); ++col) {
            max_error = std::max(max_error, std::abs(H(row, col) - std::conj(H(col, row))));
        }
    }
    return max_error;
}

DenseEigenResult diagonalize_dense_hermitian(
    const SparseMatrixBuilder& builder,
    int num_eigs,
    double hermiticity_tolerance
) {
    if (builder.nrows() != builder.ncols()) {
        throw std::invalid_argument("dense Hermitian diagonalization requires a square matrix");
    }
    if (num_eigs < -1) {
        throw std::invalid_argument("num_eigs must be -1 or nonnegative");
    }
    if (hermiticity_tolerance < 0.0) {
        throw std::invalid_argument("hermiticity_tolerance must be nonnegative");
    }

    const Eigen::MatrixXcd H = to_eigen_dense_hermitian(builder);
    const double hermiticity_error = max_hermiticity_error(H);
    if (hermiticity_error > hermiticity_tolerance) {
        throw std::runtime_error("matrix is not Hermitian within tolerance");
    }

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> solver(H);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Eigen dense Hermitian diagonalization failed");
    }

    const int available = static_cast<int>(solver.eigenvalues().size());
    const int requested = num_eigs < 0 ? available : std::min(num_eigs, available);

    DenseEigenResult result;
    result.eigenvalues.reserve(static_cast<size_t>(requested));
    result.eigenvectors.reserve(static_cast<size_t>(requested));

    for (int eig = 0; eig < requested; ++eig) {
        result.eigenvalues.push_back(solver.eigenvalues()(eig));
        std::vector<std::complex<double>> eigenvector;
        eigenvector.reserve(static_cast<size_t>(H.rows()));
        for (Eigen::Index row = 0; row < H.rows(); ++row) {
            eigenvector.push_back(solver.eigenvectors()(row, eig));
        }
        result.eigenvectors.push_back(eigenvector);
    }

    return result;
}
