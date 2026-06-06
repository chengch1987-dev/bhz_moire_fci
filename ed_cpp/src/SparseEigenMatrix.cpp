#include "SparseEigenMatrix.hpp"

#include <vector>

Eigen::SparseMatrix<std::complex<double>> to_eigen_sparse(const SparseMatrixBuilder& builder) {
    const auto& entries = builder.entries();
    std::vector<Eigen::Triplet<std::complex<double>>> triplets;
    triplets.reserve(entries.size());
    for (const auto& entry : entries) {
        triplets.emplace_back(entry.row, entry.col, entry.value);
    }

    Eigen::SparseMatrix<std::complex<double>> matrix(builder.nrows(), builder.ncols());
    matrix.setFromTriplets(triplets.begin(), triplets.end());
    matrix.makeCompressed();
    return matrix;
}
