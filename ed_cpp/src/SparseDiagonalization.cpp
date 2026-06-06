#include "SparseDiagonalization.hpp"

#include "DenseDiagonalization.hpp"
#include "SparseEigenMatrix.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#ifdef ED_USE_SPECTRA
#include <Spectra/HermEigsSolver.h>
#include <Spectra/MatOp/SparseHermMatProd.h>
#endif

namespace {

uint64_t key_for(int row, int col) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(row)) << 32) | static_cast<uint32_t>(col);
}

SparseEigenResult exact_small_result(const SparseMatrixBuilder& builder, int num_eigs) {
    const auto dense_result = diagonalize_dense_hermitian(builder, num_eigs);
    return {dense_result.eigenvalues, dense_result.eigenvectors, static_cast<int>(dense_result.eigenvalues.size()), 0, 0.0};
}

}  // namespace

double max_sparse_hermiticity_error(const SparseMatrixBuilder& builder) {
    if (builder.nrows() != builder.ncols()) {
        throw std::invalid_argument("Hermiticity check requires a square matrix");
    }
    const auto& entries = builder.entries();
    std::unordered_map<uint64_t, std::complex<double>> values;
    values.reserve(entries.size() * 2 + 1);
    for (const auto& entry : entries) {
        values[key_for(entry.row, entry.col)] += entry.value;
    }

    double max_error = 0.0;
    for (const auto& entry : entries) {
        const auto it = values.find(key_for(entry.col, entry.row));
        const std::complex<double> transpose = it == values.end() ? std::complex<double>{0.0, 0.0} : it->second;
        max_error = std::max(max_error, std::abs(entry.value - std::conj(transpose)));
    }
    for (const auto& item : values) {
        const int row = static_cast<int>(item.first >> 32);
        const int col = static_cast<int>(item.first & 0xffffffffu);
        if (values.find(key_for(col, row)) == values.end()) {
            max_error = std::max(max_error, std::abs(item.second));
        }
    }
    return max_error;
}

SparseEigenResult diagonalize_sparse_hermitian_lowest(
    const SparseMatrixBuilder& builder,
    int num_eigs,
    int ncv,
    int max_iter,
    double tolerance
) {
    if (builder.nrows() != builder.ncols()) {
        throw std::invalid_argument("sparse Hermitian diagonalization requires a square matrix");
    }
    if (num_eigs <= 0 || max_iter <= 0 || tolerance < 0.0) {
        throw std::invalid_argument("invalid sparse eigensolver parameters");
    }
    const double herm_error = max_sparse_hermiticity_error(builder);
    if (herm_error > 1e-9) {
        throw std::runtime_error("matrix is not Hermitian within sparse tolerance");
    }

    const int n = builder.nrows();
    if (n <= num_eigs || n <= 2) {
        return exact_small_result(builder, num_eigs);
    }
    if (ncv <= num_eigs) {
        throw std::invalid_argument("ncv must be greater than num_eigs");
    }

#ifndef ED_USE_SPECTRA
    (void)ncv;
    (void)max_iter;
    (void)tolerance;
    throw std::runtime_error("Spectra sparse backend was not enabled at build time");
#else
    const int adjusted_ncv = std::min(n, std::max(ncv, num_eigs + 1));
    if (adjusted_ncv <= num_eigs) {
        throw std::invalid_argument("ncv must be greater than num_eigs and no larger than matrix size");
    }

    auto sparse = to_eigen_sparse(builder);
    using OpType = Spectra::SparseHermMatProd<std::complex<double>>;
    OpType op(sparse);
    Spectra::HermEigsSolver<OpType> solver(op, num_eigs, adjusted_ncv);
    solver.init();
    const int nconv = static_cast<int>(
        solver.compute(Spectra::SortRule::SmallestAlge, max_iter, tolerance, Spectra::SortRule::SmallestAlge)
    );
    if (solver.info() != Spectra::CompInfo::Successful || nconv < num_eigs) {
        throw std::runtime_error("Spectra sparse Hermitian eigensolver did not converge");
    }

    const Eigen::VectorXd evals = solver.eigenvalues();
    const Eigen::MatrixXcd evecs = solver.eigenvectors();

    SparseEigenResult result;
    result.nconv = nconv;
    result.niter = static_cast<int>(solver.num_iterations());
    result.residual_norm_estimate = 0.0;
    result.eigenvalues.reserve(static_cast<size_t>(num_eigs));
    result.eigenvectors.reserve(static_cast<size_t>(num_eigs));

    for (int eig = 0; eig < num_eigs; ++eig) {
        result.eigenvalues.push_back(evals(eig));
        std::vector<std::complex<double>> vec;
        vec.reserve(static_cast<size_t>(n));
        for (int row = 0; row < n; ++row) {
            vec.push_back(evecs(row, eig));
        }
        result.eigenvectors.push_back(vec);
    }
    return result;
#endif
}
