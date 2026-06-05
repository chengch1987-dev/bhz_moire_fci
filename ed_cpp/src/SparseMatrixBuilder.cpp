#include "SparseMatrixBuilder.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

SparseMatrixBuilder::SparseMatrixBuilder(int nrows, int ncols)
    : nrows_(nrows), ncols_(ncols), finalized_(false) {
    if (nrows_ <= 0 || ncols_ <= 0) {
        throw std::invalid_argument("SparseMatrixBuilder dimensions must be positive");
    }
}

int SparseMatrixBuilder::nrows() const {
    return nrows_;
}

int SparseMatrixBuilder::ncols() const {
    return ncols_;
}

void SparseMatrixBuilder::add(int row, int col, std::complex<double> value) {
    if (finalized_) {
        throw std::runtime_error("cannot add matrix entries after finalize");
    }
    validate_indices(row, col);
    entries_.push_back({row, col, value});
}

void SparseMatrixBuilder::finalize(double drop_tolerance) {
    if (drop_tolerance < 0.0) {
        throw std::invalid_argument("drop_tolerance must be nonnegative");
    }

    std::sort(entries_.begin(), entries_.end(), [](const MatrixElement& lhs, const MatrixElement& rhs) {
        if (lhs.row != rhs.row) {
            return lhs.row < rhs.row;
        }
        return lhs.col < rhs.col;
    });

    std::vector<MatrixElement> compressed;
    compressed.reserve(entries_.size());

    for (const auto& entry : entries_) {
        if (!compressed.empty() && compressed.back().row == entry.row && compressed.back().col == entry.col) {
            compressed.back().value += entry.value;
            continue;
        }
        compressed.push_back(entry);
    }

    entries_.clear();
    entries_.reserve(compressed.size());
    for (const auto& entry : compressed) {
        if (std::abs(entry.value) > drop_tolerance) {
            entries_.push_back(entry);
        }
    }

    finalized_ = true;
}

const std::vector<MatrixElement>& SparseMatrixBuilder::entries() const {
    require_finalized();
    return entries_;
}

std::vector<std::complex<double>> SparseMatrixBuilder::to_dense_row_major() const {
    require_finalized();
    std::vector<std::complex<double>> dense(static_cast<size_t>(nrows_) * static_cast<size_t>(ncols_));
    for (const auto& entry : entries_) {
        dense[static_cast<size_t>(entry.row) * static_cast<size_t>(ncols_) + static_cast<size_t>(entry.col)] =
            entry.value;
    }
    return dense;
}

bool SparseMatrixBuilder::is_finalized() const {
    return finalized_;
}

void SparseMatrixBuilder::validate_indices(int row, int col) const {
    if (row < 0 || row >= nrows_ || col < 0 || col >= ncols_) {
        throw std::invalid_argument("matrix entry index is out of range");
    }
}

void SparseMatrixBuilder::require_finalized() const {
    if (!finalized_) {
        throw std::runtime_error("SparseMatrixBuilder must be finalized before reading entries");
    }
}
