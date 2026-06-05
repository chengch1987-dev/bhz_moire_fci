#include "SparseMatrixBuilder.hpp"

#include <cassert>
#include <complex>
#include <stdexcept>
#include <vector>

namespace {

std::complex<double> dense_get(
    const std::vector<std::complex<double>>& dense,
    int nrows,
    int ncols,
    int row,
    int col
) {
    assert(row >= 0 && row < nrows);
    assert(col >= 0 && col < ncols);
    assert(dense.size() == static_cast<size_t>(nrows) * static_cast<size_t>(ncols));
    return dense[static_cast<size_t>(row) * static_cast<size_t>(ncols) + static_cast<size_t>(col)];
}

bool close_complex(std::complex<double> lhs, std::complex<double> rhs, double tol = 1e-12) {
    return std::abs(lhs - rhs) <= tol;
}

void test_constructor_dimensions() {
    const SparseMatrixBuilder builder(3, 4);
    assert(builder.nrows() == 3);
    assert(builder.ncols() == 4);
    assert(!builder.is_finalized());

    try {
        SparseMatrixBuilder bad(0, 4);
        (void)bad;
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        SparseMatrixBuilder bad(3, -1);
        (void)bad;
        assert(false);
    } catch (const std::invalid_argument&) {
    }
}

void test_add_and_dense_conversion() {
    SparseMatrixBuilder builder(3, 3);
    builder.add(0, 0, {1.0, 0.0});
    builder.add(1, 2, {2.5, -0.5});
    builder.add(2, 1, {-3.0, 4.0});
    builder.finalize();

    const auto dense = builder.to_dense_row_major();
    assert(dense.size() == 9);
    assert(close_complex(dense_get(dense, 3, 3, 0, 0), {1.0, 0.0}));
    assert(close_complex(dense_get(dense, 3, 3, 1, 2), {2.5, -0.5}));
    assert(close_complex(dense_get(dense, 3, 3, 2, 1), {-3.0, 4.0}));
    assert(close_complex(dense_get(dense, 3, 3, 0, 1), {0.0, 0.0}));
}

void test_duplicate_compression() {
    SparseMatrixBuilder builder(2, 2);
    builder.add(1, 0, {1.0, 2.0});
    builder.add(1, 0, {3.0, -1.0});
    builder.add(0, 1, {5.0, 0.0});
    builder.finalize();

    const auto& entries = builder.entries();
    assert(entries.size() == 2);
    assert(entries[1].row == 1);
    assert(entries[1].col == 0);
    assert(close_complex(entries[1].value, {4.0, 1.0}));
}

void test_sorting() {
    SparseMatrixBuilder builder(4, 4);
    builder.add(3, 0, {1.0, 0.0});
    builder.add(0, 3, {1.0, 0.0});
    builder.add(0, 1, {1.0, 0.0});
    builder.add(2, 2, {1.0, 0.0});
    builder.finalize();

    const auto& entries = builder.entries();
    for (size_t i = 1; i < entries.size(); ++i) {
        const auto& prev = entries[i - 1];
        const auto& curr = entries[i];
        assert(prev.row < curr.row || (prev.row == curr.row && prev.col < curr.col));
    }
    assert(entries.front().row == 0);
    assert(entries.front().col == 1);
    assert(entries.back().row == 3);
    assert(entries.back().col == 0);
}

void test_drop_tolerance() {
    SparseMatrixBuilder builder(3, 3);
    builder.add(0, 0, {1.0, 0.0});
    builder.add(0, 0, {-1.0, 0.0});
    builder.add(1, 1, {1.0e-4, 0.0});
    builder.add(2, 2, {1.0e-2, 1.0e-2});
    builder.finalize(1.0e-3);

    const auto& entries = builder.entries();
    assert(entries.size() == 1);
    assert(entries[0].row == 2);
    assert(entries[0].col == 2);
    assert(close_complex(entries[0].value, {1.0e-2, 1.0e-2}));
}

void test_error_behavior() {
    SparseMatrixBuilder builder(2, 2);

    try {
        builder.add(-1, 0, {1.0, 0.0});
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        builder.add(0, 2, {1.0, 0.0});
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)builder.entries();
        assert(false);
    } catch (const std::runtime_error&) {
    }

    try {
        (void)builder.to_dense_row_major();
        assert(false);
    } catch (const std::runtime_error&) {
    }

    builder.add(0, 0, {1.0, 0.0});
    builder.finalize();

    try {
        builder.add(1, 1, {2.0, 0.0});
        assert(false);
    } catch (const std::runtime_error&) {
    }
}

void test_complex_values() {
    SparseMatrixBuilder builder(2, 3);
    builder.add(0, 2, {0.25, -1.5});
    builder.add(1, 1, {-2.0, 3.25});
    builder.finalize();

    const auto dense = builder.to_dense_row_major();
    assert(close_complex(dense_get(dense, 2, 3, 0, 2), {0.25, -1.5}));
    assert(close_complex(dense_get(dense, 2, 3, 1, 1), {-2.0, 3.25}));
}

}  // namespace

int main() {
    test_constructor_dimensions();
    test_add_and_dense_conversion();
    test_duplicate_compression();
    test_sorting();
    test_drop_tolerance();
    test_error_behavior();
    test_complex_values();
    return 0;
}
