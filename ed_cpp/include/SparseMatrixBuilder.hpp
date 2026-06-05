#pragma once

#include <complex>
#include <vector>

struct MatrixElement {
    int row;
    int col;
    std::complex<double> value;
};

class SparseMatrixBuilder {
public:
    SparseMatrixBuilder(int nrows, int ncols);

    int nrows() const;
    int ncols() const;

    void add(int row, int col, std::complex<double> value);

    void finalize(double drop_tolerance = 0.0);

    // Throws std::runtime_error unless finalize() has already been called.
    const std::vector<MatrixElement>& entries() const;

    // Throws std::runtime_error unless finalize() has already been called.
    std::vector<std::complex<double>> to_dense_row_major() const;

    bool is_finalized() const;

private:
    int nrows_;
    int ncols_;
    bool finalized_;
    std::vector<MatrixElement> entries_;

    void validate_indices(int row, int col) const;
    void require_finalized() const;
};
