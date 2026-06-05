#include "Basis.hpp"
#include "DenseDiagonalization.hpp"
#include "FermionOps.hpp"
#include "HamiltonianTerms.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"
#include "SparseMatrixBuilder.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

namespace {

using Complex = std::complex<double>;

bool close_double(double lhs, double rhs, double tol = 1e-10) {
    return std::abs(lhs - rhs) <= tol;
}

bool close_complex(Complex lhs, Complex rhs, double tol = 1e-10) {
    return std::abs(lhs - rhs) <= tol;
}

double eigenvector_norm(const std::vector<Complex>& vector) {
    double norm2 = 0.0;
    for (const auto& value : vector) {
        norm2 += std::norm(value);
    }
    return std::sqrt(norm2);
}

std::vector<OneBodyTerm> number_terms(const std::vector<double>& eps) {
    std::vector<OneBodyTerm> terms;
    for (int i = 0; i < static_cast<int>(eps.size()); ++i) {
        terms.push_back({i, i, {eps[static_cast<size_t>(i)], 0.0}});
    }
    return terms;
}

double number_energy(uint64_t state, const std::vector<double>& eps) {
    double energy = 0.0;
    for (int i = 0; i < static_cast<int>(eps.size()); ++i) {
        if (is_occupied(state, i)) {
            energy += eps[static_cast<size_t>(i)];
        }
    }
    return energy;
}

void assert_sorted(const std::vector<double>& values) {
    for (size_t i = 1; i < values.size(); ++i) {
        assert(values[i - 1] <= values[i] + 1e-12);
    }
}

void test_diagonal_matrix() {
    SparseMatrixBuilder builder(4, 4);
    builder.add(0, 0, {3.0, 0.0});
    builder.add(1, 1, {-1.0, 0.0});
    builder.add(2, 2, {2.0, 0.0});
    builder.add(3, 3, {0.5, 0.0});
    builder.finalize();

    const auto result = diagonalize_dense_hermitian(builder);
    const std::vector<double> expected = {-1.0, 0.5, 2.0, 3.0};
    assert(result.eigenvalues.size() == expected.size());
    assert_sorted(result.eigenvalues);
    for (size_t i = 0; i < expected.size(); ++i) {
        assert(close_double(result.eigenvalues[i], expected[i]));
    }

    const auto lowest_two = diagonalize_dense_hermitian(builder, 2);
    assert(lowest_two.eigenvalues.size() == 2);
    assert(close_double(lowest_two.eigenvalues[0], -1.0));
    assert(close_double(lowest_two.eigenvalues[1], 0.5));
}

void test_two_by_two_hermitian() {
    SparseMatrixBuilder builder(2, 2);
    builder.add(0, 0, {1.0, 0.0});
    builder.add(0, 1, {0.0, 1.0});
    builder.add(1, 0, {0.0, -1.0});
    builder.add(1, 1, {1.0, 0.0});
    builder.finalize();

    const Eigen::MatrixXcd H = to_eigen_dense_hermitian(builder);
    assert(close_double(max_hermiticity_error(H), 0.0));

    const auto result = diagonalize_dense_hermitian(builder);
    assert(result.eigenvalues.size() == 2);
    assert(close_double(result.eigenvalues[0], 0.0));
    assert(close_double(result.eigenvalues[1], 2.0));
}

void test_non_hermitian_rejection() {
    SparseMatrixBuilder builder(2, 2);
    builder.add(0, 1, {1.0, 0.0});
    builder.finalize();

    try {
        (void)diagonalize_dense_hermitian(builder);
        assert(false);
    } catch (const std::runtime_error&) {
    }
}

void test_number_operator_hamiltonian() {
    const int N1 = 3;
    const int N2 = 2;
    const int Ne = 2;
    const int Norb = N1 * N2;
    const std::vector<double> eps = {0.5, -1.0, 2.0, 0.25, -0.75, 1.5};
    const FullBasis basis(N1, N2, Ne);
    const MomentumSector sector(basis, 1, 1);
    const SectorHamiltonianBuilder builder(sector, Norb);
    const auto matrix = builder.build_sparse(number_terms(eps), {});

    std::vector<double> expected;
    for (const uint64_t state : sector.states()) {
        expected.push_back(number_energy(state, eps));
    }
    std::sort(expected.begin(), expected.end());

    const auto result = diagonalize_dense_hermitian(matrix);
    assert(result.eigenvalues.size() == expected.size());
    assert_sorted(result.eigenvalues);
    for (size_t i = 0; i < expected.size(); ++i) {
        assert(close_double(result.eigenvalues[i], expected[i]));
    }
}

void test_artificial_hopping_hermitian() {
    const int N1 = 3;
    const int N2 = 2;
    const int Ne = 2;
    const int Norb = N1 * N2;
    const FullBasis basis(N1, N2, Ne);
    const MomentumSector sector(basis, 1, 1);
    const Complex h = {0.4, -0.2};
    const std::vector<OneBodyTerm> terms = {
        {1, 0, h},
        {0, 1, std::conj(h)},
    };

    const SectorHamiltonianBuilder builder(sector, Norb);
    const auto matrix = builder.build_sparse(terms, {});
    const Eigen::MatrixXcd H = to_eigen_dense_hermitian(matrix);
    assert(max_hermiticity_error(H) < 1e-12);

    const auto result = diagonalize_dense_hermitian(matrix);
    assert_sorted(result.eigenvalues);
    for (const double eigenvalue : result.eigenvalues) {
        assert(std::isfinite(eigenvalue));
    }
}

void test_eigenvector_normalization() {
    SparseMatrixBuilder builder(3, 3);
    builder.add(0, 0, {2.0, 0.0});
    builder.add(1, 1, {-1.0, 0.0});
    builder.add(2, 2, {0.25, 0.0});
    builder.add(0, 2, {0.5, 0.5});
    builder.add(2, 0, {0.5, -0.5});
    builder.finalize();

    const auto result = diagonalize_dense_hermitian(builder);
    assert(result.eigenvectors.size() == 3);
    for (const auto& eigenvector : result.eigenvectors) {
        assert(close_double(eigenvector_norm(eigenvector), 1.0));
    }
}

void test_dense_conversion_exact_entries() {
    SparseMatrixBuilder builder(2, 2);
    builder.add(0, 1, {1.0, 2.0});
    builder.finalize();

    const Eigen::MatrixXcd H = to_eigen_dense_hermitian(builder);
    assert(close_complex(H(0, 1), {1.0, 2.0}));
    assert(close_complex(H(1, 0), {0.0, 0.0}));
}

}  // namespace

int main() {
    test_diagonal_matrix();
    test_two_by_two_hermitian();
    test_non_hermitian_rejection();
    test_number_operator_hamiltonian();
    test_artificial_hopping_hermitian();
    test_eigenvector_normalization();
    test_dense_conversion_exact_entries();
    return 0;
}
