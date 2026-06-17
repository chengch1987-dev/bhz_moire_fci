#include "DenseDiagonalization.hpp"
#include "HamiltonianTermInput.hpp"
#include "SpinfulBasis.hpp"
#include "SpinfulDecoupledHamiltonian.hpp"
#include "SpinfulInterspinHamiltonian.hpp"
#include "SpinfulMomentumSector.hpp"

#include <Eigen/Dense>

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Complex = std::complex<double>;

uint64_t bit(int p) {
    return uint64_t{1} << p;
}

Complex dense_get(const std::vector<Complex>& dense, int n, int row, int col) {
    assert(row >= 0 && row < n);
    assert(col >= 0 && col < n);
    return dense[static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(col)];
}

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

double max_dense_difference(const std::vector<Complex>& lhs, const std::vector<Complex>& rhs) {
    assert(lhs.size() == rhs.size());
    double max_error = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        max_error = std::max(max_error, std::abs(lhs[i] - rhs[i]));
    }
    return max_error;
}

std::vector<Complex> to_row_major_vector(const Eigen::MatrixXcd& matrix) {
    std::vector<Complex> values;
    values.reserve(static_cast<size_t>(matrix.rows() * matrix.cols()));
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
            values.push_back(matrix(row, col));
        }
    }
    return values;
}

Eigen::MatrixXcd dense_sum(const SparseMatrixBuilder& lhs, const SparseMatrixBuilder& rhs) {
    assert(lhs.nrows() == rhs.nrows());
    assert(lhs.ncols() == rhs.ncols());
    return to_eigen_dense_hermitian(lhs) + to_eigen_dense_hermitian(rhs);
}

void test_diagonal_density_term() {
    const SpinfulBasis basis(2, 2, 1, 1);
    const SpinfulMomentumSector sector(basis, 1, 1);
    const std::vector<InterspinDensityTransferTerm> terms = {
        {1, 1, 2, 2, {1.75, 0.0}},
    };

    const SpinfulInterspinHamiltonian builder(sector, basis.Norb());
    const auto matrix = builder.build_sparse(terms);
    const auto dense = matrix.to_dense_row_major();
    const int n = static_cast<int>(sector.size());

    const int occupied_index = sector.index_of({bit(1), bit(2)});
    assert(occupied_index >= 0);
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            const Complex expected = row == occupied_index && col == occupied_index ? Complex{1.75, 0.0} : Complex{0.0, 0.0};
            assert(std::abs(dense_get(dense, n, row, col) - expected) < 1e-12);
        }
    }
}

void test_offdiagonal_transfer_and_hermiticity() {
    const SpinfulBasis basis(2, 2, 1, 1);
    const SpinfulMomentumSector sector(basis, 1, 1);
    const Complex amplitude = {0.25, -0.40};
    const std::vector<InterspinDensityTransferTerm> terms = {
        {1, 0, 2, 3, amplitude},
        {0, 1, 3, 2, std::conj(amplitude)},
    };

    const SpinfulInterspinHamiltonian builder(sector, basis.Norb());
    const auto matrix = builder.build_sparse(terms);
    const auto dense = matrix.to_dense_row_major();
    const int n = static_cast<int>(sector.size());

    const int initial = sector.index_of({bit(0), bit(3)});
    const int final = sector.index_of({bit(1), bit(2)});
    assert(initial >= 0);
    assert(final >= 0);
    assert(std::abs(dense_get(dense, n, final, initial) - amplitude) < 1e-12);
    assert(std::abs(dense_get(dense, n, initial, final) - std::conj(amplitude)) < 1e-12);
    assert(max_hermiticity_error(to_eigen_dense_hermitian(matrix)) < 1e-12);
}

void test_input_validation() {
    const SpinfulBasis basis(2, 2, 1, 1);
    const SpinfulMomentumSector sector(basis, 0, 0);

    try {
        SpinfulInterspinHamiltonian bad(sector, 0);
        (void)bad;
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    const SpinfulInterspinHamiltonian builder(sector, basis.Norb());
    try {
        (void)builder.build_sparse({{4, 0, 1, 1, {1.0, 0.0}}});
        assert(false);
    } catch (const std::invalid_argument&) {
    }
}

struct RealDataMetrics {
    double max_interspin_hermiticity_error = 0.0;
    double max_lambda0_regression_error = 0.0;
    double max_lambda1_hermiticity_error = 0.0;
    double max_lambda1_eigen_abs = 0.0;
    size_t spinful_dimension_sum = 0;
    size_t max_sector_dimension = 0;
};

RealDataMetrics test_realdata_qwz_2x3() {
    constexpr int N1 = 2;
    constexpr int N2 = 3;
    constexpr int Np = 2;
    constexpr int Norb = N1 * N2;
    const std::string prefix = "data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_2x3";
    const auto terms = HamiltonianTermInput::read(
        repo_path(prefix + "_one_body.csv"),
        repo_path(prefix + "_two_body.csv"),
        Norb
    );
    const auto interspin_terms = hermitian_interspin_density_terms_from_projected_density_csv(terms.two_body_terms);
    assert(!interspin_terms.empty());

    RealDataMetrics metrics;
    const SpinfulBasis spinful_basis(N1, N2, Np, Np);
    assert(spinful_basis.size() == 225);

    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const SpinfulMomentumSector sector(spinful_basis, K1, K2);
            metrics.spinful_dimension_sum += sector.size();
            metrics.max_sector_dimension = std::max(metrics.max_sector_dimension, sector.size());

            const SpinfulDecoupledHamiltonian decoupled_builder(sector, Norb);
            const auto decoupled = decoupled_builder.build_sparse(terms.one_body_terms, terms.two_body_terms);

            const SpinfulInterspinHamiltonian interspin_builder(sector, Norb);
            const auto interspin = interspin_builder.build_sparse(interspin_terms, {1.0, 0.0});
            assert(interspin.nrows() == static_cast<int>(sector.size()));
            assert(interspin.ncols() == static_cast<int>(sector.size()));

            const double interspin_hermiticity = max_hermiticity_error(to_eigen_dense_hermitian(interspin));
            metrics.max_interspin_hermiticity_error =
                std::max(metrics.max_interspin_hermiticity_error, interspin_hermiticity);
            assert(interspin_hermiticity < 1e-12);

            const auto lambda0 = interspin_builder.build_sparse(interspin_terms, {0.0, 0.0});
            const double lambda0_error =
                max_dense_difference(decoupled.to_dense_row_major(), to_row_major_vector(dense_sum(decoupled, lambda0)));
            metrics.max_lambda0_regression_error =
                std::max(metrics.max_lambda0_regression_error, lambda0_error);
            assert(lambda0_error < 1e-12);

            const Eigen::MatrixXcd lambda1 = dense_sum(decoupled, interspin);
            const double lambda1_hermiticity = max_hermiticity_error(lambda1);
            metrics.max_lambda1_hermiticity_error =
                std::max(metrics.max_lambda1_hermiticity_error, lambda1_hermiticity);
            assert(lambda1_hermiticity < 1e-12);

            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> solver(lambda1, Eigen::EigenvaluesOnly);
            assert(solver.info() == Eigen::Success);
            for (Eigen::Index i = 0; i < solver.eigenvalues().size(); ++i) {
                const double value = solver.eigenvalues()(i);
                assert(std::isfinite(value));
                metrics.max_lambda1_eigen_abs = std::max(metrics.max_lambda1_eigen_abs, std::abs(value));
            }
        }
    }
    assert(metrics.spinful_dimension_sum == spinful_basis.size());
    return metrics;
}

}  // namespace

int main() {
    test_diagonal_density_term();
    test_offdiagonal_transfer_and_hermiticity();
    test_input_validation();
    const RealDataMetrics metrics = test_realdata_qwz_2x3();

    std::cout << "spinful_interspin_realdata_system=2x3_Nup2_Ndown2\n";
    std::cout << "spinful_interspin_realdata_loaded_qwz_projected_csv=1\n";
    std::cout << "spinful_interspin_csv_convention=hermitian_projected_density_transfer_from_same_spin_csv\n";
    std::cout << "spinful_dimension_sum=" << metrics.spinful_dimension_sum << "\n";
    std::cout << "max_sector_dimension=" << metrics.max_sector_dimension << "\n";
    std::cout << "max_interspin_hermiticity_error=" << metrics.max_interspin_hermiticity_error << "\n";
    std::cout << "max_lambda0_regression_error=" << metrics.max_lambda0_regression_error << "\n";
    std::cout << "max_lambda1_hermiticity_error=" << metrics.max_lambda1_hermiticity_error << "\n";
    std::cout << "max_lambda1_eigen_abs=" << metrics.max_lambda1_eigen_abs << "\n";
    return 0;
}
