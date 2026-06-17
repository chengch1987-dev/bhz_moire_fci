#include "DenseDiagonalization.hpp"
#include "HamiltonianTermInput.hpp"
#include "SpinfulBasis.hpp"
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
#include <string>
#include <vector>

namespace {

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

double max_matrix_difference(const Eigen::MatrixXcd& lhs, const Eigen::MatrixXcd& rhs) {
    assert(lhs.rows() == rhs.rows());
    assert(lhs.cols() == rhs.cols());
    double max_error = 0.0;
    for (Eigen::Index row = 0; row < lhs.rows(); ++row) {
        for (Eigen::Index col = 0; col < lhs.cols(); ++col) {
            max_error = std::max(max_error, std::abs(lhs(row, col) - rhs(row, col)));
        }
    }
    return max_error;
}

struct DirectDataMetrics {
    size_t direct_rows = 0;
    size_t spinful_dimension_sum = 0;
    size_t max_sector_dimension = 0;
    double max_direct_hermiticity_error = 0.0;
    double max_mapped_direct_difference = 0.0;
    double max_mapped_minus_half_direct_difference = 0.0;
};

DirectDataMetrics run_direct_data_comparison() {
    constexpr int N1 = 2;
    constexpr int N2 = 3;
    constexpr int Np = 2;
    constexpr int Norb = N1 * N2;
    const std::string prefix = "data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_2x3";

    const auto same_spin_terms = HamiltonianTermInput::read_two_body_csv(
        repo_path(prefix + "_two_body.csv"),
        Norb
    );
    const auto mapped_terms =
        hermitian_interspin_density_terms_from_projected_density_csv(same_spin_terms);
    const auto raw_direct_terms = read_interspin_density_transfer_csv(
        repo_path(prefix + "_interspin_ud.csv"),
        Norb
    );
    assert(!raw_direct_terms.empty());
    const auto direct_terms = hermitian_interspin_density_terms(raw_direct_terms);
    assert(!direct_terms.empty());

    DirectDataMetrics metrics;
    metrics.direct_rows = raw_direct_terms.size();
    const SpinfulBasis spinful_basis(N1, N2, Np, Np);
    assert(spinful_basis.size() == 225);

    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const SpinfulMomentumSector sector(spinful_basis, K1, K2);
            metrics.spinful_dimension_sum += sector.size();
            metrics.max_sector_dimension = std::max(metrics.max_sector_dimension, sector.size());

            const SpinfulInterspinHamiltonian builder(sector, Norb);
            const Eigen::MatrixXcd mapped =
                to_eigen_dense_hermitian(builder.build_sparse(mapped_terms));
            const Eigen::MatrixXcd direct =
                to_eigen_dense_hermitian(builder.build_sparse(direct_terms));

            const double direct_hermiticity = max_hermiticity_error(direct);
            metrics.max_direct_hermiticity_error =
                std::max(metrics.max_direct_hermiticity_error, direct_hermiticity);
            assert(direct_hermiticity < 1e-12);

            metrics.max_mapped_direct_difference = std::max(
                metrics.max_mapped_direct_difference,
                max_matrix_difference(mapped, direct)
            );
            metrics.max_mapped_minus_half_direct_difference = std::max(
                metrics.max_mapped_minus_half_direct_difference,
                max_matrix_difference(mapped, 0.5 * direct)
            );
            assert(metrics.max_mapped_minus_half_direct_difference < 1e-12);
        }
    }

    assert(metrics.spinful_dimension_sum == spinful_basis.size());
    return metrics;
}

}  // namespace

int main() {
    const DirectDataMetrics metrics = run_direct_data_comparison();
    std::cout << "spinful_interspin_direct_system=2x3_Nup2_Ndown2\n";
    std::cout << "direct_interspin_rows=" << metrics.direct_rows << "\n";
    std::cout << "spinful_dimension_sum=" << metrics.spinful_dimension_sum << "\n";
    std::cout << "max_sector_dimension=" << metrics.max_sector_dimension << "\n";
    std::cout << "max_direct_hermiticity_error=" << metrics.max_direct_hermiticity_error << "\n";
    std::cout << "max_mapped_direct_difference=" << metrics.max_mapped_direct_difference << "\n";
    std::cout << "max_mapped_minus_half_direct_difference=" << metrics.max_mapped_minus_half_direct_difference << "\n";
    return 0;
}
