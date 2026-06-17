#include "Basis.hpp"
#include "DenseDiagonalization.hpp"
#include "HamiltonianTermInput.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"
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
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int N1 = 2;
constexpr int N2 = 3;
constexpr int Np = 2;
constexpr int Norb = N1 * N2;
using Momentum = std::pair<int, int>;

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

double max_sorted_spectrum_error(std::vector<double> actual, std::vector<double> expected) {
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    assert(actual.size() == expected.size());
    double max_error = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        max_error = std::max(max_error, std::abs(actual[i] - expected[i]));
    }
    return max_error;
}

std::map<Momentum, std::vector<double>> spinless_spectra(const HamiltonianTermInput& terms) {
    const FullBasis basis(N1, N2, Np);
    std::map<Momentum, std::vector<double>> spectra;
    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const MomentumSector sector(basis, K1, K2);
            const SectorHamiltonianBuilder builder(sector, Norb);
            spectra[{K1, K2}] =
                diagonalize_dense_hermitian(builder.build_sparse(terms.one_body_terms, terms.two_body_terms), -1, 1e-12)
                    .eigenvalues;
        }
    }
    return spectra;
}

std::vector<double> product_spectrum(
    const std::map<Momentum, std::vector<double>>& spectra,
    int total_K1,
    int total_K2
) {
    std::vector<double> expected;
    for (int up_K2 = 0; up_K2 < N2; ++up_K2) {
        for (int up_K1 = 0; up_K1 < N1; ++up_K1) {
            const int down_K1 = (total_K1 - up_K1 + N1) % N1;
            const int down_K2 = (total_K2 - up_K2 + N2) % N2;
            for (const double up : spectra.at({up_K1, up_K2})) {
                for (const double down : spectra.at({down_K1, down_K2})) {
                    expected.push_back(up + down);
                }
            }
        }
    }
    return expected;
}

std::vector<double> diagonalize_checked(const Eigen::MatrixXcd& H) {
    assert(max_hermiticity_error(H) < 1e-12);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> solver(H, Eigen::EigenvaluesOnly);
    assert(solver.info() == Eigen::Success);
    std::vector<double> eigenvalues;
    for (Eigen::Index i = 0; i < solver.eigenvalues().size(); ++i) {
        const double value = solver.eigenvalues()(i);
        assert(std::isfinite(value));
        eigenvalues.push_back(value);
    }
    return eigenvalues;
}

void test_selected_sectors() {
    const std::string prefix = "data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_2x3";
    const auto same_spin_terms = HamiltonianTermInput::read(
        repo_path(prefix + "_one_body.csv"),
        repo_path(prefix + "_two_body.csv"),
        Norb
    );
    const auto interspin_terms = hermitian_interspin_density_terms(
        read_interspin_density_transfer_csv(repo_path(prefix + "_interspin_ud.csv"), Norb)
    );
    const auto expected_spinless = spinless_spectra(same_spin_terms);
    const SpinfulBasis spinful_basis(N1, N2, Np, Np);

    for (const auto sector_momentum : {Momentum{0, 0}, Momentum{1, 2}}) {
        const SpinfulMomentumSector sector(spinful_basis, sector_momentum.first, sector_momentum.second);
        const SpinfulDecoupledHamiltonian decoupled_builder(sector, Norb);
        const Eigen::MatrixXcd Hdec = to_eigen_dense_hermitian(
            decoupled_builder.build_sparse(same_spin_terms.one_body_terms, same_spin_terms.two_body_terms)
        );
        const SpinfulInterspinHamiltonian interspin_builder(sector, Norb);
        const Eigen::MatrixXcd Hud = to_eigen_dense_hermitian(interspin_builder.build_sparse(interspin_terms));
        assert(Hdec.rows() == static_cast<Eigen::Index>(sector.size()));
        assert(Hud.rows() == static_cast<Eigen::Index>(sector.size()));

        const auto lambda0_eigs = diagonalize_checked(Hdec);
        const auto expected = product_spectrum(expected_spinless, sector_momentum.first, sector_momentum.second);
        assert(max_sorted_spectrum_error(lambda0_eigs, expected) < 1e-10);

        const auto lambda1_eigs = diagonalize_checked(Hdec + Hud);
        assert(lambda1_eigs.size() == lambda0_eigs.size());
    }
}

}  // namespace

int main() {
    test_selected_sectors();
    return 0;
}
