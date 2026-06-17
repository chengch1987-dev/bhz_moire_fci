#include "Basis.hpp"
#include "Combinatorics.hpp"
#include "DenseDiagonalization.hpp"
#include "HamiltonianTermInput.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"
#include "SpinfulBasis.hpp"
#include "SpinfulDecoupledHamiltonian.hpp"
#include "SpinfulMomentumSector.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using Momentum = std::pair<int, int>;

struct BenchmarkMetrics {
    double max_hermiticity_error = 0.0;
    double max_product_spectrum_error = 0.0;
    size_t spinful_dimension_sum = 0;
    size_t max_sector_dimension = 0;
};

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

std::map<Momentum, std::vector<double>> build_spinless_realdata_spectra(
    const FullBasis& basis,
    const HamiltonianTermInput& terms,
    BenchmarkMetrics& metrics
) {
    std::map<Momentum, std::vector<double>> spectra;
    for (int K2 = 0; K2 < basis.N2(); ++K2) {
        for (int K1 = 0; K1 < basis.N1(); ++K1) {
            const MomentumSector sector(basis, K1, K2);
            const SectorHamiltonianBuilder builder(sector, basis.Norb());
            const auto matrix = builder.build_sparse(terms.one_body_terms, terms.two_body_terms);
            assert(matrix.nrows() == static_cast<int>(sector.size()));
            assert(matrix.ncols() == static_cast<int>(sector.size()));

            const double hermiticity_error = max_hermiticity_error(to_eigen_dense_hermitian(matrix));
            metrics.max_hermiticity_error =
                std::max(metrics.max_hermiticity_error, hermiticity_error);
            assert(hermiticity_error < 1e-12);

            spectra[{K1, K2}] = diagonalize_dense_hermitian(matrix, -1, 1e-12).eigenvalues;
        }
    }
    return spectra;
}

std::vector<double> expected_product_spectrum(
    const std::map<Momentum, std::vector<double>>& spinless_spectra,
    int N1,
    int N2,
    int total_K1,
    int total_K2
) {
    std::vector<double> expected;
    for (int up_K2 = 0; up_K2 < N2; ++up_K2) {
        for (int up_K1 = 0; up_K1 < N1; ++up_K1) {
            const int down_K1 = (total_K1 - up_K1 + N1) % N1;
            const int down_K2 = (total_K2 - up_K2 + N2) % N2;
            const auto& up_spectrum = spinless_spectra.at({up_K1, up_K2});
            const auto& down_spectrum = spinless_spectra.at({down_K1, down_K2});
            for (const double up_energy : up_spectrum) {
                for (const double down_energy : down_spectrum) {
                    expected.push_back(up_energy + down_energy);
                }
            }
        }
    }
    return expected;
}

BenchmarkMetrics run_realdata_product_benchmark() {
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
    assert(terms.one_body_terms.size() == 6);
    assert(terms.two_body_terms.size() == 180);

    BenchmarkMetrics metrics;
    const FullBasis spinless_basis(N1, N2, Np);
    const auto spinless_spectra =
        build_spinless_realdata_spectra(spinless_basis, terms, metrics);

    const SpinfulBasis spinful_basis(N1, N2, Np, Np);
    assert(spinful_basis.size() == binomial(Norb, Np) * binomial(Norb, Np));
    assert(spinful_basis.size() == 225);

    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const SpinfulMomentumSector sector(spinful_basis, K1, K2);
            metrics.spinful_dimension_sum += sector.size();
            metrics.max_sector_dimension = std::max(metrics.max_sector_dimension, sector.size());

            const SpinfulDecoupledHamiltonian builder(sector, Norb);
            const auto matrix = builder.build_sparse(terms.one_body_terms, terms.two_body_terms);
            assert(matrix.nrows() == static_cast<int>(sector.size()));
            assert(matrix.ncols() == static_cast<int>(sector.size()));

            const double hermiticity_error = max_hermiticity_error(to_eigen_dense_hermitian(matrix));
            metrics.max_hermiticity_error =
                std::max(metrics.max_hermiticity_error, hermiticity_error);
            assert(hermiticity_error < 1e-12);

            const auto actual = diagonalize_dense_hermitian(matrix, -1, 1e-12).eigenvalues;
            const auto expected = expected_product_spectrum(spinless_spectra, N1, N2, K1, K2);
            const double product_error = max_sorted_spectrum_error(actual, expected);
            metrics.max_product_spectrum_error =
                std::max(metrics.max_product_spectrum_error, product_error);
            assert(product_error < 1e-10);
        }
    }

    assert(metrics.spinful_dimension_sum == spinful_basis.size());
    return metrics;
}

}  // namespace

int main() {
    const BenchmarkMetrics metrics = run_realdata_product_benchmark();
    std::cout << "spinful_lambda0_realdata_system=2x3_Nup2_Ndown2\n";
    std::cout << "spinful_lambda0_realdata_loaded_qwz_projected_csv=1\n";
    std::cout << "spinful_lambda0_python_reference_spectra_available=0\n";
    std::cout << "spinful_dimension_sum=" << metrics.spinful_dimension_sum << "\n";
    std::cout << "max_sector_dimension=" << metrics.max_sector_dimension << "\n";
    std::cout << "max_hermiticity_error=" << metrics.max_hermiticity_error << "\n";
    std::cout << "max_product_spectrum_error=" << metrics.max_product_spectrum_error << "\n";
    return 0;
}
