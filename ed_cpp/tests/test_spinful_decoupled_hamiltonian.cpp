#include "Basis.hpp"
#include "DenseDiagonalization.hpp"
#include "HamiltonianTerms.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"
#include "SpinfulBasis.hpp"
#include "SpinfulDecoupledHamiltonian.hpp"
#include "SpinfulMomentumSector.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using Complex = std::complex<double>;
using Momentum = std::pair<int, int>;

bool close(double lhs, double rhs, double tol = 1e-10) {
    return std::abs(lhs - rhs) <= tol;
}

std::vector<OneBodyTerm> small_one_body_terms() {
    return {
        {0, 0, {0.10, 0.0}},
        {1, 1, {-0.20, 0.0}},
        {2, 2, {0.35, 0.0}},
        {3, 3, {-0.15, 0.0}},
        {4, 4, {0.25, 0.0}},
        {5, 5, {-0.05, 0.0}},
    };
}

std::vector<TwoBodyTerm> small_two_body_terms() {
    const Complex amp = {0.30, 0.20};
    return {
        {1, 4, 2, 3, amp},
        {3, 2, 4, 1, std::conj(amp)},
        {0, 5, 5, 0, {0.40, 0.0}},
    };
}

void assert_sorted_spectra_close(std::vector<double> lhs, std::vector<double> rhs) {
    std::sort(lhs.begin(), lhs.end());
    std::sort(rhs.begin(), rhs.end());
    assert(lhs.size() == rhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
        assert(close(lhs[i], rhs[i]));
    }
}

std::map<Momentum, std::vector<double>> spinless_sector_spectra(
    const FullBasis& basis,
    const std::vector<OneBodyTerm>& one_body_terms,
    const std::vector<TwoBodyTerm>& two_body_terms
) {
    std::map<Momentum, std::vector<double>> spectra;
    for (int K2 = 0; K2 < basis.N2(); ++K2) {
        for (int K1 = 0; K1 < basis.N1(); ++K1) {
            const MomentumSector sector(basis, K1, K2);
            const SectorHamiltonianBuilder builder(sector, basis.Norb());
            const auto matrix = builder.build_sparse(one_body_terms, two_body_terms);
            assert(matrix.nrows() == static_cast<int>(sector.size()));
            assert(matrix.ncols() == static_cast<int>(sector.size()));
            assert(max_hermiticity_error(to_eigen_dense_hermitian(matrix)) < 1e-12);
            spectra[{K1, K2}] = diagonalize_dense_hermitian(matrix).eigenvalues;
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
            const auto& up_eigs = spinless_spectra.at({up_K1, up_K2});
            const auto& down_eigs = spinless_spectra.at({down_K1, down_K2});
            for (const double up_e : up_eigs) {
                for (const double down_e : down_eigs) {
                    expected.push_back(up_e + down_e);
                }
            }
        }
    }
    return expected;
}

void test_product_spectrum_all_small_total_sectors() {
    const int N1 = 2;
    const int N2 = 3;
    const int Np = 2;
    const FullBasis spinless_basis(N1, N2, Np);
    const SpinfulBasis spinful_basis(N1, N2, Np, Np);
    const auto one_body_terms = small_one_body_terms();
    const auto two_body_terms = small_two_body_terms();
    const auto spinless_spectra =
        spinless_sector_spectra(spinless_basis, one_body_terms, two_body_terms);

    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const SpinfulMomentumSector sector(spinful_basis, K1, K2);
            const SpinfulDecoupledHamiltonian builder(sector, spinful_basis.Norb());
            const auto matrix = builder.build_sparse(one_body_terms, two_body_terms);

            assert(matrix.nrows() == static_cast<int>(sector.size()));
            assert(matrix.ncols() == static_cast<int>(sector.size()));
            assert(max_hermiticity_error(to_eigen_dense_hermitian(matrix)) < 1e-12);

            const auto actual = diagonalize_dense_hermitian(matrix).eigenvalues;
            const auto expected =
                expected_product_spectrum(spinless_spectra, N1, N2, K1, K2);
            assert_sorted_spectra_close(actual, expected);
        }
    }
}

void test_input_validation() {
    const SpinfulBasis basis(2, 3, 2, 2);
    const SpinfulMomentumSector sector(basis, 0, 0);

    try {
        SpinfulDecoupledHamiltonian bad(sector, 0);
        (void)bad;
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    const SpinfulDecoupledHamiltonian builder(sector, basis.Norb());

    try {
        (void)builder.build_sparse({{6, 0, {1.0, 0.0}}}, {});
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)builder.build_sparse({}, {{0, 1, 2, -1, {1.0, 0.0}}});
        assert(false);
    } catch (const std::invalid_argument&) {
    }
}

}  // namespace

int main() {
    test_product_spectrum_all_small_total_sectors();
    test_input_validation();
    return 0;
}
