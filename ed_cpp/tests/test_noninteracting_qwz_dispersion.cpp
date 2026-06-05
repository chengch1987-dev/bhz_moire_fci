#include "Basis.hpp"
#include "DenseDiagonalization.hpp"
#include "DispersionInput.hpp"
#include "FermionOps.hpp"
#include "HamiltonianTerms.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Complex = std::complex<double>;

double g_max_mismatch = 0.0;

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

bool close_double(double lhs, double rhs, double tol = 1e-10) {
    return std::abs(lhs - rhs) <= tol;
}

double update_mismatch(double lhs, double rhs) {
    const double mismatch = std::abs(lhs - rhs);
    g_max_mismatch = std::max(g_max_mismatch, mismatch);
    return mismatch;
}

std::vector<OneBodyTerm> kinetic_terms(const std::vector<double>& energies) {
    std::vector<OneBodyTerm> terms;
    terms.reserve(energies.size());
    for (int i = 0; i < static_cast<int>(energies.size()); ++i) {
        terms.push_back({i, i, {energies[static_cast<size_t>(i)], 0.0}});
    }
    return terms;
}

double occupation_energy(uint64_t state, const std::vector<double>& energies) {
    double energy = 0.0;
    for (int i = 0; i < static_cast<int>(energies.size()); ++i) {
        if (is_occupied(state, i)) {
            energy += energies[static_cast<size_t>(i)];
        }
    }
    return energy;
}

std::vector<double> all_combination_energies(const FullBasis& basis, const std::vector<double>& energies) {
    std::vector<double> result;
    result.reserve(basis.size());
    for (const auto& info : basis.states()) {
        result.push_back(occupation_energy(info.state, energies));
    }
    std::sort(result.begin(), result.end());
    return result;
}

void assert_diagonal_matrix(const std::vector<Complex>& dense, int n, double tol) {
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            const Complex value = dense[static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(col)];
            if (row == col) {
                assert(std::abs(value.imag()) < tol);
            } else {
                assert(std::abs(value) < tol);
            }
        }
    }
}

void check_noninteracting_file(const std::string& relative_path, int expected_N1, int expected_N2, int Ne) {
    const DispersionInput input = DispersionInput::read_csv(repo_path(relative_path));
    assert(input.N1() == expected_N1);
    assert(input.N2() == expected_N2);
    assert(input.Norb() == expected_N1 * expected_N2);

    const std::vector<double> energies = input.energies();
    const std::vector<OneBodyTerm> terms = kinetic_terms(energies);
    const FullBasis basis(input.N1(), input.N2(), Ne);

    size_t sector_state_count = 0;
    std::vector<double> energies_from_sectors;
    energies_from_sectors.reserve(basis.size());

    for (int K2 = 0; K2 < input.N2(); ++K2) {
        for (int K1 = 0; K1 < input.N1(); ++K1) {
            const MomentumSector sector(basis, K1, K2);
            sector_state_count += sector.size();
            if (sector.size() == 0) {
                continue;
            }

            const SectorHamiltonianBuilder builder(sector, input.Norb());
            const auto sparse = builder.build_sparse(terms, {});
            const auto dense = sparse.to_dense_row_major();
            const int n = static_cast<int>(sector.size());
            assert_diagonal_matrix(dense, n, 1e-12);

            std::vector<double> direct;
            direct.reserve(sector.size());
            for (const uint64_t state : sector.states()) {
                const double energy = occupation_energy(state, energies);
                direct.push_back(energy);
                energies_from_sectors.push_back(energy);
            }
            std::sort(direct.begin(), direct.end());

            const auto result = diagonalize_dense_hermitian(sparse);
            assert(result.eigenvalues.size() == direct.size());
            for (size_t i = 0; i < direct.size(); ++i) {
                assert(update_mismatch(result.eigenvalues[i], direct[i]) < 1e-10);
            }
        }
    }

    assert(sector_state_count == basis.size());
    std::sort(energies_from_sectors.begin(), energies_from_sectors.end());
    const auto direct_all = all_combination_energies(basis, energies);
    assert(energies_from_sectors.size() == direct_all.size());
    for (size_t i = 0; i < direct_all.size(); ++i) {
        assert(update_mismatch(energies_from_sectors[i], direct_all[i]) < 1e-12);
    }
}

void check_lowest_filling_energy_for_multiple_Ne(const std::string& relative_path, int expected_N1, int expected_N2) {
    const DispersionInput input = DispersionInput::read_csv(repo_path(relative_path));
    assert(input.N1() == expected_N1);
    assert(input.N2() == expected_N2);

    const std::vector<double> energies = input.energies();
    std::vector<double> sorted_single_particle = energies;
    std::sort(sorted_single_particle.begin(), sorted_single_particle.end());

    for (int Ne = 0; Ne <= 5; ++Ne) {
        const std::vector<OneBodyTerm> terms = kinetic_terms(energies);
        const FullBasis basis(input.N1(), input.N2(), Ne);

        bool found_state = false;
        double lowest_ed_energy = 0.0;
        for (int K2 = 0; K2 < input.N2(); ++K2) {
            for (int K1 = 0; K1 < input.N1(); ++K1) {
                const MomentumSector sector(basis, K1, K2);
                if (sector.size() == 0) {
                    continue;
                }
                const SectorHamiltonianBuilder builder(sector, input.Norb());
                const auto sparse = builder.build_sparse(terms, {});
                const auto result = diagonalize_dense_hermitian(sparse, 1);
                assert(result.eigenvalues.size() == 1);
                if (!found_state || result.eigenvalues[0] < lowest_ed_energy) {
                    found_state = true;
                    lowest_ed_energy = result.eigenvalues[0];
                }
            }
        }

        assert(found_state);
        double direct_filling_energy = 0.0;
        for (int i = 0; i < Ne; ++i) {
            direct_filling_energy += sorted_single_particle[static_cast<size_t>(i)];
        }
        assert(update_mismatch(lowest_ed_energy, direct_filling_energy) < 1e-10);
    }
}

void test_dispersion_reader_validation() {
    const auto input = DispersionInput::read_csv(
        repo_path("data/ed_inputs/qwz_m-1p3_aM8_V0p85_b83_N1xN2_3x4.csv")
    );
    assert(input.N1() == 3);
    assert(input.N2() == 4);
    assert(input.Norb() == 12);
    assert(input.points().size() == 12);
    for (const auto& point : input.points()) {
        assert(point.index == point.k1 + input.N1() * point.k2);
        assert(std::isfinite(point.energy));
    }
}

void test_malformed_file_rejected() {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "bad_qwz_dispersion_for_ed.csv";
    {
        std::ofstream output(path);
        output << "# N1=2\n";
        output << "# N2=2\n";
        output << "index,k1,k2,kx,ky,energy\n";
        output << "0,0,0,0,0,1.0\n";
        output << "2,1,0,0,0,2.0\n";
        output << "2,0,1,0,0,3.0\n";
        output << "3,1,1,0,0,4.0\n";
    }

    try {
        (void)DispersionInput::read_csv(path.string());
        assert(false);
    } catch (const std::runtime_error&) {
    }
}

}  // namespace

int main() {
    test_dispersion_reader_validation();
    test_malformed_file_rejected();
    check_noninteracting_file("data/ed_inputs/qwz_m-1p3_aM8_V0p85_b83_N1xN2_3x4.csv", 3, 4, 4);
    check_noninteracting_file("data/ed_inputs/qwz_m-1p3_aM8_V0p85_b83_N1xN2_3x5.csv", 3, 5, 5);
    check_lowest_filling_energy_for_multiple_Ne(
        "data/ed_inputs/qwz_m-1p3_aM8_V0p85_b83_N1xN2_3x4.csv",
        3,
        4
    );
    std::cout << "max_ed_direct_mismatch=" << g_max_mismatch << "\n";
    return 0;
}
