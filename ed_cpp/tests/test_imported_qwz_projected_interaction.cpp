#include "Basis.hpp"
#include "Combinatorics.hpp"
#include "DenseDiagonalization.hpp"
#include "HamiltonianTermInput.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"

#include <cassert>
#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

double g_max_hermiticity_error = 0.0;

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

int read_summary_int(const std::string& path, const std::string& key) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open summary file");
    }
    std::string line;
    while (std::getline(input, line)) {
        const std::string prefix = key + "=";
        if (line.rfind(prefix, 0) == 0) {
            return std::stoi(line.substr(prefix.size()));
        }
    }
    throw std::runtime_error("summary key not found: " + key);
}

void test_imported_projected_terms_are_hermitian_by_sector() {
    const int N1 = 3;
    const int N2 = 4;
    const int Ne = 4;
    const int Norb = N1 * N2;
    const std::string prefix = "data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x4";
    const auto terms = HamiltonianTermInput::read(
        repo_path(prefix + "_one_body.csv"),
        repo_path(prefix + "_two_body.csv"),
        Norb
    );
    assert(terms.one_body_terms.size() == 12);
    assert(terms.two_body_terms.size() == static_cast<size_t>(read_summary_int(repo_path(prefix + "_summary.txt"), "two_body_terms")));
    assert(!terms.two_body_terms.empty());

    const FullBasis basis(N1, N2, Ne);
    size_t sector_dimension_sum = 0;
    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const MomentumSector sector(basis, K1, K2);
            sector_dimension_sum += sector.size();
            if (sector.size() == 0) {
                continue;
            }

            const SectorHamiltonianBuilder builder(sector, Norb);
            const auto sparse = builder.build_sparse(terms.one_body_terms, terms.two_body_terms);
            const Eigen::MatrixXcd H = to_eigen_dense_hermitian(sparse);
            const double error = max_hermiticity_error(H);
            g_max_hermiticity_error = std::max(g_max_hermiticity_error, error);
            assert(error < 1e-9);

            const auto result = diagonalize_dense_hermitian(sparse, -1, 1e-9);
            assert(result.eigenvalues.size() == sector.size());
            for (const double value : result.eigenvalues) {
                assert(std::isfinite(value));
            }
        }
    }

    assert(sector_dimension_sum == binomial(Norb, Ne));
}

}  // namespace

int main() {
    test_imported_projected_terms_are_hermitian_by_sector();
    std::cout << "max_many_body_hermiticity_error=" << g_max_hermiticity_error << "\n";
    return 0;
}
