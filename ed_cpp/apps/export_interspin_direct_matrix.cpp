#include "DenseDiagonalization.hpp"
#include "SpinfulBasis.hpp"
#include "SpinfulInterspinHamiltonian.hpp"
#include "SpinfulMomentumSector.hpp"

#include <Eigen/Dense>

#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

constexpr int N1 = 2;
constexpr int N2 = 3;
constexpr int Nup = 2;
constexpr int Ndown = 2;
constexpr int Norb = N1 * N2;

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

Eigen::MatrixXcd build_full_matrix() {
    const SpinfulBasis basis(N1, N2, Nup, Ndown);
    std::unordered_map<SpinfulState, int, SpinfulStateHash> global_index;
    global_index.reserve(basis.size() * 2 + 1);
    for (size_t idx = 0; idx < basis.states().size(); ++idx) {
        global_index.emplace(basis.states()[idx].state, static_cast<int>(idx));
    }

    const auto raw_terms = read_interspin_density_transfer_csv(
        repo_path("data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_2x3_interspin_ud.csv"),
        Norb
    );
    const auto terms = hermitian_interspin_density_terms(raw_terms);

    Eigen::MatrixXcd full = Eigen::MatrixXcd::Zero(
        static_cast<Eigen::Index>(basis.size()),
        static_cast<Eigen::Index>(basis.size())
    );

    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const SpinfulMomentumSector sector(basis, K1, K2);
            const SpinfulInterspinHamiltonian builder(sector, Norb);
            const Eigen::MatrixXcd block = to_eigen_dense_hermitian(builder.build_sparse(terms));
            for (size_t local_row = 0; local_row < sector.states().size(); ++local_row) {
                const int global_row = global_index.at(sector.states()[local_row]);
                for (size_t local_col = 0; local_col < sector.states().size(); ++local_col) {
                    const int global_col = global_index.at(sector.states()[local_col]);
                    full(global_row, global_col) = block(
                        static_cast<Eigen::Index>(local_row),
                        static_cast<Eigen::Index>(local_col)
                    );
                }
            }
        }
    }
    return full;
}

void write_dense_matrix_csv(const Eigen::MatrixXcd& matrix, const std::string& path) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("failed to open output matrix CSV: " + path);
    }
    output << "# system=2x3_Nup2_Ndown2\n";
    output << "# basis_order=SpinfulBasis global order: up FullBasis order outer, down FullBasis order inner\n";
    output << "# convention=direct interspin rows hermitian-completed in C++\n";
    output << "row,col,re,im\n";
    output << std::setprecision(17);
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
            output << row << "," << col << ","
                   << matrix(row, col).real() << ","
                   << matrix(row, col).imag() << "\n";
        }
    }
}

size_t count_nonzero(const Eigen::MatrixXcd& matrix, double tolerance) {
    size_t count = 0;
    for (Eigen::Index row = 0; row < matrix.rows(); ++row) {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col) {
            if (std::abs(matrix(row, col)) > tolerance) {
                ++count;
            }
        }
    }
    return count;
}

}  // namespace

int main() {
    const Eigen::MatrixXcd matrix = build_full_matrix();
    const std::string output_path = repo_path(
        "analysis/interspin_convention_audit/interspin_direct_cpp_matrix_2x3.csv"
    );
    write_dense_matrix_csv(matrix, output_path);

    std::cout << "output=" << output_path << "\n";
    std::cout << "dimension=" << matrix.rows() << "\n";
    std::cout << "nonzero_entries=" << count_nonzero(matrix, 1e-14) << "\n";
    std::cout << "hermiticity_error=" << max_hermiticity_error(matrix) << "\n";
    return 0;
}
