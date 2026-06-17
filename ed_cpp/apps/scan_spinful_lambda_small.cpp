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

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr int N1 = 2;
constexpr int N2 = 3;
constexpr int Np = 2;
constexpr int Norb = N1 * N2;
const std::vector<double> Lambdas = {0.0, 0.25, 0.5, 1.0};

using Momentum = std::pair<int, int>;

struct SectorLevel {
    double lambda;
    int K1;
    int K2;
    int level_index;
    double energy;
};

struct ScanMetrics {
    size_t total_momentum_sectors = 0;
    size_t max_sector_dimension = 0;
    double max_hermiticity_error = 0.0;
    double max_imaginary_part = 0.0;
    double max_lambda0_product_error = 0.0;
    std::map<double, std::vector<SectorLevel>> levels_by_lambda;
};

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

double max_sorted_spectrum_error(std::vector<double> actual, std::vector<double> expected) {
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    if (actual.size() != expected.size()) {
        throw std::runtime_error("spectrum sizes do not match");
    }
    double max_error = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        max_error = std::max(max_error, std::abs(actual[i] - expected[i]));
    }
    return max_error;
}

std::map<Momentum, std::vector<double>> build_spinless_spectra(const HamiltonianTermInput& terms) {
    const FullBasis basis(N1, N2, Np);
    std::map<Momentum, std::vector<double>> spectra;
    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const MomentumSector sector(basis, K1, K2);
            const SectorHamiltonianBuilder builder(sector, Norb);
            const auto matrix = builder.build_sparse(terms.one_body_terms, terms.two_body_terms);
            spectra[{K1, K2}] = diagonalize_dense_hermitian(matrix, -1, 1e-12).eigenvalues;
        }
    }
    return spectra;
}

std::vector<double> expected_product_spectrum(
    const std::map<Momentum, std::vector<double>>& spinless_spectra,
    int total_K1,
    int total_K2
) {
    std::vector<double> expected;
    for (int up_K2 = 0; up_K2 < N2; ++up_K2) {
        for (int up_K1 = 0; up_K1 < N1; ++up_K1) {
            const int down_K1 = (total_K1 - up_K1 + N1) % N1;
            const int down_K2 = (total_K2 - up_K2 + N2) % N2;
            const auto& up = spinless_spectra.at({up_K1, up_K2});
            const auto& down = spinless_spectra.at({down_K1, down_K2});
            for (const double up_energy : up) {
                for (const double down_energy : down) {
                    expected.push_back(up_energy + down_energy);
                }
            }
        }
    }
    return expected;
}

std::vector<double> diagonalize_checked(const Eigen::MatrixXcd& matrix, ScanMetrics& metrics) {
    const double hermiticity_error = max_hermiticity_error(matrix);
    metrics.max_hermiticity_error = std::max(metrics.max_hermiticity_error, hermiticity_error);
    if (hermiticity_error > 1e-12) {
        throw std::runtime_error("combined lambda Hamiltonian is not Hermitian");
    }

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> solver(matrix, Eigen::EigenvaluesOnly);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Eigen dense self-adjoint diagonalization failed");
    }

    std::vector<double> eigenvalues;
    eigenvalues.reserve(static_cast<size_t>(solver.eigenvalues().size()));
    for (Eigen::Index i = 0; i < solver.eigenvalues().size(); ++i) {
        const double value = solver.eigenvalues()(i);
        if (!std::isfinite(value)) {
            throw std::runtime_error("non-finite eigenvalue in lambda scan");
        }
        eigenvalues.push_back(value);
    }
    metrics.max_imaginary_part = std::max(metrics.max_imaginary_part, 0.0);
    return eigenvalues;
}

ScanMetrics run_scan() {
    const std::string prefix = "data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_2x3";
    const auto same_spin_terms = HamiltonianTermInput::read(
        repo_path(prefix + "_one_body.csv"),
        repo_path(prefix + "_two_body.csv"),
        Norb
    );
    const auto raw_interspin_terms = read_interspin_density_transfer_csv(
        repo_path(prefix + "_interspin_ud.csv"),
        Norb
    );
    const auto interspin_terms = hermitian_interspin_density_terms(raw_interspin_terms);
    const auto spinless_spectra = build_spinless_spectra(same_spin_terms);

    ScanMetrics metrics;
    const SpinfulBasis spinful_basis(N1, N2, Np, Np);
    if (spinful_basis.size() != 225) {
        throw std::runtime_error("unexpected spinful basis dimension");
    }
    metrics.total_momentum_sectors = static_cast<size_t>(N1 * N2);

    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const SpinfulMomentumSector sector(spinful_basis, K1, K2);
            metrics.max_sector_dimension = std::max(metrics.max_sector_dimension, sector.size());

            const SpinfulDecoupledHamiltonian decoupled_builder(sector, Norb);
            const Eigen::MatrixXcd Hdec = to_eigen_dense_hermitian(
                decoupled_builder.build_sparse(same_spin_terms.one_body_terms, same_spin_terms.two_body_terms)
            );
            const SpinfulInterspinHamiltonian interspin_builder(sector, Norb);
            const Eigen::MatrixXcd Hud = to_eigen_dense_hermitian(
                interspin_builder.build_sparse(interspin_terms)
            );
            if (Hdec.rows() != static_cast<Eigen::Index>(sector.size()) ||
                Hud.rows() != static_cast<Eigen::Index>(sector.size())) {
                throw std::runtime_error("sector matrix dimension mismatch");
            }

            for (const double lambda : Lambdas) {
                const Eigen::MatrixXcd H = Hdec + lambda * Hud;
                std::vector<double> eigenvalues = diagonalize_checked(H, metrics);

                if (lambda == 0.0) {
                    const auto expected = expected_product_spectrum(spinless_spectra, K1, K2);
                    metrics.max_lambda0_product_error = std::max(
                        metrics.max_lambda0_product_error,
                        max_sorted_spectrum_error(eigenvalues, expected)
                    );
                }

                for (size_t i = 0; i < eigenvalues.size(); ++i) {
                    metrics.levels_by_lambda[lambda].push_back({
                        lambda,
                        K1,
                        K2,
                        static_cast<int>(i),
                        eigenvalues[i],
                    });
                }
            }
        }
    }

    for (auto& item : metrics.levels_by_lambda) {
        std::sort(item.second.begin(), item.second.end(), [](const SectorLevel& lhs, const SectorLevel& rhs) {
            return std::tie(lhs.energy, lhs.K2, lhs.K1, lhs.level_index) <
                   std::tie(rhs.energy, rhs.K2, rhs.K1, rhs.level_index);
        });
    }
    return metrics;
}

void write_outputs(const ScanMetrics& metrics) {
    const std::filesystem::path output_dir = repo_path("analysis/spinful_lambda_small_2x3");
    std::filesystem::create_directories(output_dir);

    {
        std::ofstream summary(output_dir / "lambda_scan_summary.txt");
        if (!summary) {
            throw std::runtime_error("failed to write lambda scan summary");
        }
        summary << std::setprecision(17);
        summary << "warning=structural benchmark only; not a physical FTI diagnostic\n";
        summary << "system=N1xN2_2x3_Nup2_Ndown2\n";
        summary << "Nphi=6\n";
        summary << "spinful_dimension=225\n";
        summary << "lambda_values=0,0.25,0.5,1\n";
        summary << "total_momentum_sectors=" << metrics.total_momentum_sectors << "\n";
        summary << "max_sector_dimension=" << metrics.max_sector_dimension << "\n";
        summary << "max_hermiticity_error=" << metrics.max_hermiticity_error << "\n";
        summary << "max_imaginary_part=" << metrics.max_imaginary_part << "\n";
        summary << "max_lambda0_product_spectrum_error=" << metrics.max_lambda0_product_error << "\n";
        for (const auto& item : metrics.levels_by_lambda) {
            summary << "lowest_12_lambda_" << item.first << "=";
            const size_t n = std::min<size_t>(12, item.second.size());
            for (size_t i = 0; i < n; ++i) {
                if (i != 0) {
                    summary << ",";
                }
                summary << item.second[i].energy;
            }
            summary << "\n";
        }
    }

    {
        std::ofstream levels(output_dir / "lowest_levels.csv");
        if (!levels) {
            throw std::runtime_error("failed to write lambda scan levels");
        }
        levels << std::setprecision(17);
        levels << "lambda,global_rank,K1,K2,sector_level,energy\n";
        for (const auto& item : metrics.levels_by_lambda) {
            const size_t n = std::min<size_t>(12, item.second.size());
            for (size_t i = 0; i < n; ++i) {
                const auto& level = item.second[i];
                levels << item.first << "," << i << ","
                       << level.K1 << "," << level.K2 << ","
                       << level.level_index << "," << level.energy << "\n";
            }
        }
    }
}

}  // namespace

int main() {
    const ScanMetrics metrics = run_scan();
    write_outputs(metrics);

    std::cout << std::setprecision(17);
    std::cout << "spinful_lambda_small_system=2x3_Nup2_Ndown2\n";
    std::cout << "lambda_values=0,0.25,0.5,1\n";
    std::cout << "max_sector_dimension=" << metrics.max_sector_dimension << "\n";
    std::cout << "max_hermiticity_error=" << metrics.max_hermiticity_error << "\n";
    std::cout << "max_imaginary_part=" << metrics.max_imaginary_part << "\n";
    std::cout << "max_lambda0_product_spectrum_error=" << metrics.max_lambda0_product_error << "\n";
    std::cout << "summary=analysis/spinful_lambda_small_2x3/lambda_scan_summary.txt\n";
    std::cout << "levels=analysis/spinful_lambda_small_2x3/lowest_levels.csv\n";
    return 0;
}
