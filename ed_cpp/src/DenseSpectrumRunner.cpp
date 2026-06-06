#include "DenseSpectrumRunner.hpp"

#include "Basis.hpp"
#include "DenseDiagonalization.hpp"
#include "HamiltonianTermInput.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"
#include "SparseDiagonalization.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

std::string solver_name(SpectrumSolver solver) {
    return solver == SpectrumSolver::Dense ? "dense" : "sparse";
}

std::vector<SpectrumLevel> run_spectrum(
    SpectrumSolver solver,
    int N1,
    int N2,
    int Ne,
    const std::string& one_body_path,
    const std::string& two_body_path,
    int num_eigs_per_sector,
    int max_sector_dim,
    int ncv,
    int max_iter,
    double tolerance
) {
    if (N1 <= 0 || N2 <= 0 || Ne < 0 || num_eigs_per_sector <= 0 || max_sector_dim < 0) {
        throw std::invalid_argument("invalid dense spectrum runner arguments");
    }
    const int Norb = N1 * N2;
    const auto terms = HamiltonianTermInput::read(one_body_path, two_body_path, Norb);
    const FullBasis basis(N1, N2, Ne);

    std::vector<SpectrumLevel> levels;
    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const MomentumSector sector(basis, K1, K2);
            const int sector_dim = static_cast<int>(sector.size());
            if (sector_dim == 0) {
                continue;
            }

            if (solver == SpectrumSolver::Dense && sector_dim > max_sector_dim) {
                levels.push_back({N1, N2, Ne, Norb, K1, K2, sector_dim, -1, 0.0, 0.0, true, solver_name(solver), 0, 0});
                continue;
            }

            const SectorHamiltonianBuilder builder(sector, Norb);
            const auto sparse = builder.build_sparse(terms.one_body_terms, terms.two_body_terms);
            const double hermiticity_error =
                solver == SpectrumSolver::Dense ? max_hermiticity_error(to_eigen_dense_hermitian(sparse)) : max_sparse_hermiticity_error(sparse);

            try {
                if (solver == SpectrumSolver::Dense) {
                    const Eigen::MatrixXcd H = to_eigen_dense_hermitian(sparse);
                    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eigensolver(H, Eigen::EigenvaluesOnly);
                    if (eigensolver.info() != Eigen::Success) {
                        throw std::runtime_error("dense spectrum eigenvalue solve failed");
                    }
                    const int n_keep = std::min<int>(num_eigs_per_sector, static_cast<int>(eigensolver.eigenvalues().size()));
                    for (int i = 0; i < n_keep; ++i) {
                        levels.push_back({N1, N2, Ne, Norb, K1, K2, sector_dim, i, eigensolver.eigenvalues()(i), hermiticity_error, false, solver_name(solver), n_keep, 0});
                    }
                } else {
                    const auto result = diagonalize_sparse_hermitian_lowest(sparse, num_eigs_per_sector, ncv, max_iter, tolerance);
                    for (size_t i = 0; i < result.eigenvalues.size(); ++i) {
                        levels.push_back({N1, N2, Ne, Norb, K1, K2, sector_dim, static_cast<int>(i), result.eigenvalues[i], hermiticity_error, false, solver_name(solver), result.nconv, result.niter});
                    }
                }
            } catch (const std::exception&) {
                levels.push_back({N1, N2, Ne, Norb, K1, K2, sector_dim, -1, 0.0, hermiticity_error, true, solver_name(solver), 0, 0});
            }
        }
    }
    return levels;
}

std::vector<SpectrumLevel> run_dense_spectrum(
    int N1,
    int N2,
    int Ne,
    const std::string& one_body_path,
    const std::string& two_body_path,
    int num_eigs_per_sector,
    int max_sector_dim
) {
    return run_spectrum(SpectrumSolver::Dense, N1, N2, Ne, one_body_path, two_body_path, num_eigs_per_sector, max_sector_dim, 0, 0, 0.0);
}

DenseSpectrumSummary summarize_spectrum(
    int N1,
    int N2,
    int Ne,
    const std::vector<SpectrumLevel>& levels,
    SpectrumSolver solver,
    int num_eigs_per_sector,
    int ncv,
    int max_iter,
    double tolerance
) {
    DenseSpectrumSummary summary{};
    summary.N1 = N1;
    summary.N2 = N2;
    summary.Ne = Ne;
    summary.Norb = N1 * N2;
    summary.num_sectors = N1 * N2;
    summary.max_hermiticity_error = 0.0;
    summary.max_sector_dim = 0;
    summary.solver = solver_name(solver);
    summary.num_eigs_per_sector = num_eigs_per_sector;
    summary.ncv = ncv;
    summary.max_iter = max_iter;
    summary.tolerance = tolerance;
    summary.successful_sectors = 0;
    summary.failed_sectors = 0;

    int last_K1 = -1;
    int last_K2 = -1;
    for (const auto& level : levels) {
        summary.max_hermiticity_error = std::max(summary.max_hermiticity_error, level.hermiticity_error);
        summary.max_sector_dim = std::max(summary.max_sector_dim, static_cast<size_t>(level.sector_dim));
        if (level.K1 != last_K1 || level.K2 != last_K2) {
            if (level.skipped) {
                ++summary.failed_sectors;
            } else {
                ++summary.successful_sectors;
            }
            last_K1 = level.K1;
            last_K2 = level.K2;
        }
        if (!level.skipped) {
            summary.sorted_levels.push_back(level);
        }
    }
    std::sort(summary.sorted_levels.begin(), summary.sorted_levels.end(), [](const SpectrumLevel& lhs, const SpectrumLevel& rhs) {
        if (lhs.energy != rhs.energy) {
            return lhs.energy < rhs.energy;
        }
        if (lhs.K2 != rhs.K2) {
            return lhs.K2 < rhs.K2;
        }
        return lhs.K1 < rhs.K1;
    });

    FullBasis basis(N1, N2, Ne);
    summary.total_hilbert_dim = basis.size();
    summary.gap = three_state_gap_diagnostic(summary.sorted_levels);
    return summary;
}

GapDiagnostic three_state_gap_diagnostic(const std::vector<SpectrumLevel>& sorted_levels, double tiny) {
    if (sorted_levels.size() < 4) {
        return {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()};
    }
    const double width = sorted_levels[2].energy - sorted_levels[0].energy;
    const double gap = sorted_levels[3].energy - sorted_levels[2].energy;
    return {width, gap, gap / std::max(width, tiny)};
}

void write_spectrum_csv(const std::string& path, const std::vector<SpectrumLevel>& levels) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream output(path);
    output << "N1,N2,Ne,Norb,K1,K2,sector_dim,level_index,energy,hermiticity_error,skipped,solver,nconv,niter\n";
    output << std::setprecision(17);
    for (const auto& level : levels) {
        output << level.N1 << "," << level.N2 << "," << level.Ne << "," << level.Norb << ","
               << level.K1 << "," << level.K2 << "," << level.sector_dim << "," << level.level_index << ","
               << level.energy << "," << level.hermiticity_error << "," << (level.skipped ? 1 : 0) << ","
               << level.solver << "," << level.nconv << "," << level.niter << "\n";
    }
}

void write_spectrum_summary(const std::string& path, const DenseSpectrumSummary& summary) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream output(path);
    output << std::setprecision(17);
    output << "N1=" << summary.N1 << "\n";
    output << "N2=" << summary.N2 << "\n";
    output << "Ne=" << summary.Ne << "\n";
    output << "Norb=" << summary.Norb << "\n";
    output << "total_hilbert_dim=" << summary.total_hilbert_dim << "\n";
    output << "num_sectors=" << summary.num_sectors << "\n";
    output << "max_sector_dim=" << summary.max_sector_dim << "\n";
    output << "solver=" << summary.solver << "\n";
    output << "num_eigs_per_sector=" << summary.num_eigs_per_sector << "\n";
    output << "ncv=" << summary.ncv << "\n";
    output << "max_iter=" << summary.max_iter << "\n";
    output << "tolerance=" << summary.tolerance << "\n";
    output << "max_hermiticity_error=" << summary.max_hermiticity_error << "\n";
    output << "successful_sectors=" << summary.successful_sectors << "\n";
    output << "failed_sectors=" << summary.failed_sectors << "\n";
    output << "ground_manifold_width=" << summary.gap.ground_manifold_width << "\n";
    output << "gap_after_three=" << summary.gap.gap_after_three << "\n";
    output << "gap_ratio=" << summary.gap.gap_ratio << "\n";
    output << "lowest_10=level,energy,K1,K2,sector_dim\n";
    const size_t n = std::min<size_t>(10, summary.sorted_levels.size());
    for (size_t i = 0; i < n; ++i) {
        const auto& level = summary.sorted_levels[i];
        output << i << "," << level.energy << "," << level.K1 << "," << level.K2 << "," << level.sector_dim << "\n";
    }
}

std::string summary_path_for_csv(const std::string& csv_path) {
    const std::filesystem::path path(csv_path);
    const std::filesystem::path parent = path.parent_path();
    const std::string stem = path.stem().string();
    return (parent / (stem + "_summary.txt")).string();
}
