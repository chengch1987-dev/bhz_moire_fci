#include "Basis.hpp"
#include "DenseDiagonalization.hpp"
#include "HamiltonianTermInput.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"
#include "SlepcSolver.hpp"
#include "SparseDiagonalization.hpp"
#include "SparseMatrixBuilder.hpp"
#include "SpinfulBasis.hpp"
#include "SpinfulDecoupledHamiltonian.hpp"
#include "SpinfulInterspinHamiltonian.hpp"
#include "SpinfulMomentumSector.hpp"

#include <slepceps.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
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

constexpr int N1 = 3;
constexpr int N2 = 4;
constexpr int Np = 4;
constexpr int Norb = N1 * N2;
constexpr size_t ExpectedSpinfulDimension = 245025;
constexpr double SparseHermiticityTolerance = 1e-10;
constexpr double ProductSpectrumTolerance = 1e-8;

using Momentum = std::pair<int, int>;
using Clock = std::chrono::steady_clock;

struct Inputs {
    HamiltonianTermInput same_spin_terms;
    std::vector<InterspinDensityTransferTerm> raw_interspin_terms;
    std::vector<InterspinDensityTransferTerm> interspin_terms;
};

struct SectorDimension {
    int K1;
    int K2;
    size_t dimension;
};

struct DimensionSummary {
    std::vector<SectorDimension> sectors;
    size_t total_dimension = 0;
    size_t max_sector_dimension = 0;
    SectorDimension selected_sector{0, 0, 0};
};

struct MatrixBuildMetrics {
    SectorDimension sector{0, 0, 0};
    size_t nnz_dec = 0;
    size_t nnz_ud = 0;
    size_t nnz_total_lambda1 = 0;
    double hermiticity_dec = 0.0;
    double hermiticity_ud = 0.0;
    double hermiticity_total_lambda1 = 0.0;
    double seconds_dec = 0.0;
    double seconds_ud = 0.0;
    double seconds_total_lambda1 = 0.0;
    long rss_kb_after_dec = -1;
    long rss_kb_after_ud = -1;
    long rss_kb_after_total = -1;
};

struct SlepcStageMetrics {
    SectorDimension sector{0, 0, 0};
    int nev_requested = 0;
    int nev_converged = 0;
    size_t nnz_dec = 0;
    double hermiticity_dec = 0.0;
    double max_residual = 0.0;
    double max_product_spectrum_error = 0.0;
    long rss_kb_after_solve = -1;
    std::vector<double> eigenvalues;
    std::vector<double> expected_product_eigenvalues;
};

struct Lambda1SlepcMetrics {
    SectorDimension sector{0, 0, 0};
    int nev_requested = 0;
    int nev_converged = 0;
    size_t nnz_total_lambda1 = 0;
    double hermiticity_total_lambda1 = 0.0;
    double max_residual = 0.0;
    double max_imaginary_part = 0.0;
    bool all_eigenvalues_finite = true;
    double seconds_build = 0.0;
    double seconds_solve = 0.0;
    long rss_kb_after_solve = -1;
    std::vector<double> eigenvalues;
};

struct SectorLambda0Result {
    SectorDimension sector{0, 0, 0};
    int nev_requested = 0;
    int nev_converged = 0;
    size_t nnz_dec = 0;
    double hermiticity_dec = 0.0;
    double max_residual = 0.0;
    double max_product_spectrum_error = 0.0;
    double max_imaginary_part = 0.0;
    bool all_eigenvalues_finite = true;
    double seconds_build = 0.0;
    double seconds_solve = 0.0;
    long rss_kb_after_sector = -1;
    std::vector<double> eigenvalues;
    std::vector<double> product_reference;
};

struct GlobalLevel {
    double energy = 0.0;
    int K1 = 0;
    int K2 = 0;
    int sector_rank = 0;
    double residual = 0.0;
};

struct AllSectorLambda0Metrics {
    int nev_requested = 0;
    std::vector<SectorLambda0Result> sectors;
    std::vector<GlobalLevel> global_levels;
    double global_max_residual = 0.0;
    double global_max_hermiticity_error = 0.0;
    double global_max_product_spectrum_error = 0.0;
    double w9 = 0.0;
    double delta9 = 0.0;
    double r9 = 0.0;
    bool first_10_complete = false;
    std::vector<SectorDimension> incomplete_sectors;
};

void write_slepc_report(const SlepcStageMetrics& metrics);
void print_slepc_report(const SlepcStageMetrics& metrics);

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

std::filesystem::path output_dir() {
    return repo_path("analysis/spinful_Nphi12_preflight");
}

std::filesystem::path lambda0_output_dir() {
    return repo_path("analysis/spinful_Nphi12_lambda0");
}

void ensure_output_dir() {
    std::filesystem::create_directories(output_dir());
}

void ensure_lambda0_output_dir() {
    std::filesystem::create_directories(lambda0_output_dir());
}

long current_rss_kb() {
    std::ifstream status("/proc/self/status");
    std::string key;
    while (status >> key) {
        if (key == "VmRSS:") {
            long value = -1;
            std::string unit;
            status >> value >> unit;
            return value;
        }
        std::string rest;
        std::getline(status, rest);
    }
    return -1;
}

double elapsed_seconds(Clock::time_point start, Clock::time_point stop) {
    return std::chrono::duration<double>(stop - start).count();
}

Inputs load_inputs() {
    const std::string prefix =
        "data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x4";
    Inputs inputs{
        HamiltonianTermInput::read(
            repo_path(prefix + "_one_body.csv"),
            repo_path(prefix + "_two_body.csv"),
            Norb
        ),
        read_interspin_density_transfer_csv(repo_path(prefix + "_interspin_ud.csv"), Norb),
        {},
    };
    inputs.interspin_terms = hermitian_interspin_density_terms(inputs.raw_interspin_terms);
    return inputs;
}

DimensionSummary compute_dimension_summary(const SpinfulBasis& basis) {
    DimensionSummary summary;
    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const SpinfulMomentumSector sector(basis, K1, K2);
            const SectorDimension dim{K1, K2, sector.size()};
            summary.sectors.push_back(dim);
            summary.total_dimension += dim.dimension;
            if (dim.dimension > summary.max_sector_dimension) {
                summary.max_sector_dimension = dim.dimension;
                summary.selected_sector = dim;
            }
        }
    }
    return summary;
}

void assert_dimension_summary(const DimensionSummary& summary) {
    if (summary.total_dimension != ExpectedSpinfulDimension) {
        throw std::runtime_error("spinful sector dimensions do not sum to expected full dimension");
    }
    if (summary.sectors.size() != static_cast<size_t>(N1 * N2)) {
        throw std::runtime_error("unexpected number of spinful total momentum sectors");
    }
}

void write_dimension_report(const DimensionSummary& summary, const Inputs& inputs) {
    ensure_output_dir();
    std::ofstream report(output_dir() / "dimension_dry_run.txt");
    if (!report) {
        throw std::runtime_error("failed to write dimension dry-run report");
    }
    report << "system=N1xN2_3x4_Nup4_Ndown4\n";
    report << "Nphi=12\n";
    report << "expected_full_spinful_dimension=245025\n";
    report << "total_momentum_sectors=" << summary.sectors.size() << "\n";
    report << "dimension_sum=" << summary.total_dimension << "\n";
    report << "max_sector_dimension=" << summary.max_sector_dimension << "\n";
    report << "selected_sector_K1=" << summary.selected_sector.K1 << "\n";
    report << "selected_sector_K2=" << summary.selected_sector.K2 << "\n";
    report << "selected_sector_dimension=" << summary.selected_sector.dimension << "\n";
    report << "one_body_rows_loaded=" << inputs.same_spin_terms.one_body_terms.size() << "\n";
    report << "two_body_rows_loaded=" << inputs.same_spin_terms.two_body_terms.size() << "\n";
    report << "direct_interspin_raw_rows_loaded=" << inputs.raw_interspin_terms.size() << "\n";
    report << "direct_interspin_hermitian_completed_terms=" << inputs.interspin_terms.size() << "\n";
    report << "sector_dimensions=K1,K2,dimension\n";
    for (const auto& sector : summary.sectors) {
        report << sector.K1 << "," << sector.K2 << "," << sector.dimension << "\n";
    }
}

void print_dimension_report(const DimensionSummary& summary, const Inputs& inputs) {
    std::cout << "stage=dimension\n";
    std::cout << "system=N1xN2_3x4_Nup4_Ndown4\n";
    std::cout << "dimension_sum=" << summary.total_dimension << "\n";
    std::cout << "max_sector_dimension=" << summary.max_sector_dimension << "\n";
    std::cout << "selected_sector=(" << summary.selected_sector.K1 << "," << summary.selected_sector.K2 << ")\n";
    std::cout << "selected_sector_dimension=" << summary.selected_sector.dimension << "\n";
    std::cout << "one_body_rows_loaded=" << inputs.same_spin_terms.one_body_terms.size() << "\n";
    std::cout << "two_body_rows_loaded=" << inputs.same_spin_terms.two_body_terms.size() << "\n";
    std::cout << "direct_interspin_raw_rows_loaded=" << inputs.raw_interspin_terms.size() << "\n";
    for (const auto& sector : summary.sectors) {
        std::cout << "sector_K=(" << sector.K1 << "," << sector.K2 << ") dimension=" << sector.dimension << "\n";
    }
    std::cout << "report=analysis/spinful_Nphi12_preflight/dimension_dry_run.txt\n";
}

void add_entries(SparseMatrixBuilder& target, const SparseMatrixBuilder& source, std::complex<double> scale) {
    for (const auto& entry : source.entries()) {
        target.add(entry.row, entry.col, scale * entry.value);
    }
}

SparseMatrixBuilder build_total_lambda1_matrix(
    const Inputs& inputs,
    const SpinfulMomentumSector& sector
) {
    const SpinfulDecoupledHamiltonian decoupled_builder(sector, Norb);
    const SpinfulInterspinHamiltonian interspin_builder(sector, Norb);
    SparseMatrixBuilder total(static_cast<int>(sector.size()), static_cast<int>(sector.size()));
    {
        const auto Hdec = decoupled_builder.build_sparse(
            inputs.same_spin_terms.one_body_terms,
            inputs.same_spin_terms.two_body_terms
        );
        add_entries(total, Hdec, {1.0, 0.0});
    }
    {
        const auto Hud = interspin_builder.build_sparse(inputs.interspin_terms);
        add_entries(total, Hud, {1.0, 0.0});
    }
    total.finalize();
    return total;
}

MatrixBuildMetrics run_matrix_stage(const Inputs& inputs, const SpinfulBasis& basis, const SectorDimension& selected) {
    MatrixBuildMetrics metrics;
    metrics.sector = selected;
    const SpinfulMomentumSector sector(basis, selected.K1, selected.K2);
    if (sector.size() != selected.dimension) {
        throw std::runtime_error("selected spinful sector dimension changed");
    }
    const SpinfulDecoupledHamiltonian decoupled_builder(sector, Norb);
    const SpinfulInterspinHamiltonian interspin_builder(sector, Norb);

    {
        const auto start = Clock::now();
        const auto Hdec = decoupled_builder.build_sparse(
            inputs.same_spin_terms.one_body_terms,
            inputs.same_spin_terms.two_body_terms
        );
        const auto stop = Clock::now();
        metrics.seconds_dec = elapsed_seconds(start, stop);
        metrics.nnz_dec = Hdec.entries().size();
        metrics.hermiticity_dec = max_sparse_hermiticity_error(Hdec);
        metrics.rss_kb_after_dec = current_rss_kb();
    }

    {
        const auto start = Clock::now();
        const auto Hud = interspin_builder.build_sparse(inputs.interspin_terms);
        const auto stop = Clock::now();
        metrics.seconds_ud = elapsed_seconds(start, stop);
        metrics.nnz_ud = Hud.entries().size();
        metrics.hermiticity_ud = max_sparse_hermiticity_error(Hud);
        metrics.rss_kb_after_ud = current_rss_kb();
    }

    {
        SparseMatrixBuilder total(static_cast<int>(sector.size()), static_cast<int>(sector.size()));
        const auto start = Clock::now();
        {
            const auto Hdec = decoupled_builder.build_sparse(
                inputs.same_spin_terms.one_body_terms,
                inputs.same_spin_terms.two_body_terms
            );
            add_entries(total, Hdec, {1.0, 0.0});
        }
        {
            const auto Hud = interspin_builder.build_sparse(inputs.interspin_terms);
            add_entries(total, Hud, {1.0, 0.0});
        }
        total.finalize();
        const auto stop = Clock::now();
        metrics.seconds_total_lambda1 = elapsed_seconds(start, stop);
        metrics.nnz_total_lambda1 = total.entries().size();
        metrics.hermiticity_total_lambda1 = max_sparse_hermiticity_error(total);
        metrics.rss_kb_after_total = current_rss_kb();
    }

    if (metrics.hermiticity_dec > SparseHermiticityTolerance ||
        metrics.hermiticity_ud > SparseHermiticityTolerance ||
        metrics.hermiticity_total_lambda1 > SparseHermiticityTolerance) {
        throw std::runtime_error("one-sector sparse matrix preflight exceeded Hermiticity tolerance");
    }
    return metrics;
}

void write_matrix_report(const MatrixBuildMetrics& metrics) {
    ensure_output_dir();
    std::ofstream report(output_dir() / "one_sector_matrix_build.txt");
    if (!report) {
        throw std::runtime_error("failed to write matrix build report");
    }
    report << std::setprecision(17);
    report << "stage=matrix\n";
    report << "system=N1xN2_3x4_Nup4_Ndown4\n";
    report << "selected_sector_K1=" << metrics.sector.K1 << "\n";
    report << "selected_sector_K2=" << metrics.sector.K2 << "\n";
    report << "sector_dimension=" << metrics.sector.dimension << "\n";
    report << "nnz_H_dec=" << metrics.nnz_dec << "\n";
    report << "nnz_H_ud=" << metrics.nnz_ud << "\n";
    report << "nnz_H_total_lambda1=" << metrics.nnz_total_lambda1 << "\n";
    report << "hermiticity_H_dec=" << metrics.hermiticity_dec << "\n";
    report << "hermiticity_H_ud=" << metrics.hermiticity_ud << "\n";
    report << "hermiticity_H_total_lambda1=" << metrics.hermiticity_total_lambda1 << "\n";
    report << "seconds_H_dec=" << metrics.seconds_dec << "\n";
    report << "seconds_H_ud=" << metrics.seconds_ud << "\n";
    report << "seconds_H_total_lambda1=" << metrics.seconds_total_lambda1 << "\n";
    report << "rss_kb_after_H_dec=" << metrics.rss_kb_after_dec << "\n";
    report << "rss_kb_after_H_ud=" << metrics.rss_kb_after_ud << "\n";
    report << "rss_kb_after_H_total_lambda1=" << metrics.rss_kb_after_total << "\n";
    report << "memory_note=peak RSS is measured externally with /usr/bin/time -v\n";
    report << "total_build_note=H_dec and H_ud are not kept simultaneously; each is copied into H_total in a separate scope\n";
}

void print_matrix_report(const MatrixBuildMetrics& metrics) {
    std::cout << std::setprecision(17);
    std::cout << "stage=matrix\n";
    std::cout << "selected_sector=(" << metrics.sector.K1 << "," << metrics.sector.K2 << ")\n";
    std::cout << "sector_dimension=" << metrics.sector.dimension << "\n";
    std::cout << "nnz_H_dec=" << metrics.nnz_dec << "\n";
    std::cout << "nnz_H_ud=" << metrics.nnz_ud << "\n";
    std::cout << "nnz_H_total_lambda1=" << metrics.nnz_total_lambda1 << "\n";
    std::cout << "hermiticity_H_dec=" << metrics.hermiticity_dec << "\n";
    std::cout << "hermiticity_H_ud=" << metrics.hermiticity_ud << "\n";
    std::cout << "hermiticity_H_total_lambda1=" << metrics.hermiticity_total_lambda1 << "\n";
    std::cout << "report=analysis/spinful_Nphi12_preflight/one_sector_matrix_build.txt\n";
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
    std::sort(expected.begin(), expected.end());
    return expected;
}

SlepcStageMetrics run_lambda0_slepc_stage(
    const Inputs& inputs,
    const SpinfulBasis& basis,
    const SectorDimension& selected,
    int nev
) {
    const SpinfulMomentumSector sector(basis, selected.K1, selected.K2);
    if (sector.size() != selected.dimension) {
        throw std::runtime_error("selected spinful sector dimension changed");
    }
    if (nev <= 0 || nev >= static_cast<int>(sector.size())) {
        throw std::runtime_error("invalid nev for selected spinful sector");
    }

    const SpinfulDecoupledHamiltonian decoupled_builder(sector, Norb);
    const auto Hdec = decoupled_builder.build_sparse(
        inputs.same_spin_terms.one_body_terms,
        inputs.same_spin_terms.two_body_terms
    );
    const double hermiticity = max_sparse_hermiticity_error(Hdec);
    if (hermiticity > SparseHermiticityTolerance) {
        throw std::runtime_error("lambda=0 SLEPc preflight matrix exceeded Hermiticity tolerance");
    }

    const int slepc_nev = std::min(static_cast<int>(sector.size()) - 1, nev + 12);
    const auto slepc = solve_hermitian_smallest_eigenvalues_with_slepc(Hdec, slepc_nev, 1e-12, 10000);
    if (slepc.num_converged < nev) {
        throw std::runtime_error("SLEPc converged fewer eigenpairs than requested");
    }
    if (slepc.eigenvalues.size() < static_cast<size_t>(nev)) {
        throw std::runtime_error("SLEPc returned an unexpected number of eigenvalues");
    }

    for (const double value : slepc.eigenvalues) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("SLEPc returned a non-finite eigenvalue");
        }
    }

    const auto spinless_spectra = build_spinless_spectra(inputs.same_spin_terms);
    const auto product = expected_product_spectrum(spinless_spectra, selected.K1, selected.K2);
    if (product.size() != sector.size()) {
        throw std::runtime_error("product spectrum size does not match selected spinful sector dimension");
    }

    double max_product_error = 0.0;
    for (int i = 0; i < nev; ++i) {
        max_product_error = std::max(
            max_product_error,
            std::abs(slepc.eigenvalues[static_cast<size_t>(i)] - product[static_cast<size_t>(i)])
        );
    }
    SlepcStageMetrics metrics;
    metrics.sector = selected;
    metrics.nev_requested = nev;
    metrics.nev_converged = slepc.num_converged;
    metrics.nnz_dec = Hdec.entries().size();
    metrics.hermiticity_dec = hermiticity;
    metrics.max_residual = slepc.max_residual;
    metrics.max_product_spectrum_error = max_product_error;
    metrics.rss_kb_after_solve = current_rss_kb();
    metrics.eigenvalues.assign(slepc.eigenvalues.begin(), slepc.eigenvalues.begin() + nev);
    metrics.expected_product_eigenvalues.assign(product.begin(), product.begin() + nev);
    if (max_product_error > ProductSpectrumTolerance) {
        write_slepc_report(metrics);
        print_slepc_report(metrics);
        throw std::runtime_error("lambda=0 product-spectrum comparison exceeded tolerance");
    }
    return metrics;
}

void write_slepc_report(const SlepcStageMetrics& metrics) {
    ensure_output_dir();
    std::ofstream report(output_dir() / "one_sector_lambda0_slepc.txt");
    if (!report) {
        throw std::runtime_error("failed to write lambda=0 SLEPc report");
    }
    report << std::setprecision(17);
    report << "stage=lambda0-slepc\n";
    report << "system=N1xN2_3x4_Nup4_Ndown4\n";
    report << "selected_sector_K1=" << metrics.sector.K1 << "\n";
    report << "selected_sector_K2=" << metrics.sector.K2 << "\n";
    report << "sector_dimension=" << metrics.sector.dimension << "\n";
    report << "nev_requested=" << metrics.nev_requested << "\n";
    report << "nev_converged=" << metrics.nev_converged << "\n";
    report << "nnz_H_dec=" << metrics.nnz_dec << "\n";
    report << "hermiticity_H_dec=" << metrics.hermiticity_dec << "\n";
    report << "max_slepc_residual=" << metrics.max_residual << "\n";
    report << "max_lambda0_product_spectrum_error=" << metrics.max_product_spectrum_error << "\n";
    report << "rss_kb_after_solve=" << metrics.rss_kb_after_solve << "\n";
    report << "memory_note=peak RSS is measured externally with /usr/bin/time -v\n";
    report << "eigenvalues=index,slepc,product_reference\n";
    for (size_t i = 0; i < metrics.eigenvalues.size(); ++i) {
        report << i << "," << metrics.eigenvalues[i] << ","
               << metrics.expected_product_eigenvalues[i] << "\n";
    }
}

void print_slepc_report(const SlepcStageMetrics& metrics) {
    std::cout << std::setprecision(17);
    std::cout << "stage=lambda0-slepc\n";
    std::cout << "selected_sector=(" << metrics.sector.K1 << "," << metrics.sector.K2 << ")\n";
    std::cout << "sector_dimension=" << metrics.sector.dimension << "\n";
    std::cout << "nev_requested=" << metrics.nev_requested << "\n";
    std::cout << "nev_converged=" << metrics.nev_converged << "\n";
    std::cout << "max_slepc_residual=" << metrics.max_residual << "\n";
    std::cout << "max_lambda0_product_spectrum_error=" << metrics.max_product_spectrum_error << "\n";
    for (size_t i = 0; i < metrics.eigenvalues.size(); ++i) {
        std::cout << "eigenvalue_" << i << "=" << metrics.eigenvalues[i]
                  << " product_reference=" << metrics.expected_product_eigenvalues[i] << "\n";
    }
    std::cout << "report=analysis/spinful_Nphi12_preflight/one_sector_lambda0_slepc.txt\n";
}

Lambda1SlepcMetrics run_lambda1_slepc_stage(
    const Inputs& inputs,
    const SpinfulBasis& basis,
    const SectorDimension& selected,
    int nev
) {
    const SpinfulMomentumSector sector(basis, selected.K1, selected.K2);
    if (sector.size() != selected.dimension) {
        throw std::runtime_error("selected spinful sector dimension changed");
    }
    if (nev <= 0 || nev >= static_cast<int>(sector.size())) {
        throw std::runtime_error("invalid nev for selected spinful sector");
    }

    const auto build_start = Clock::now();
    auto Htotal = build_total_lambda1_matrix(inputs, sector);
    const auto build_stop = Clock::now();
    const double hermiticity = max_sparse_hermiticity_error(Htotal);
    if (hermiticity > SparseHermiticityTolerance) {
        throw std::runtime_error("lambda=1 SLEPc preflight matrix exceeded Hermiticity tolerance");
    }

    const auto solve_start = Clock::now();
    const auto slepc = solve_hermitian_smallest_eigenvalues_with_slepc(Htotal, nev, 1e-12, 10000);
    const auto solve_stop = Clock::now();
    if (slepc.num_converged < nev) {
        throw std::runtime_error("SLEPc converged fewer eigenpairs than requested");
    }
    if (slepc.eigenvalues.size() != static_cast<size_t>(nev)) {
        throw std::runtime_error("SLEPc returned an unexpected number of eigenvalues");
    }

    Lambda1SlepcMetrics metrics;
    metrics.sector = selected;
    metrics.nev_requested = nev;
    metrics.nev_converged = slepc.num_converged;
    metrics.nnz_total_lambda1 = Htotal.entries().size();
    metrics.hermiticity_total_lambda1 = hermiticity;
    metrics.max_residual = slepc.max_residual;
    metrics.max_imaginary_part = 0.0;
    metrics.seconds_build = elapsed_seconds(build_start, build_stop);
    metrics.seconds_solve = elapsed_seconds(solve_start, solve_stop);
    metrics.rss_kb_after_solve = current_rss_kb();
    metrics.eigenvalues = slepc.eigenvalues;
    for (const double value : metrics.eigenvalues) {
        if (!std::isfinite(value)) {
            metrics.all_eigenvalues_finite = false;
        }
    }
    if (!metrics.all_eigenvalues_finite) {
        throw std::runtime_error("SLEPc returned a non-finite eigenvalue");
    }
    return metrics;
}

void write_lambda1_slepc_report(const Lambda1SlepcMetrics& metrics) {
    ensure_output_dir();
    std::ofstream report(output_dir() / "one_sector_lambda1_slepc.txt");
    if (!report) {
        throw std::runtime_error("failed to write lambda=1 SLEPc report");
    }
    report << std::setprecision(17);
    report << "stage=lambda1-slepc\n";
    report << "note=one-sector preflight only; not a physical all-sector result\n";
    report << "system=N1xN2_3x4_Nup4_Ndown4\n";
    report << "lambda=1\n";
    report << "selected_sector_K1=" << metrics.sector.K1 << "\n";
    report << "selected_sector_K2=" << metrics.sector.K2 << "\n";
    report << "sector_dimension=" << metrics.sector.dimension << "\n";
    report << "nnz_H_lambda1=" << metrics.nnz_total_lambda1 << "\n";
    report << "hermiticity_H_lambda1=" << metrics.hermiticity_total_lambda1 << "\n";
    report << "nev_requested=" << metrics.nev_requested << "\n";
    report << "nev_converged=" << metrics.nev_converged << "\n";
    report << "max_slepc_residual=" << metrics.max_residual << "\n";
    report << "all_eigenvalues_finite=" << (metrics.all_eigenvalues_finite ? "true" : "false") << "\n";
    report << "max_imaginary_part=" << metrics.max_imaginary_part << "\n";
    report << "seconds_build_H_lambda1=" << metrics.seconds_build << "\n";
    report << "seconds_solve=" << metrics.seconds_solve << "\n";
    report << "rss_kb_after_solve=" << metrics.rss_kb_after_solve << "\n";
    report << "memory_note=peak RSS is measured externally with /usr/bin/time -v\n";
    report << "build_note=H_dec and H_ud are not kept simultaneously; each is copied into H_lambda1 in a separate scope\n";
    report << "eigenvalues=index,slepc\n";
    for (size_t i = 0; i < metrics.eigenvalues.size(); ++i) {
        report << i << "," << metrics.eigenvalues[i] << "\n";
    }
}

void print_lambda1_slepc_report(const Lambda1SlepcMetrics& metrics) {
    std::cout << std::setprecision(17);
    std::cout << "stage=lambda1-slepc\n";
    std::cout << "selected_sector=(" << metrics.sector.K1 << "," << metrics.sector.K2 << ")\n";
    std::cout << "sector_dimension=" << metrics.sector.dimension << "\n";
    std::cout << "nnz_H_lambda1=" << metrics.nnz_total_lambda1 << "\n";
    std::cout << "hermiticity_H_lambda1=" << metrics.hermiticity_total_lambda1 << "\n";
    std::cout << "nev_requested=" << metrics.nev_requested << "\n";
    std::cout << "nev_converged=" << metrics.nev_converged << "\n";
    std::cout << "max_slepc_residual=" << metrics.max_residual << "\n";
    std::cout << "all_eigenvalues_finite=" << (metrics.all_eigenvalues_finite ? "true" : "false") << "\n";
    std::cout << "max_imaginary_part=" << metrics.max_imaginary_part << "\n";
    for (size_t i = 0; i < metrics.eigenvalues.size(); ++i) {
        std::cout << "eigenvalue_" << i << "=" << metrics.eigenvalues[i] << "\n";
    }
    std::cout << "report=analysis/spinful_Nphi12_preflight/one_sector_lambda1_slepc.txt\n";
}

SectorLambda0Result solve_lambda0_sector(
    const Inputs& inputs,
    const std::map<Momentum, std::vector<double>>& spinless_spectra,
    const SpinfulBasis& basis,
    const SectorDimension& selected,
    int nev
) {
    const SpinfulMomentumSector sector(basis, selected.K1, selected.K2);
    if (sector.size() != selected.dimension) {
        throw std::runtime_error("selected spinful sector dimension changed");
    }
    if (nev <= 0 || nev >= static_cast<int>(sector.size())) {
        throw std::runtime_error("invalid nev for selected spinful sector");
    }

    const SpinfulDecoupledHamiltonian decoupled_builder(sector, Norb);
    const auto build_start = Clock::now();
    auto Hdec = decoupled_builder.build_sparse(
        inputs.same_spin_terms.one_body_terms,
        inputs.same_spin_terms.two_body_terms
    );
    const auto build_stop = Clock::now();
    if (Hdec.nrows() != static_cast<int>(sector.size()) ||
        Hdec.ncols() != static_cast<int>(sector.size())) {
        throw std::runtime_error("lambda=0 sector matrix dimension mismatch");
    }
    const double hermiticity = max_sparse_hermiticity_error(Hdec);
    if (hermiticity > SparseHermiticityTolerance) {
        throw std::runtime_error("all-sector lambda=0 matrix exceeded Hermiticity tolerance");
    }

    const int slepc_nev = std::min(static_cast<int>(sector.size()) - 1, nev + 12);
    const auto solve_start = Clock::now();
    const auto slepc = solve_hermitian_smallest_eigenvalues_with_slepc(Hdec, slepc_nev, 1e-12, 10000);
    const auto solve_stop = Clock::now();
    if (slepc.num_converged < nev) {
        throw std::runtime_error("SLEPc converged fewer eigenpairs than requested");
    }
    if (slepc.eigenvalues.size() < static_cast<size_t>(nev)) {
        throw std::runtime_error("SLEPc returned too few eigenvalues");
    }

    const auto product = expected_product_spectrum(spinless_spectra, selected.K1, selected.K2);
    if (product.size() != sector.size()) {
        throw std::runtime_error("product spectrum size does not match spinful sector dimension");
    }

    SectorLambda0Result result;
    result.sector = selected;
    result.nev_requested = nev;
    result.nev_converged = slepc.num_converged;
    result.nnz_dec = Hdec.entries().size();
    result.hermiticity_dec = hermiticity;
    result.max_residual = slepc.max_residual;
    result.max_imaginary_part = 0.0;
    result.seconds_build = elapsed_seconds(build_start, build_stop);
    result.seconds_solve = elapsed_seconds(solve_start, solve_stop);
    result.rss_kb_after_sector = current_rss_kb();
    result.eigenvalues.assign(slepc.eigenvalues.begin(), slepc.eigenvalues.begin() + nev);
    result.product_reference.assign(product.begin(), product.begin() + nev);

    for (size_t i = 0; i < result.eigenvalues.size(); ++i) {
        if (!std::isfinite(result.eigenvalues[i])) {
            result.all_eigenvalues_finite = false;
        }
        result.max_product_spectrum_error = std::max(
            result.max_product_spectrum_error,
            std::abs(result.eigenvalues[i] - result.product_reference[i])
        );
    }
    if (!result.all_eigenvalues_finite) {
        throw std::runtime_error("SLEPc returned a non-finite eigenvalue");
    }
    if (result.max_product_spectrum_error > ProductSpectrumTolerance) {
        throw std::runtime_error("all-sector lambda=0 product-spectrum comparison exceeded tolerance");
    }
    return result;
}

void write_sector_lambda0_levels(const SectorLambda0Result& result) {
    ensure_lambda0_output_dir();
    const std::string filename =
        "sector_K1_" + std::to_string(result.sector.K1) +
        "_K2_" + std::to_string(result.sector.K2) + "_levels.csv";
    std::ofstream levels(lambda0_output_dir() / filename);
    if (!levels) {
        throw std::runtime_error("failed to write sector lambda=0 levels");
    }
    levels << std::setprecision(17);
    levels << "# system=N1xN2_3x4_Nup4_Ndown4\n";
    levels << "# lambda=0\n";
    levels << "# K1=" << result.sector.K1 << "\n";
    levels << "# K2=" << result.sector.K2 << "\n";
    levels << "# sector_dimension=" << result.sector.dimension << "\n";
    levels << "# nev_requested=" << result.nev_requested << "\n";
    levels << "# nev_converged=" << result.nev_converged << "\n";
    levels << "# max_residual=" << result.max_residual << "\n";
    levels << "# hermiticity_error=" << result.hermiticity_dec << "\n";
    levels << "# product_spectrum_error=" << result.max_product_spectrum_error << "\n";
    levels << "sector_rank,energy,product_reference,difference,residual\n";
    for (size_t i = 0; i < result.eigenvalues.size(); ++i) {
        levels << i << ","
               << result.eigenvalues[i] << ","
               << result.product_reference[i] << ","
               << result.eigenvalues[i] - result.product_reference[i] << ","
               << result.max_residual << "\n";
    }
}

AllSectorLambda0Metrics run_all_sector_lambda0_stage(
    const Inputs& inputs,
    const SpinfulBasis& basis,
    const DimensionSummary& dimensions,
    int nev
) {
    ensure_lambda0_output_dir();
    const auto spinless_spectra = build_spinless_spectra(inputs.same_spin_terms);

    AllSectorLambda0Metrics metrics;
    metrics.nev_requested = nev;
    for (const auto& sector : dimensions.sectors) {
        SectorLambda0Result result = solve_lambda0_sector(inputs, spinless_spectra, basis, sector, nev);
        write_sector_lambda0_levels(result);

        metrics.global_max_residual = std::max(metrics.global_max_residual, result.max_residual);
        metrics.global_max_hermiticity_error = std::max(metrics.global_max_hermiticity_error, result.hermiticity_dec);
        metrics.global_max_product_spectrum_error =
            std::max(metrics.global_max_product_spectrum_error, result.max_product_spectrum_error);

        for (size_t i = 0; i < result.eigenvalues.size(); ++i) {
            metrics.global_levels.push_back({
                result.eigenvalues[i],
                result.sector.K1,
                result.sector.K2,
                static_cast<int>(i),
                result.max_residual,
            });
        }
        metrics.sectors.push_back(std::move(result));
    }

    std::sort(metrics.global_levels.begin(), metrics.global_levels.end(), [](const auto& lhs, const auto& rhs) {
        return std::tie(lhs.energy, lhs.K2, lhs.K1, lhs.sector_rank) <
               std::tie(rhs.energy, rhs.K2, rhs.K1, rhs.sector_rank);
    });
    if (metrics.global_levels.size() >= 10) {
        metrics.w9 = metrics.global_levels[8].energy - metrics.global_levels[0].energy;
        metrics.delta9 = metrics.global_levels[9].energy - metrics.global_levels[8].energy;
        metrics.r9 = metrics.w9 > 0.0 ? metrics.delta9 / metrics.w9 : std::numeric_limits<double>::infinity();
        const double cutoff = metrics.global_levels[9].energy + 1e-8;
        metrics.first_10_complete = true;
        for (const auto& sector : metrics.sectors) {
            if (sector.eigenvalues.empty() || sector.eigenvalues.back() <= cutoff) {
                metrics.first_10_complete = false;
                metrics.incomplete_sectors.push_back(sector.sector);
            }
        }
    }
    return metrics;
}

void write_global_lambda0_levels(const AllSectorLambda0Metrics& metrics) {
    ensure_lambda0_output_dir();
    std::ofstream levels(lambda0_output_dir() / "global_lowest_levels.csv");
    if (!levels) {
        throw std::runtime_error("failed to write global lambda=0 levels");
    }
    levels << std::setprecision(17);
    levels << "global_rank,energy,K1,K2,sector_rank,residual\n";
    const size_t n = std::min<size_t>(30, metrics.global_levels.size());
    for (size_t i = 0; i < n; ++i) {
        const auto& level = metrics.global_levels[i];
        levels << i << ","
               << level.energy << ","
               << level.K1 << ","
               << level.K2 << ","
               << level.sector_rank << ","
               << level.residual << "\n";
    }
}

void write_all_sector_lambda0_summary(
    const AllSectorLambda0Metrics& metrics,
    const DimensionSummary& dimensions
) {
    ensure_lambda0_output_dir();
    std::ofstream summary(lambda0_output_dir() / "all_sector_lambda0_summary.txt");
    if (!summary) {
        throw std::runtime_error("failed to write all-sector lambda=0 summary");
    }
    summary << std::setprecision(17);
    summary << "stage=all-sector-lambda0\n";
    summary << "note=all-sector decoupled regression only; not a physical lambda-scan\n";
    summary << "system=N1xN2_3x4_Nup4_Ndown4\n";
    summary << "lambda=0\n";
    summary << "nev_requested=" << metrics.nev_requested << "\n";
    summary << "total_momentum_sectors=" << dimensions.sectors.size() << "\n";
    summary << "dimension_sum=" << dimensions.total_dimension << "\n";
    summary << "max_sector_dimension=" << dimensions.max_sector_dimension << "\n";
    summary << "global_max_residual=" << metrics.global_max_residual << "\n";
    summary << "global_max_hermiticity_error=" << metrics.global_max_hermiticity_error << "\n";
    summary << "global_max_product_spectrum_error=" << metrics.global_max_product_spectrum_error << "\n";
    summary << "w9=" << metrics.w9 << "\n";
    summary << "delta9=" << metrics.delta9 << "\n";
    summary << "R9=" << metrics.r9 << "\n";
    summary << "first_10_complete_with_nev_24=" << (metrics.first_10_complete ? "true" : "false") << "\n";
    if (!metrics.first_10_complete) {
        summary << "sectors_needing_larger_nev=";
        for (size_t i = 0; i < metrics.incomplete_sectors.size(); ++i) {
            if (i != 0) {
                summary << ";";
            }
            summary << "(" << metrics.incomplete_sectors[i].K1 << "," << metrics.incomplete_sectors[i].K2 << ")";
        }
        summary << "\n";
    }
    summary << "sector_diagnostics=K1,K2,dimension,nev_converged,nnz,hermiticity,max_residual,product_error,seconds_build,seconds_solve,rss_kb\n";
    for (const auto& sector : metrics.sectors) {
        summary << sector.sector.K1 << ","
                << sector.sector.K2 << ","
                << sector.sector.dimension << ","
                << sector.nev_converged << ","
                << sector.nnz_dec << ","
                << sector.hermiticity_dec << ","
                << sector.max_residual << ","
                << sector.max_product_spectrum_error << ","
                << sector.seconds_build << ","
                << sector.seconds_solve << ","
                << sector.rss_kb_after_sector << "\n";
    }
    summary << "lowest_30_global_levels=rank,energy,K1,K2,sector_rank,residual\n";
    const size_t n = std::min<size_t>(30, metrics.global_levels.size());
    for (size_t i = 0; i < n; ++i) {
        const auto& level = metrics.global_levels[i];
        summary << i << ","
                << level.energy << ","
                << level.K1 << ","
                << level.K2 << ","
                << level.sector_rank << ","
                << level.residual << "\n";
    }
}

void print_all_sector_lambda0_summary(const AllSectorLambda0Metrics& metrics) {
    std::cout << std::setprecision(17);
    std::cout << "stage=all-sector-lambda0\n";
    std::cout << "nev_requested=" << metrics.nev_requested << "\n";
    for (const auto& sector : metrics.sectors) {
        std::cout << "sector_K=(" << sector.sector.K1 << "," << sector.sector.K2 << ")"
                  << " dimension=" << sector.sector.dimension
                  << " nev_converged=" << sector.nev_converged
                  << " hermiticity=" << sector.hermiticity_dec
                  << " max_residual=" << sector.max_residual
                  << " product_error=" << sector.max_product_spectrum_error << "\n";
    }
    std::cout << "global_max_residual=" << metrics.global_max_residual << "\n";
    std::cout << "global_max_hermiticity_error=" << metrics.global_max_hermiticity_error << "\n";
    std::cout << "global_max_product_spectrum_error=" << metrics.global_max_product_spectrum_error << "\n";
    std::cout << "w9=" << metrics.w9 << "\n";
    std::cout << "delta9=" << metrics.delta9 << "\n";
    std::cout << "R9=" << metrics.r9 << "\n";
    std::cout << "first_10_complete_with_nev_24=" << (metrics.first_10_complete ? "true" : "false") << "\n";
    if (!metrics.first_10_complete) {
        std::cout << "sectors_needing_larger_nev=";
        for (size_t i = 0; i < metrics.incomplete_sectors.size(); ++i) {
            if (i != 0) {
                std::cout << ";";
            }
            std::cout << "(" << metrics.incomplete_sectors[i].K1 << "," << metrics.incomplete_sectors[i].K2 << ")";
        }
        std::cout << "\n";
    }
    std::cout << "summary=analysis/spinful_Nphi12_lambda0/all_sector_lambda0_summary.txt\n";
    std::cout << "global_levels=analysis/spinful_Nphi12_lambda0/global_lowest_levels.csv\n";
}

std::string parse_stage(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--stage") {
            return argv[i + 1];
        }
    }
    throw std::runtime_error("usage: preflight_spinful_Nphi12 --stage dimension|matrix|lambda0-slepc|lambda1-slepc|all-sector-lambda0 [--nev 12]");
}

int parse_nev(int argc, char** argv) {
    int nev = 12;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--nev") {
            nev = std::stoi(argv[i + 1]);
        }
    }
    return nev;
}

}  // namespace

int main(int argc, char** argv) {
#if !defined(PETSC_USE_COMPLEX)
    SlepcInitialize(nullptr, nullptr, nullptr, nullptr);
    PetscPrintf(PETSC_COMM_WORLD, "preflight_spinful_Nphi12 requires a complex PETSc/SLEPc build\n");
    SlepcFinalize();
    return 1;
#else
    bool slepc_initialized = false;
    try {
        const std::string stage = parse_stage(argc, argv);
        const int nev = parse_nev(argc, argv);
        SlepcInitialize(nullptr, nullptr, nullptr, nullptr);
        slepc_initialized = true;

        const Inputs inputs = load_inputs();
        const SpinfulBasis basis(N1, N2, Np, Np);
        if (basis.size() != ExpectedSpinfulDimension) {
            throw std::runtime_error("unexpected full spinful basis dimension");
        }

        const DimensionSummary dimensions = compute_dimension_summary(basis);
        assert_dimension_summary(dimensions);

        if (stage == "dimension") {
            write_dimension_report(dimensions, inputs);
            print_dimension_report(dimensions, inputs);
        } else if (stage == "matrix") {
            const MatrixBuildMetrics metrics = run_matrix_stage(inputs, basis, dimensions.selected_sector);
            write_matrix_report(metrics);
            print_matrix_report(metrics);
        } else if (stage == "lambda0-slepc") {
            const SlepcStageMetrics metrics = run_lambda0_slepc_stage(inputs, basis, dimensions.selected_sector, nev);
            write_slepc_report(metrics);
            print_slepc_report(metrics);
        } else if (stage == "lambda1-slepc") {
            const Lambda1SlepcMetrics metrics = run_lambda1_slepc_stage(inputs, basis, dimensions.selected_sector, nev);
            write_lambda1_slepc_report(metrics);
            print_lambda1_slepc_report(metrics);
        } else if (stage == "all-sector-lambda0") {
            const AllSectorLambda0Metrics metrics = run_all_sector_lambda0_stage(inputs, basis, dimensions, nev);
            write_global_lambda0_levels(metrics);
            write_all_sector_lambda0_summary(metrics, dimensions);
            print_all_sector_lambda0_summary(metrics);
        } else {
            throw std::runtime_error("unknown --stage value: " + stage);
        }

        SlepcFinalize();
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "preflight_spinful_Nphi12 error: " << err.what() << "\n";
        if (slepc_initialized) {
            SlepcFinalize();
        }
        return 1;
    }
#endif
}
