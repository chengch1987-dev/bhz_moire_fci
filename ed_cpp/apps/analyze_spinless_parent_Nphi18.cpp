#include "Basis.hpp"
#include "DenseDiagonalization.hpp"
#include "HamiltonianTermInput.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr int N1 = 3;
constexpr int N2 = 6;
constexpr int Ne = 6;
constexpr int Norb = N1 * N2;
constexpr size_t ExpectedDimension = 18564;
constexpr double HermiticityTolerance = 1e-12;

using Momentum = std::pair<int, int>;

struct Level {
    double energy = 0.0;
    int K1 = 0;
    int K2 = 0;
    int sector_rank = 0;
};

struct SectorSpectrum {
    int K1 = 0;
    int K2 = 0;
    size_t dimension = 0;
    double hermiticity_error = 0.0;
    std::vector<double> eigenvalues;
};

struct InputPaths {
    std::filesystem::path one_body;
    std::filesystem::path two_body;
    std::filesystem::path summary;
    std::string source_label;
    bool exact_python_benchmark_inputs = false;
};

struct PythonComparison {
    bool available = false;
    std::filesystem::path reference_path;
    std::filesystem::path output_path;
    size_t compared_levels = 0;
    double max_abs_difference = 0.0;
    bool sector_labels_match = true;
    double python_w3 = 0.0;
    double python_delta3 = 0.0;
    double python_r3 = 0.0;
};

struct ParentMetrics {
    InputPaths inputs;
    std::vector<SectorSpectrum> sectors;
    std::vector<Level> global_levels;
    size_t sector_dimension_sum = 0;
    double max_hermiticity_error = 0.0;
    double w3 = 0.0;
    double delta3 = 0.0;
    double r3 = 0.0;
    PythonComparison python_comparison;
};

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

std::filesystem::path output_dir() {
    return repo_path("analysis/spinless_parent_Nphi18");
}

void ensure_output_dir() {
    std::filesystem::create_directories(output_dir());
}

bool path_exists(const std::filesystem::path& path) {
    return std::filesystem::exists(path);
}

InputPaths choose_input_paths() {
    const std::filesystem::path scan_prefix =
        repo_path("figures/ed/scan_qwz_projected/inputs/qwz_projected_3x6_Ne6_flat_gaussian_alpha10_g1");
    InputPaths scan{
        scan_prefix.string() + "_one_body.csv",
        scan_prefix.string() + "_two_body.csv",
        scan_prefix.string() + "_summary.txt",
        "figures/ed/scan_qwz_projected flat gaussian alpha=10 benchmark inputs",
        true,
    };
    if (path_exists(scan.one_body) && path_exists(scan.two_body) && path_exists(scan.summary)) {
        return scan;
    }

    const std::filesystem::path data_prefix =
        repo_path("data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x6");
    return {
        data_prefix.string() + "_one_body.csv",
        data_prefix.string() + "_two_body.csv",
        data_prefix.string() + "_summary.txt",
        "data/ed_inputs fallback inputs",
        false,
    };
}

std::string sector_filename(int K1, int K2) {
    return "spinless_sector_levels_K1_" + std::to_string(K1) + "_K2_" + std::to_string(K2) + ".csv";
}

void write_sector_levels(const SectorSpectrum& sector) {
    ensure_output_dir();
    std::ofstream out(output_dir() / sector_filename(sector.K1, sector.K2));
    if (!out) {
        throw std::runtime_error("failed to write spinless Nphi18 sector levels");
    }
    out << std::setprecision(17);
    out << "# system=N1xN2_3x6_Ne6\n";
    out << "# K1=" << sector.K1 << "\n";
    out << "# K2=" << sector.K2 << "\n";
    out << "# dimension=" << sector.dimension << "\n";
    out << "# hermiticity_error=" << sector.hermiticity_error << "\n";
    out << "sector_rank,energy\n";
    for (size_t i = 0; i < sector.eigenvalues.size(); ++i) {
        out << i << "," << sector.eigenvalues[i] << "\n";
    }
}

ParentMetrics analyze_parent() {
    ParentMetrics metrics;
    metrics.inputs = choose_input_paths();
    if (!path_exists(metrics.inputs.one_body) || !path_exists(metrics.inputs.two_body)) {
        throw std::runtime_error("missing Nphi18 spinless input files");
    }

    const auto terms = HamiltonianTermInput::read(
        metrics.inputs.one_body.string(),
        metrics.inputs.two_body.string(),
        Norb
    );
    const FullBasis basis(N1, N2, Ne);

    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const MomentumSector sector(basis, K1, K2);
            const SectorHamiltonianBuilder builder(sector, Norb);
            const auto sparse = builder.build_sparse(terms.one_body_terms, terms.two_body_terms);
            const auto dense = to_eigen_dense_hermitian(sparse);
            const double hermiticity_error = max_hermiticity_error(dense);
            if (hermiticity_error > HermiticityTolerance) {
                throw std::runtime_error("spinless Nphi18 sector exceeded Hermiticity tolerance");
            }

            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> solver(dense, Eigen::EigenvaluesOnly);
            if (solver.info() != Eigen::Success) {
                throw std::runtime_error("spinless Nphi18 dense diagonalization failed");
            }

            SectorSpectrum spectrum;
            spectrum.K1 = K1;
            spectrum.K2 = K2;
            spectrum.dimension = sector.size();
            spectrum.hermiticity_error = hermiticity_error;
            spectrum.eigenvalues.reserve(static_cast<size_t>(solver.eigenvalues().size()));
            for (Eigen::Index i = 0; i < solver.eigenvalues().size(); ++i) {
                const double value = solver.eigenvalues()(i);
                if (!std::isfinite(value)) {
                    throw std::runtime_error("spinless Nphi18 produced a non-finite eigenvalue");
                }
                spectrum.eigenvalues.push_back(value);
                metrics.global_levels.push_back({value, K1, K2, static_cast<int>(i)});
            }

            metrics.sector_dimension_sum += spectrum.dimension;
            metrics.max_hermiticity_error = std::max(metrics.max_hermiticity_error, hermiticity_error);
            write_sector_levels(spectrum);
            metrics.sectors.push_back(std::move(spectrum));
        }
    }

    if (metrics.sector_dimension_sum != ExpectedDimension) {
        throw std::runtime_error("spinless Nphi18 sector dimensions do not sum to 18564");
    }

    std::sort(metrics.global_levels.begin(), metrics.global_levels.end(), [](const Level& lhs, const Level& rhs) {
        return std::tie(lhs.energy, lhs.K2, lhs.K1, lhs.sector_rank) <
               std::tie(rhs.energy, rhs.K2, rhs.K1, rhs.sector_rank);
    });
    if (metrics.global_levels.size() < 4) {
        throw std::runtime_error("not enough Nphi18 levels for three-state diagnostics");
    }
    metrics.w3 = metrics.global_levels[2].energy - metrics.global_levels[0].energy;
    metrics.delta3 = metrics.global_levels[3].energy - metrics.global_levels[2].energy;
    metrics.r3 = metrics.w3 > 0.0 ? metrics.delta3 / metrics.w3 : std::numeric_limits<double>::infinity();
    return metrics;
}

struct PythonRow {
    int K1 = 0;
    int K2 = 0;
    int level_index = 0;
    double energy = 0.0;
};

std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(field);
    }
    return fields;
}

std::vector<PythonRow> read_python_reference_rows(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input) {
        return {};
    }
    std::vector<PythonRow> rows;
    std::string line;
    bool saw_header = false;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        if (!saw_header) {
            saw_header = true;
            continue;
        }
        const auto fields = split_csv(line);
        if (fields.size() < 9) {
            throw std::runtime_error("Python reference row has too few columns");
        }
        rows.push_back({
            std::stoi(fields[4]),
            std::stoi(fields[5]),
            std::stoi(fields[7]),
            std::stod(fields[8]),
        });
    }
    return rows;
}

std::map<Momentum, const SectorSpectrum*> sector_map(const std::vector<SectorSpectrum>& sectors) {
    std::map<Momentum, const SectorSpectrum*> by_k;
    for (const auto& sector : sectors) {
        by_k[{sector.K1, sector.K2}] = &sector;
    }
    return by_k;
}

void fill_python_diagnostics(PythonComparison& comparison, const std::vector<PythonRow>& rows) {
    std::vector<Level> levels;
    levels.reserve(rows.size());
    for (const auto& row : rows) {
        levels.push_back({row.energy, row.K1, row.K2, row.level_index});
    }
    std::sort(levels.begin(), levels.end(), [](const Level& lhs, const Level& rhs) {
        return std::tie(lhs.energy, lhs.K2, lhs.K1, lhs.sector_rank) <
               std::tie(rhs.energy, rhs.K2, rhs.K1, rhs.sector_rank);
    });
    if (levels.size() >= 4) {
        comparison.python_w3 = levels[2].energy - levels[0].energy;
        comparison.python_delta3 = levels[3].energy - levels[2].energy;
        comparison.python_r3 = comparison.python_w3 > 0.0
            ? comparison.python_delta3 / comparison.python_w3
            : std::numeric_limits<double>::infinity();
    }
}

PythonComparison compare_python_reference(const ParentMetrics& metrics) {
    PythonComparison comparison;
    comparison.reference_path =
        repo_path("figures/ed/scan_qwz_projected/spectra/3x6_Ne6_flat_gaussian_alpha10_g1_spectrum.csv");
    comparison.output_path = output_dir() / "python_cpp_spectrum_comparison.txt";
    const auto rows = read_python_reference_rows(comparison.reference_path);
    if (rows.empty()) {
        return comparison;
    }

    const auto by_k = sector_map(metrics.sectors);
    comparison.available = true;
    comparison.compared_levels = rows.size();
    for (const auto& row : rows) {
        const auto it = by_k.find({row.K1, row.K2});
        if (it == by_k.end()) {
            comparison.sector_labels_match = false;
            continue;
        }
        const auto& eigenvalues = it->second->eigenvalues;
        if (row.level_index < 0 || static_cast<size_t>(row.level_index) >= eigenvalues.size()) {
            comparison.sector_labels_match = false;
            continue;
        }
        comparison.max_abs_difference = std::max(
            comparison.max_abs_difference,
            std::abs(eigenvalues[static_cast<size_t>(row.level_index)] - row.energy)
        );
    }
    fill_python_diagnostics(comparison, rows);
    return comparison;
}

void write_python_comparison(const PythonComparison& comparison) {
    ensure_output_dir();
    std::ofstream out(comparison.output_path);
    if (!out) {
        throw std::runtime_error("failed to write Python/C++ spectrum comparison");
    }
    out << std::setprecision(17);
    out << "python_reference_spectrum_available=" << (comparison.available ? "true" : "false") << "\n";
    out << "python_reference_path=" << comparison.reference_path.string() << "\n";
    if (comparison.available) {
        out << "compared_levels=" << comparison.compared_levels << "\n";
        out << "max_abs_energy_difference=" << comparison.max_abs_difference << "\n";
        out << "sector_labels_match=" << (comparison.sector_labels_match ? "true" : "false") << "\n";
        out << "python_w3=" << comparison.python_w3 << "\n";
        out << "python_delta3=" << comparison.python_delta3 << "\n";
        out << "python_R3=" << comparison.python_r3 << "\n";
    }
}

std::string conclusion_for(const ParentMetrics& metrics) {
    if (metrics.r3 > 5.0) {
        return "The C++ spinless code reproduces the expected stronger isolation at 3x6; the weak 3x4 spinful lambda=0 manifold is therefore a finite-size/product-spectrum crowding issue, not evidence of a C++ implementation error.";
    }
    return "The C++ 3x6 result does not show the expected strong isolation and needs further investigation.";
}

void write_global_levels(const ParentMetrics& metrics) {
    ensure_output_dir();
    std::ofstream out(output_dir() / "spinless_global_lowest_levels.csv");
    if (!out) {
        throw std::runtime_error("failed to write Nphi18 global lowest levels");
    }
    out << std::setprecision(17);
    out << "global_rank,energy,K1,K2,sector_rank\n";
    const size_t n = std::min<size_t>(50, metrics.global_levels.size());
    for (size_t i = 0; i < n; ++i) {
        const auto& level = metrics.global_levels[i];
        out << i << ","
            << level.energy << ","
            << level.K1 << ","
            << level.K2 << ","
            << level.sector_rank << "\n";
    }
}

void write_summary(const ParentMetrics& metrics) {
    ensure_output_dir();
    std::ofstream out(output_dir() / "spinless_parent_Nphi18_summary.txt");
    if (!out) {
        throw std::runtime_error("failed to write Nphi18 spinless parent summary");
    }
    out << std::setprecision(17);
    out << "system=N1xN2_3x6_Ne6\n";
    out << "Nphi=18\n";
    out << "input_source=" << metrics.inputs.source_label << "\n";
    out << "input_one_body=" << metrics.inputs.one_body.string() << "\n";
    out << "input_two_body=" << metrics.inputs.two_body.string() << "\n";
    out << "exact_python_benchmark_inputs=" << (metrics.inputs.exact_python_benchmark_inputs ? "true" : "false") << "\n";
    out << "total_hilbert_dimension=" << metrics.sector_dimension_sum << "\n";
    out << "max_hermiticity_error=" << metrics.max_hermiticity_error << "\n";
    out << "w3=" << metrics.w3 << "\n";
    out << "delta3=" << metrics.delta3 << "\n";
    out << "R3=" << metrics.r3 << "\n";
    out << "previous_3x4_Ne4_R3=1.1483630156902453\n";
    out << "lowest_three_spinless_states=rank,energy,K1,K2,sector_rank\n";
    for (size_t i = 0; i < 3; ++i) {
        const auto& level = metrics.global_levels[i];
        out << i << "," << level.energy << "," << level.K1 << "," << level.K2 << "," << level.sector_rank << "\n";
    }
    out << "first_state_above_three=rank,energy,K1,K2,sector_rank\n";
    const auto& fourth = metrics.global_levels[3];
    out << "3," << fourth.energy << "," << fourth.K1 << "," << fourth.K2 << "," << fourth.sector_rank << "\n";
    out << "python_reference_spectrum_available=" << (metrics.python_comparison.available ? "true" : "false") << "\n";
    if (metrics.python_comparison.available) {
        out << "python_reference_path=" << metrics.python_comparison.reference_path.string() << "\n";
        out << "python_cpp_compared_levels=" << metrics.python_comparison.compared_levels << "\n";
        out << "python_cpp_max_abs_energy_difference=" << metrics.python_comparison.max_abs_difference << "\n";
        out << "python_cpp_sector_labels_match=" << (metrics.python_comparison.sector_labels_match ? "true" : "false") << "\n";
        out << "python_w3=" << metrics.python_comparison.python_w3 << "\n";
        out << "python_delta3=" << metrics.python_comparison.python_delta3 << "\n";
        out << "python_R3=" << metrics.python_comparison.python_r3 << "\n";
    } else {
        out << "python_reference_note=Python reference spectrum available: no; C++ zero-flux diagnostic only.\n";
    }
    out << "conclusion=" << conclusion_for(metrics) << "\n";
    out << "sector_dimensions=K1,K2,dimension,hermiticity_error,eigenvalue_count,lowest_0,lowest_1,lowest_2,lowest_3,lowest_4\n";
    for (const auto& sector : metrics.sectors) {
        out << sector.K1 << "," << sector.K2 << "," << sector.dimension << ","
            << sector.hermiticity_error << "," << sector.eigenvalues.size();
        const size_t n = std::min<size_t>(5, sector.eigenvalues.size());
        for (size_t i = 0; i < n; ++i) {
            out << "," << sector.eigenvalues[i];
        }
        out << "\n";
    }
    out << "lowest_50_global_levels=rank,energy,K1,K2,sector_rank\n";
    const size_t n = std::min<size_t>(50, metrics.global_levels.size());
    for (size_t i = 0; i < n; ++i) {
        const auto& level = metrics.global_levels[i];
        out << i << "," << level.energy << "," << level.K1 << "," << level.K2 << "," << level.sector_rank << "\n";
    }
}

void print_summary(const ParentMetrics& metrics) {
    std::cout << std::setprecision(17);
    std::cout << "spinless_parent_system=N1xN2_3x6_Ne6\n";
    std::cout << "input_source=" << metrics.inputs.source_label << "\n";
    std::cout << "sector_dimension_sum=" << metrics.sector_dimension_sum << "\n";
    std::cout << "max_hermiticity_error=" << metrics.max_hermiticity_error << "\n";
    std::cout << "w3=" << metrics.w3 << "\n";
    std::cout << "delta3=" << metrics.delta3 << "\n";
    std::cout << "R3=" << metrics.r3 << "\n";
    for (size_t i = 0; i < 3; ++i) {
        const auto& level = metrics.global_levels[i];
        std::cout << "lowest_spinless_" << i << "=" << level.energy
                  << " K=(" << level.K1 << "," << level.K2 << ")"
                  << " sector_rank=" << level.sector_rank << "\n";
    }
    const auto& fourth = metrics.global_levels[3];
    std::cout << "first_above_three=" << fourth.energy
              << " K=(" << fourth.K1 << "," << fourth.K2 << ")"
              << " sector_rank=" << fourth.sector_rank << "\n";
    std::cout << "python_reference_spectrum_available="
              << (metrics.python_comparison.available ? "true" : "false") << "\n";
    if (metrics.python_comparison.available) {
        std::cout << "python_cpp_compared_levels=" << metrics.python_comparison.compared_levels << "\n";
        std::cout << "python_cpp_max_abs_energy_difference=" << metrics.python_comparison.max_abs_difference << "\n";
        std::cout << "python_cpp_sector_labels_match="
                  << (metrics.python_comparison.sector_labels_match ? "true" : "false") << "\n";
    } else {
        std::cout << "Python reference spectrum available: no; C++ zero-flux diagnostic only.\n";
    }
    std::cout << "conclusion=" << conclusion_for(metrics) << "\n";
    std::cout << "summary=analysis/spinless_parent_Nphi18/spinless_parent_Nphi18_summary.txt\n";
    std::cout << "global_levels=analysis/spinless_parent_Nphi18/spinless_global_lowest_levels.csv\n";
}

}  // namespace

int main() {
    ParentMetrics metrics = analyze_parent();
    metrics.python_comparison = compare_python_reference(metrics);
    write_python_comparison(metrics.python_comparison);
    write_global_levels(metrics);
    write_summary(metrics);
    print_summary(metrics);
    return 0;
}
