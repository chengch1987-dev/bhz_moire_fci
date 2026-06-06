#include "Basis.hpp"
#include "DensityOperatorInput.hpp"
#include "HamiltonianTermInput.hpp"
#include "SectorHamiltonianBuilder.hpp"
#include "SparseDiagonalization.hpp"
#include "StructureFactor.hpp"

#include <algorithm>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Args {
    int N1 = -1;
    int N2 = -1;
    int Ne = -1;
    std::string one_body;
    std::string two_body;
    std::string density_ops;
    std::vector<int> target_levels{0, 1, 2};
    std::string output;
    int num_eigs_per_sector = 10;
    int ncv = 40;
    int max_iter = 3000;
    double tol = 1e-10;
};

struct EigenstateRecord {
    int global_level = -1;
    double energy = 0.0;
    int K1 = 0;
    int K2 = 0;
    std::vector<std::complex<double>> eigenvector;
};

int parse_int_arg(const std::string& value, const std::string& name) {
    try {
        return std::stoi(value);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid integer for " + name + ": " + value);
    }
}

double parse_double_arg(const std::string& value, const std::string& name) {
    try {
        return std::stod(value);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid floating-point value for " + name + ": " + value);
    }
}

std::vector<int> parse_levels(const std::string& value) {
    std::vector<int> levels;
    std::stringstream stream(value);
    std::string field;
    while (std::getline(stream, field, ',')) {
        if (!field.empty()) {
            levels.push_back(parse_int_arg(field, "--target-levels"));
        }
    }
    if (levels.empty()) {
        throw std::invalid_argument("--target-levels must contain at least one level");
    }
    return levels;
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 >= argc) {
            throw std::invalid_argument("missing value for " + key);
        }
        const std::string value = argv[++i];
        if (key == "--N1") {
            args.N1 = parse_int_arg(value, key);
        } else if (key == "--N2") {
            args.N2 = parse_int_arg(value, key);
        } else if (key == "--Ne") {
            args.Ne = parse_int_arg(value, key);
        } else if (key == "--one-body") {
            args.one_body = value;
        } else if (key == "--two-body") {
            args.two_body = value;
        } else if (key == "--density-ops") {
            args.density_ops = value;
        } else if (key == "--target-levels") {
            args.target_levels = parse_levels(value);
        } else if (key == "--output") {
            args.output = value;
        } else if (key == "--num-eigs-per-sector") {
            args.num_eigs_per_sector = parse_int_arg(value, key);
        } else if (key == "--ncv") {
            args.ncv = parse_int_arg(value, key);
        } else if (key == "--max-iter") {
            args.max_iter = parse_int_arg(value, key);
        } else if (key == "--tol") {
            args.tol = parse_double_arg(value, key);
        } else {
            throw std::invalid_argument("unknown argument: " + key);
        }
    }
    if (args.N1 <= 0 || args.N2 <= 0 || args.Ne < 0 || args.one_body.empty() || args.two_body.empty() ||
        args.density_ops.empty() || args.output.empty()) {
        throw std::invalid_argument("required args: --N1 --N2 --Ne --one-body --two-body --density-ops --output");
    }
    return args;
}

std::string summary_path_for_output(const std::string& output) {
    const std::filesystem::path path(output);
    return (path.parent_path() / (path.stem().string() + "_summary.txt")).string();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        const int Norb = args.N1 * args.N2;
        const auto terms = HamiltonianTermInput::read(args.one_body, args.two_body, Norb);
        const auto density_ops = DensityOperatorInput::read_csv(args.density_ops, Norb);
        const FullBasis basis(args.N1, args.N2, args.Ne);

        std::vector<MomentumSector> sectors;
        sectors.reserve(static_cast<size_t>(Norb));
        for (int K2 = 0; K2 < args.N2; ++K2) {
            for (int K1 = 0; K1 < args.N1; ++K1) {
                sectors.emplace_back(basis, K1, K2);
            }
        }

        std::vector<EigenstateRecord> records;
        double max_hermiticity_error = 0.0;
        for (const auto& sector : sectors) {
            if (sector.size() == 0) {
                continue;
            }
            const SectorHamiltonianBuilder builder(sector, Norb);
            const auto matrix = builder.build_sparse(terms.one_body_terms, terms.two_body_terms);
            max_hermiticity_error = std::max(max_hermiticity_error, max_sparse_hermiticity_error(matrix));
            const int n_keep = std::min<int>(args.num_eigs_per_sector, static_cast<int>(sector.size()));
            const auto eig = diagonalize_sparse_hermitian_lowest(matrix, n_keep, args.ncv, args.max_iter, args.tol);
            for (size_t i = 0; i < eig.eigenvalues.size(); ++i) {
                records.push_back({-1, eig.eigenvalues[i], sector.K1(), sector.K2(), eig.eigenvectors[i]});
            }
        }

        std::sort(records.begin(), records.end(), [](const EigenstateRecord& lhs, const EigenstateRecord& rhs) {
            if (lhs.energy != rhs.energy) {
                return lhs.energy < rhs.energy;
            }
            if (lhs.K2 != rhs.K2) {
                return lhs.K2 < rhs.K2;
            }
            return lhs.K1 < rhs.K1;
        });
        for (size_t i = 0; i < records.size(); ++i) {
            records[i].global_level = static_cast<int>(i);
        }

        std::filesystem::create_directories(std::filesystem::path(args.output).parent_path());
        std::ofstream output(args.output);
        output << std::setprecision(17);
        output << "level_index,energy,K1,K2,q1,q2,Sq\n";

        struct LevelSummary {
            int level = -1;
            double energy = 0.0;
            int K1 = 0;
            int K2 = 0;
            double max_Sq = 0.0;
            int max_q1 = 0;
            int max_q2 = 0;
            double mean_Sq = 0.0;
        };
        std::vector<LevelSummary> summaries;

        for (const int target_level : args.target_levels) {
            if (target_level < 0 || target_level >= static_cast<int>(records.size())) {
                throw std::invalid_argument("requested target level is outside computed spectrum");
            }
            const auto& record = records[static_cast<size_t>(target_level)];
            const auto points = compute_projected_structure_factor(
                basis, sectors, record.K1, record.K2, record.eigenvector, density_ops
            );

            LevelSummary summary;
            summary.level = target_level;
            summary.energy = record.energy;
            summary.K1 = record.K1;
            summary.K2 = record.K2;
            double sum_Sq = 0.0;
            for (const auto& point : points) {
                output << target_level << "," << record.energy << "," << record.K1 << "," << record.K2 << ","
                       << point.q1 << "," << point.q2 << "," << point.Sq << "\n";
                sum_Sq += point.Sq;
                if (point.Sq > summary.max_Sq) {
                    summary.max_Sq = point.Sq;
                    summary.max_q1 = point.q1;
                    summary.max_q2 = point.q2;
                }
            }
            summary.mean_Sq = points.empty() ? std::numeric_limits<double>::quiet_NaN() : sum_Sq / static_cast<double>(points.size());
            summaries.push_back(summary);
        }

        std::ofstream summary_output(summary_path_for_output(args.output));
        summary_output << std::setprecision(17);
        summary_output << "N1=" << args.N1 << "\n";
        summary_output << "N2=" << args.N2 << "\n";
        summary_output << "Ne=" << args.Ne << "\n";
        summary_output << "Norb=" << Norb << "\n";
        summary_output << "selected_levels=";
        for (size_t i = 0; i < args.target_levels.size(); ++i) {
            if (i > 0) {
                summary_output << ",";
            }
            summary_output << args.target_levels[i];
        }
        summary_output << "\n";
        summary_output << "num_eigs_per_sector=" << args.num_eigs_per_sector << "\n";
        summary_output << "ncv=" << args.ncv << "\n";
        summary_output << "max_iter=" << args.max_iter << "\n";
        summary_output << "tolerance=" << args.tol << "\n";
        summary_output << "max_hermiticity_error=" << max_hermiticity_error << "\n";
        summary_output << "level,energy,K1,K2,max_Sq,max_q1,max_q2,mean_Sq,bragg_like_ratio\n";
        for (const auto& summary : summaries) {
            const double ratio = summary.mean_Sq > 0.0 ? summary.max_Sq / summary.mean_Sq : std::numeric_limits<double>::infinity();
            summary_output << summary.level << "," << summary.energy << "," << summary.K1 << "," << summary.K2 << ","
                           << summary.max_Sq << "," << summary.max_q1 << "," << summary.max_q2 << ","
                           << summary.mean_Sq << "," << ratio << "\n";
        }
        summary_output << "bragg_like_note=large max_Sq/mean_Sq ratios are only diagnostics, not automatic phase labels\n";

        std::cout << "wrote " << args.output << "\n";
        std::cout << "max_hermiticity_error=" << max_hermiticity_error << "\n";
    } catch (const std::exception& err) {
        std::cerr << "run_structure_factor: " << err.what() << "\n";
        return 1;
    }
    return 0;
}
