#include "Basis.hpp"
#include "HamiltonianTermInput.hpp"
#include "ManyBodyChern.hpp"
#include "MomentumSector.hpp"
#include "PhysicalManyBodyOverlap.hpp"
#include "SectorHamiltonianBuilder.hpp"
#include "SparseDiagonalization.hpp"
#include "TwistOrbitalOverlapInput.hpp"

#include <algorithm>
#include <cmath>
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
    std::string manifest;
    int manifold_size = 3;
    std::string output_prefix;
    int num_eigs_per_sector = 10;
    int ncv = 40;
    int max_iter = 3000;
    double tol = 1e-10;
    std::string overlap_mode = "coefficient";
    std::string orbital_overlap_csv;
};

struct ManifestRow {
    int i = 0;
    int j = 0;
    double theta1 = 0.0;
    double theta2 = 0.0;
    std::string one_body_path;
    std::string two_body_path;
};

struct CandidateState {
    double energy = 0.0;
    int K1 = 0;
    int K2 = 0;
    int sector_dim = 0;
    ComplexVector embedded;
};

struct GridPoint {
    ManifestRow manifest;
    std::vector<CandidateState> selected;
    double E0 = 0.0;
    double E1 = 0.0;
    double E2 = 0.0;
    double E3 = 0.0;
    double ground_manifold_width = 0.0;
    double gap_after_three = 0.0;
    double gap_ratio = 0.0;
    double max_hermiticity_error = 0.0;
    int nconv_min = std::numeric_limits<int>::max();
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

Args parse_args(int argc, char** argv) {
    Args args;
    for (int k = 1; k < argc; ++k) {
        const std::string key = argv[k];
        if (k + 1 >= argc) {
            throw std::invalid_argument("missing value for " + key);
        }
        const std::string value = argv[++k];
        if (key == "--N1") {
            args.N1 = parse_int_arg(value, key);
        } else if (key == "--N2") {
            args.N2 = parse_int_arg(value, key);
        } else if (key == "--Ne") {
            args.Ne = parse_int_arg(value, key);
        } else if (key == "--manifest") {
            args.manifest = value;
        } else if (key == "--manifold-size") {
            args.manifold_size = parse_int_arg(value, key);
        } else if (key == "--output-prefix") {
            args.output_prefix = value;
        } else if (key == "--num-eigs-per-sector") {
            args.num_eigs_per_sector = parse_int_arg(value, key);
        } else if (key == "--ncv") {
            args.ncv = parse_int_arg(value, key);
        } else if (key == "--max-iter") {
            args.max_iter = parse_int_arg(value, key);
        } else if (key == "--tol") {
            args.tol = parse_double_arg(value, key);
        } else if (key == "--overlap-mode") {
            args.overlap_mode = value;
        } else if (key == "--orbital-overlap-csv") {
            args.orbital_overlap_csv = value;
        } else {
            throw std::invalid_argument("unknown argument: " + key);
        }
    }
    if (args.N1 <= 0 || args.N2 <= 0 || args.Ne < 0 || args.manifest.empty() || args.output_prefix.empty() ||
        args.manifold_size <= 0 || args.num_eigs_per_sector <= 0) {
        throw std::invalid_argument("required args: --N1 --N2 --Ne --manifest --manifold-size --output-prefix");
    }
    if (args.overlap_mode != "coefficient" && args.overlap_mode != "physical") {
        throw std::invalid_argument("--overlap-mode must be coefficient or physical");
    }
    if (args.overlap_mode == "physical" && args.orbital_overlap_csv.empty()) {
        throw std::invalid_argument("--overlap-mode physical requires --orbital-overlap-csv");
    }
    return args;
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(field);
    }
    return fields;
}

std::vector<ManifestRow> read_manifest(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("could not open manifest: " + path);
    }
    std::string line;
    if (!std::getline(input, line)) {
        throw std::runtime_error("manifest is empty: " + path);
    }
    std::vector<ManifestRow> rows;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        const auto fields = split_csv_line(line);
        if (fields.size() != 6) {
            throw std::runtime_error("manifest row must have 6 columns");
        }
        rows.push_back({
            parse_int_arg(fields[0], "manifest i"),
            parse_int_arg(fields[1], "manifest j"),
            parse_double_arg(fields[2], "manifest theta1"),
            parse_double_arg(fields[3], "manifest theta2"),
            fields[4],
            fields[5],
        });
    }
    if (rows.empty()) {
        throw std::runtime_error("manifest has no data rows: " + path);
    }
    return rows;
}

int infer_Ntheta(const std::vector<ManifestRow>& rows) {
    int max_i = 0;
    int max_j = 0;
    for (const auto& row : rows) {
        max_i = std::max(max_i, row.i);
        max_j = std::max(max_j, row.j);
    }
    if (max_i != max_j) {
        throw std::runtime_error("manifest grid is not square");
    }
    const int Ntheta = max_i + 1;
    if (static_cast<int>(rows.size()) != Ntheta * Ntheta) {
        throw std::runtime_error("manifest row count does not match inferred square twist grid");
    }
    return Ntheta;
}

size_t grid_index(int i, int j, int Ntheta) {
    return static_cast<size_t>(i + Ntheta * j);
}

GridPoint solve_grid_point(
    const Args& args,
    const ManifestRow& manifest,
    const FullBasis& basis,
    const std::vector<MomentumSector>& sectors,
    const std::unordered_map<uint64_t, size_t>& full_index
) {
    const int Norb = args.N1 * args.N2;
    const auto terms = HamiltonianTermInput::read(manifest.one_body_path, manifest.two_body_path, Norb);
    std::vector<CandidateState> candidates;
    GridPoint point;
    point.manifest = manifest;
    point.max_hermiticity_error = 0.0;

    for (const auto& sector : sectors) {
        if (sector.size() == 0) {
            continue;
        }
        const SectorHamiltonianBuilder builder(sector, Norb);
        const auto matrix = builder.build_sparse(terms.one_body_terms, terms.two_body_terms);
        point.max_hermiticity_error = std::max(point.max_hermiticity_error, max_sparse_hermiticity_error(matrix));
        const int n_keep = std::min<int>(args.num_eigs_per_sector, static_cast<int>(sector.size()));
        const auto eig = diagonalize_sparse_hermitian_lowest(matrix, n_keep, args.ncv, args.max_iter, args.tol);
        point.nconv_min = std::min(point.nconv_min, eig.nconv);
        for (size_t eig_idx = 0; eig_idx < eig.eigenvalues.size(); ++eig_idx) {
            candidates.push_back({
                eig.eigenvalues[eig_idx],
                sector.K1(),
                sector.K2(),
                static_cast<int>(sector.size()),
                embed_sector_vector(sector, eig.eigenvectors[eig_idx], basis.size(), full_index),
            });
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const CandidateState& lhs, const CandidateState& rhs) {
        if (lhs.energy != rhs.energy) {
            return lhs.energy < rhs.energy;
        }
        if (lhs.K2 != rhs.K2) {
            return lhs.K2 < rhs.K2;
        }
        return lhs.K1 < rhs.K1;
    });
    if (static_cast<int>(candidates.size()) < args.manifold_size + 1) {
        throw std::runtime_error("not enough global eigenstates to compute manifold gap");
    }
    point.selected.assign(candidates.begin(), candidates.begin() + args.manifold_size);
    point.E0 = candidates[0].energy;
    point.E1 = candidates[1].energy;
    point.E2 = candidates[2].energy;
    point.E3 = candidates[3].energy;
    point.ground_manifold_width = candidates[2].energy - candidates[0].energy;
    point.gap_after_three = candidates[3].energy - candidates[2].energy;
    point.gap_ratio = point.gap_after_three / std::max(point.ground_manifold_width, 1e-14);
    return point;
}

ManifoldVectors manifold_vectors(const GridPoint& point) {
    ManifoldVectors vectors;
    vectors.reserve(point.selected.size());
    for (const auto& state : point.selected) {
        vectors.push_back(state.embedded);
    }
    return vectors;
}

std::string path_with_suffix(const std::string& prefix, const std::string& suffix) {
    return prefix + suffix;
}

void write_grid_csv(const std::string& path, const std::vector<GridPoint>& points) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream output(path);
    output << std::setprecision(17);
    output << "i,j,theta1,theta2,E0,E1,E2,E3,ground_manifold_width,gap_after_three,gap_ratio,"
              "K1_0,K2_0,K1_1,K2_1,K1_2,K2_2,max_hermiticity_error,nconv_min\n";
    for (const auto& point : points) {
        output << point.manifest.i << "," << point.manifest.j << "," << point.manifest.theta1 << "," << point.manifest.theta2 << ","
               << point.E0 << "," << point.E1 << "," << point.E2 << "," << point.E3 << ","
               << point.ground_manifold_width << "," << point.gap_after_three << "," << point.gap_ratio << ","
               << point.selected[0].K1 << "," << point.selected[0].K2 << ","
               << point.selected[1].K1 << "," << point.selected[1].K2 << ","
               << point.selected[2].K1 << "," << point.selected[2].K2 << ","
               << point.max_hermiticity_error << "," << point.nconv_min << "\n";
    }
}

void write_link_csv(const std::string& path, const std::vector<LinkValue>& links1, const std::vector<LinkValue>& links2, int Ntheta) {
    std::ofstream output(path);
    output << std::setprecision(17);
    output << "i,j,dir,abs_det,arg_det\n";
    for (int j = 0; j < Ntheta; ++j) {
        for (int i = 0; i < Ntheta; ++i) {
            const size_t idx = grid_index(i, j, Ntheta);
            output << i << "," << j << ",theta1," << links1[idx].abs_det << "," << links1[idx].arg_det << "\n";
            output << i << "," << j << ",theta2," << links2[idx].abs_det << "," << links2[idx].arg_det << "\n";
        }
    }
}

void write_plaquette_csv(const std::string& path, const std::vector<PlaquetteValue>& plaquettes, int Ntheta) {
    std::ofstream output(path);
    output << std::setprecision(17);
    output << "i,j,berry_phase\n";
    for (int j = 0; j < Ntheta; ++j) {
        for (int i = 0; i < Ntheta; ++i) {
            output << i << "," << j << "," << plaquettes[grid_index(i, j, Ntheta)].berry_phase << "\n";
        }
    }
}

void write_report(
    const std::string& path,
    const Args& args,
    int Ntheta,
    double chern,
    double min_abs_link_det,
    double max_abs_plaquette_phase,
    const std::vector<GridPoint>& points
) {
    const long nearest = std::lround(chern);
    const double deviation = std::abs(chern - static_cast<double>(nearest));
    double min_gap = std::numeric_limits<double>::infinity();
    double max_width = 0.0;
    double min_ratio = std::numeric_limits<double>::infinity();
    for (const auto& point : points) {
        min_gap = std::min(min_gap, point.gap_after_three);
        max_width = std::max(max_width, point.ground_manifold_width);
        min_ratio = std::min(min_ratio, point.gap_ratio);
    }
    std::ofstream output(path);
    output << std::setprecision(17);
    output << "# Many-Body Non-Abelian Chern Diagnostic\n\n";
    if (args.overlap_mode == "physical") {
        output << "This is the physical-overlap-corrected non-Abelian FHS many-body Chern number on the twist-angle torus.\n\n";
    } else {
        output << "This is a coefficient-basis non-Abelian Chern calculation using the fixed occupation-label ED basis. It does not yet include a separate correction for twist-dependent single-particle orbital overlaps.\n\n";
    }
    output << "## Parameters\n\n";
    output << "- N1=" << args.N1 << ", N2=" << args.N2 << ", Ne=" << args.Ne << "\n";
    output << "- Ntheta=" << Ntheta << "\n";
    output << "- manifold_size=" << args.manifold_size << "\n";
    output << "- overlap_mode=" << args.overlap_mode << "\n";
    output << "- num_eigs_per_sector=" << args.num_eigs_per_sector << ", ncv=" << args.ncv << ", max_iter=" << args.max_iter << ", tol=" << args.tol << "\n\n";
    output << "## Chern Diagnostic\n\n";
    if (args.overlap_mode == "physical") {
        output << "- physical Chern number: " << chern << "\n";
    }
    output << "- computed Chern number: " << chern << "\n";
    output << "- nearest integer: " << nearest << "\n";
    output << "- deviation from nearest integer: " << deviation << "\n";
    output << "- min_abs_link_det: " << min_abs_link_det << "\n";
    output << "- max_abs_plaquette_phase: " << max_abs_plaquette_phase << "\n";
    output << "- minimum gap_after_three: " << min_gap << "\n";
    output << "- maximum ground_manifold_width: " << max_width << "\n";
    output << "- minimum gap_ratio: " << min_ratio << "\n";
    output << "- three-state manifold isolated over twist torus: " << (min_gap > 0.0 ? "true" : "false") << "\n";
    if (min_abs_link_det < 1e-8) {
        output << "- warning: at least one determinant link has |det(M)| < 1e-8; the subspace overlap is nearly singular.\n";
    }
    output << "\nNo entanglement spectrum, PETSc/SLEPc backend, continuum BHZ calculation, or final FCI claim was added.\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        constexpr double pi = 3.141592653589793238462643383279502884;
        const Args args = parse_args(argc, argv);
        const auto manifest_rows = read_manifest(args.manifest);
        const int Ntheta = infer_Ntheta(manifest_rows);
        std::vector<ManifestRow> grid(static_cast<size_t>(Ntheta * Ntheta));
        for (const auto& row : manifest_rows) {
            grid[grid_index(row.i, row.j, Ntheta)] = row;
        }

        const FullBasis basis(args.N1, args.N2, args.Ne);
        const auto full_index = build_full_basis_index(basis);
        std::vector<uint64_t> full_basis_states;
        full_basis_states.reserve(basis.states().size());
        for (const auto& info : basis.states()) {
            full_basis_states.push_back(info.state);
        }
        TwistOrbitalOverlapInput orbital_overlaps;
        if (args.overlap_mode == "physical") {
            orbital_overlaps = TwistOrbitalOverlapInput::read_csv(args.orbital_overlap_csv, Ntheta, args.N1 * args.N2);
        }
        std::vector<MomentumSector> sectors;
        sectors.reserve(static_cast<size_t>(args.N1 * args.N2));
        for (int K2 = 0; K2 < args.N2; ++K2) {
            for (int K1 = 0; K1 < args.N1; ++K1) {
                sectors.emplace_back(basis, K1, K2);
            }
        }

        std::vector<GridPoint> points;
        points.reserve(grid.size());
        for (const auto& row : grid) {
            points.push_back(solve_grid_point(args, row, basis, sectors, full_index));
        }

        std::vector<ManifoldVectors> manifolds;
        manifolds.reserve(points.size());
        for (const auto& point : points) {
            manifolds.push_back(manifold_vectors(point));
        }

        std::vector<LinkValue> links1(static_cast<size_t>(Ntheta * Ntheta));
        std::vector<LinkValue> links2(static_cast<size_t>(Ntheta * Ntheta));
        double min_abs_link_det = std::numeric_limits<double>::infinity();
        for (int j = 0; j < Ntheta; ++j) {
            for (int i = 0; i < Ntheta; ++i) {
                const size_t idx = grid_index(i, j, Ntheta);
                const size_t idx_e1 = grid_index((i + 1) % Ntheta, j, Ntheta);
                const size_t idx_e2 = grid_index(i, (j + 1) % Ntheta, Ntheta);
                if (args.overlap_mode == "physical") {
                    links1[idx] = physical_determinant_link(
                        manifolds[idx],
                        manifolds[idx_e1],
                        full_basis_states,
                        full_index,
                        orbital_overlaps.terms_for_link(i, j, 1)
                    );
                    links2[idx] = physical_determinant_link(
                        manifolds[idx],
                        manifolds[idx_e2],
                        full_basis_states,
                        full_index,
                        orbital_overlaps.terms_for_link(i, j, 2)
                    );
                } else {
                    links1[idx] = determinant_link(manifolds[idx], manifolds[idx_e1]);
                    links2[idx] = determinant_link(manifolds[idx], manifolds[idx_e2]);
                }
                min_abs_link_det = std::min(min_abs_link_det, links1[idx].abs_det);
                min_abs_link_det = std::min(min_abs_link_det, links2[idx].abs_det);
            }
        }

        std::vector<PlaquetteValue> plaquettes(static_cast<size_t>(Ntheta * Ntheta));
        double max_abs_plaquette_phase = 0.0;
        for (int j = 0; j < Ntheta; ++j) {
            for (int i = 0; i < Ntheta; ++i) {
                const size_t idx = grid_index(i, j, Ntheta);
                const size_t idx_e1 = grid_index((i + 1) % Ntheta, j, Ntheta);
                const size_t idx_e2 = grid_index(i, (j + 1) % Ntheta, Ntheta);
                const double phase = plaquette_phase(links1[idx], links2[idx_e1], links1[idx_e2], links2[idx]);
                plaquettes[idx] = {phase};
                max_abs_plaquette_phase = std::max(max_abs_plaquette_phase, std::abs(phase));
            }
        }
        const double chern = sum_chern_from_plaquettes(plaquettes);

        std::filesystem::create_directories(std::filesystem::path(args.output_prefix).parent_path());
        write_grid_csv(path_with_suffix(args.output_prefix, "_grid_diagnostics.csv"), points);
        write_link_csv(path_with_suffix(args.output_prefix, "_link_diagnostics.csv"), links1, links2, Ntheta);
        write_plaquette_csv(path_with_suffix(args.output_prefix, "_plaquettes.csv"), plaquettes, Ntheta);
        write_report(path_with_suffix(args.output_prefix, "_report.md"), args, Ntheta, chern, min_abs_link_det, max_abs_plaquette_phase, points);

        std::cout << std::setprecision(17);
        std::cout << "chern=" << chern << "\n";
        std::cout << "nearest_integer=" << std::lround(chern) << "\n";
        std::cout << "min_abs_link_det=" << min_abs_link_det << "\n";
        std::cout << "max_abs_plaquette_phase=" << max_abs_plaquette_phase << "\n";
        (void)pi;
    } catch (const std::exception& err) {
        std::cerr << "run_manybody_chern: " << err.what() << "\n";
        return 1;
    }
    return 0;
}
