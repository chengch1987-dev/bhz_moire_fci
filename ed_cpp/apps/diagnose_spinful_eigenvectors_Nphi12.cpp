#include "HamiltonianTermInput.hpp"
#include "Orbital.hpp"
#include "SlepcSolver.hpp"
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
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr int N1 = 3;
constexpr int N2 = 4;
constexpr int Nup = 4;
constexpr int Ndown = 4;
constexpr int Norb = N1 * N2;
constexpr double SparseHermiticityTolerance = 1e-10;

using Complex = std::complex<double>;
using Clock = std::chrono::steady_clock;

struct Inputs {
    HamiltonianTermInput same_spin_terms;
    std::vector<InterspinDensityTransferTerm> raw_interspin_terms;
    std::vector<InterspinDensityTransferTerm> interspin_terms;
};

struct SectorDimension {
    int K1 = 0;
    int K2 = 0;
    size_t dimension = 0;
};

struct EigenstateRecord {
    double energy = 0.0;
    int K1 = 0;
    int K2 = 0;
    int sector_rank = 0;
    double residual = 0.0;
    double Hdec_expect = 0.0;
    double Hud_expect = 0.0;
};

struct SectorEigenpairs {
    SectorDimension sector;
    std::vector<double> eigenvalues;
    std::vector<std::vector<Complex>> eigenvectors;
    std::vector<double> Hdec_expect;
    std::vector<double> Hud_expect;
    double max_residual = 0.0;
    double hermiticity = 0.0;
    size_t nnz_total = 0;
};

struct CandidateDiagnostic {
    int m = 0;
    double width = std::numeric_limits<double>::quiet_NaN();
    double gap = std::numeric_limits<double>::quiet_NaN();
    double ratio = std::numeric_limits<double>::quiet_NaN();
    std::string sectors_in_first_m;
    std::string next_sector;
};

struct SpectrumDiagnostics {
    double lambda = 0.0;
    int nev = 0;
    std::vector<SectorEigenpairs> sectors;
    std::vector<EigenstateRecord> global_levels;
    std::vector<CandidateDiagnostic> candidate_diagnostics;
    double w9 = std::numeric_limits<double>::quiet_NaN();
    double delta9 = std::numeric_limits<double>::quiet_NaN();
    double R9 = std::numeric_limits<double>::quiet_NaN();
    double max_residual = 0.0;
    double max_hermiticity = 0.0;
    double wall_time_sec = 0.0;
};

struct OccupationSummary {
    double lambda = 0.0;
    std::string scope;
    std::vector<double> n_up;
    std::vector<double> n_down;
};

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

std::filesystem::path output_dir() {
    return repo_path("analysis/spinful_Nphi12_eigenvector_diagnostics");
}

void ensure_output_dir() {
    std::filesystem::create_directories(output_dir());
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

std::vector<SectorDimension> sector_dimensions(const SpinfulBasis& basis) {
    std::vector<SectorDimension> sectors;
    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const SpinfulMomentumSector sector(basis, K1, K2);
            sectors.push_back({K1, K2, sector.size()});
        }
    }
    return sectors;
}

void add_entries(SparseMatrixBuilder& target, const SparseMatrixBuilder& source, Complex scale) {
    for (const auto& entry : source.entries()) {
        target.add(entry.row, entry.col, scale * entry.value);
    }
}

double max_sparse_hermiticity_error(const SparseMatrixBuilder& matrix) {
    if (matrix.nrows() != matrix.ncols()) {
        return std::numeric_limits<double>::infinity();
    }
    std::map<std::pair<int, int>, Complex> entries;
    for (const auto& entry : matrix.entries()) {
        entries[{entry.row, entry.col}] += entry.value;
    }

    double max_error = 0.0;
    for (const auto& [key, value] : entries) {
        const auto reverse = std::make_pair(key.second, key.first);
        const auto it = entries.find(reverse);
        const Complex reverse_value = it == entries.end() ? Complex{0.0, 0.0} : it->second;
        max_error = std::max(max_error, std::abs(value - std::conj(reverse_value)));
    }
    return max_error;
}

double real_expectation(const SparseMatrixBuilder& matrix, const std::vector<Complex>& vector) {
    Complex value = 0.0;
    for (const auto& entry : matrix.entries()) {
        value += std::conj(vector[static_cast<size_t>(entry.row)]) *
                 entry.value *
                 vector[static_cast<size_t>(entry.col)];
    }
    return value.real();
}

SectorEigenpairs solve_sector(
    const Inputs& inputs,
    const SpinfulBasis& basis,
    const SectorDimension& selected,
    int nev,
    double lambda
) {
    const SpinfulMomentumSector sector(basis, selected.K1, selected.K2);
    if (sector.size() != selected.dimension) {
        throw std::runtime_error("spinful sector dimension changed");
    }
    if (nev <= 0 || nev >= static_cast<int>(sector.size())) {
        throw std::runtime_error("invalid nev for spinful eigenvector diagnostics");
    }

    const SpinfulDecoupledHamiltonian decoupled_builder(sector, Norb);
    const SpinfulInterspinHamiltonian interspin_builder(sector, Norb);
    const auto Hdec = decoupled_builder.build_sparse(
        inputs.same_spin_terms.one_body_terms,
        inputs.same_spin_terms.two_body_terms
    );
    const auto Hud = interspin_builder.build_sparse(inputs.interspin_terms);

    SparseMatrixBuilder Htotal(static_cast<int>(sector.size()), static_cast<int>(sector.size()));
    add_entries(Htotal, Hdec, {1.0, 0.0});
    if (std::abs(lambda) > 0.0) {
        add_entries(Htotal, Hud, {lambda, 0.0});
    }
    Htotal.finalize();

    const double hermiticity = max_sparse_hermiticity_error(Htotal);
    if (hermiticity > SparseHermiticityTolerance) {
        throw std::runtime_error("diagnostics sector matrix exceeded Hermiticity tolerance");
    }

    const auto slepc = solve_hermitian_smallest_eigenpairs_with_slepc(Htotal, nev, 1e-12, 10000);
    if (slepc.eigenvalues.size() != static_cast<size_t>(nev) ||
        slepc.eigenvectors.size() != static_cast<size_t>(nev)) {
        throw std::runtime_error("SLEPc returned an unexpected eigenpair count");
    }

    SectorEigenpairs result;
    result.sector = selected;
    result.eigenvalues = slepc.eigenvalues;
    result.eigenvectors = slepc.eigenvectors;
    result.max_residual = slepc.max_residual;
    result.hermiticity = hermiticity;
    result.nnz_total = Htotal.entries().size();
    result.Hdec_expect.reserve(result.eigenvectors.size());
    result.Hud_expect.reserve(result.eigenvectors.size());
    for (const auto& vector : result.eigenvectors) {
        result.Hdec_expect.push_back(real_expectation(Hdec, vector));
        result.Hud_expect.push_back(real_expectation(Hud, vector));
    }
    return result;
}

std::string sector_key(int K1, int K2) {
    return "(" + std::to_string(K1) + "," + std::to_string(K2) + ")";
}

std::string sector_multiset(const std::vector<EigenstateRecord>& levels, size_t count) {
    std::map<std::pair<int, int>, int> counts;
    const size_t n = std::min(count, levels.size());
    for (size_t i = 0; i < n; ++i) {
        ++counts[{levels[i].K1, levels[i].K2}];
    }
    std::ostringstream out;
    bool first = true;
    for (const auto& [sector, multiplicity] : counts) {
        if (!first) {
            out << ";";
        }
        first = false;
        out << sector_key(sector.first, sector.second) << "x" << multiplicity;
    }
    return out.str();
}

CandidateDiagnostic candidate_diagnostic(const std::vector<EigenstateRecord>& levels, int m) {
    CandidateDiagnostic diagnostic;
    diagnostic.m = m;
    if (levels.size() > static_cast<size_t>(m)) {
        diagnostic.width = levels[static_cast<size_t>(m - 1)].energy - levels[0].energy;
        diagnostic.gap = levels[static_cast<size_t>(m)].energy - levels[static_cast<size_t>(m - 1)].energy;
        diagnostic.ratio = diagnostic.width > 0.0
            ? diagnostic.gap / diagnostic.width
            : std::numeric_limits<double>::infinity();
        diagnostic.sectors_in_first_m = sector_multiset(levels, static_cast<size_t>(m));
        diagnostic.next_sector = sector_key(levels[static_cast<size_t>(m)].K1, levels[static_cast<size_t>(m)].K2);
    }
    return diagnostic;
}

SpectrumDiagnostics solve_lambda(
    const Inputs& inputs,
    const SpinfulBasis& basis,
    const std::vector<SectorDimension>& dimensions,
    int nev,
    double lambda
) {
    const auto start = Clock::now();
    SpectrumDiagnostics spectrum;
    spectrum.lambda = lambda;
    spectrum.nev = nev;

    for (const auto& dimension : dimensions) {
        SectorEigenpairs sector = solve_sector(inputs, basis, dimension, nev, lambda);
        spectrum.max_residual = std::max(spectrum.max_residual, sector.max_residual);
        spectrum.max_hermiticity = std::max(spectrum.max_hermiticity, sector.hermiticity);
        for (size_t rank = 0; rank < sector.eigenvalues.size(); ++rank) {
            spectrum.global_levels.push_back({
                sector.eigenvalues[rank],
                sector.sector.K1,
                sector.sector.K2,
                static_cast<int>(rank),
                sector.max_residual,
                sector.Hdec_expect[rank],
                sector.Hud_expect[rank],
            });
        }
        spectrum.sectors.push_back(std::move(sector));
    }

    std::sort(spectrum.global_levels.begin(), spectrum.global_levels.end(), [](const auto& lhs, const auto& rhs) {
        return std::tie(lhs.energy, lhs.K2, lhs.K1, lhs.sector_rank) <
               std::tie(rhs.energy, rhs.K2, rhs.K1, rhs.sector_rank);
    });
    if (spectrum.global_levels.size() > 9) {
        spectrum.w9 = spectrum.global_levels[8].energy - spectrum.global_levels[0].energy;
        spectrum.delta9 = spectrum.global_levels[9].energy - spectrum.global_levels[8].energy;
        spectrum.R9 = spectrum.w9 > 0.0
            ? spectrum.delta9 / spectrum.w9
            : std::numeric_limits<double>::infinity();
    }
    for (const int m : {3, 5, 9, 11}) {
        spectrum.candidate_diagnostics.push_back(candidate_diagnostic(spectrum.global_levels, m));
    }
    spectrum.wall_time_sec = elapsed_seconds(start, Clock::now());
    return spectrum;
}

const SectorEigenpairs& find_sector(const SpectrumDiagnostics& spectrum, int K1, int K2) {
    for (const auto& sector : spectrum.sectors) {
        if (sector.sector.K1 == K1 && sector.sector.K2 == K2) {
            return sector;
        }
    }
    throw std::runtime_error("sector not found in diagnostics spectrum");
}

Complex inner_product(const std::vector<Complex>& lhs, const std::vector<Complex>& rhs) {
    if (lhs.size() != rhs.size()) {
        throw std::runtime_error("cannot overlap eigenvectors with different dimensions");
    }
    Complex value = 0.0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        value += std::conj(lhs[i]) * rhs[i];
    }
    return value;
}

double normalized_overlap(
    const SpectrumDiagnostics& reference,
    size_t reference_count,
    const SpectrumDiagnostics& target,
    size_t target_count
) {
    double trace = 0.0;
    const size_t nref = std::min(reference_count, reference.global_levels.size());
    const size_t ntarget = std::min(target_count, target.global_levels.size());
    for (size_t i = 0; i < nref; ++i) {
        const auto& ref_level = reference.global_levels[i];
        const auto& ref_sector = find_sector(reference, ref_level.K1, ref_level.K2);
        const auto& ref_vector = ref_sector.eigenvectors[static_cast<size_t>(ref_level.sector_rank)];
        for (size_t j = 0; j < ntarget; ++j) {
            const auto& target_level = target.global_levels[j];
            if (target_level.K1 != ref_level.K1 || target_level.K2 != ref_level.K2) {
                continue;
            }
            const auto& target_sector = find_sector(target, target_level.K1, target_level.K2);
            const auto& target_vector = target_sector.eigenvectors[static_cast<size_t>(target_level.sector_rank)];
            trace += std::norm(inner_product(ref_vector, target_vector));
        }
    }
    return reference_count > 0 ? trace / static_cast<double>(reference_count) : std::numeric_limits<double>::quiet_NaN();
}

OccupationSummary occupation_summary(
    const SpectrumDiagnostics& spectrum,
    const SpinfulBasis& basis,
    size_t first_count,
    const std::string& scope
) {
    OccupationSummary summary;
    summary.lambda = spectrum.lambda;
    summary.scope = scope;
    summary.n_up.assign(Norb, 0.0);
    summary.n_down.assign(Norb, 0.0);

    const size_t nstates = std::min(first_count, spectrum.global_levels.size());
    if (nstates == 0) {
        return summary;
    }
    for (size_t level_index = 0; level_index < nstates; ++level_index) {
        const auto& level = spectrum.global_levels[level_index];
        const auto& sector_pairs = find_sector(spectrum, level.K1, level.K2);
        const auto& vector = sector_pairs.eigenvectors[static_cast<size_t>(level.sector_rank)];
        const SpinfulMomentumSector sector(basis, level.K1, level.K2);
        const auto& states = sector.states();
        if (states.size() != vector.size()) {
            throw std::runtime_error("occupation diagnostic sector vector dimension mismatch");
        }
        for (size_t basis_index = 0; basis_index < states.size(); ++basis_index) {
            const double probability = std::norm(vector[basis_index]) / static_cast<double>(nstates);
            for (int orbital = 0; orbital < Norb; ++orbital) {
                if ((states[basis_index].up >> orbital) & 1ULL) {
                    summary.n_up[static_cast<size_t>(orbital)] += probability;
                }
                if ((states[basis_index].down >> orbital) & 1ULL) {
                    summary.n_down[static_cast<size_t>(orbital)] += probability;
                }
            }
        }
    }
    return summary;
}

std::vector<double> parse_lambdas(int argc, char** argv) {
    std::vector<double> lambdas = {0.0, 0.3, 0.4, 0.5, 1.0};
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--lambdas") {
            lambdas.clear();
            std::stringstream ss(argv[i + 1]);
            std::string token;
            while (std::getline(ss, token, ',')) {
                if (!token.empty()) {
                    lambdas.push_back(std::stod(token));
                }
            }
        }
    }
    if (lambdas.empty()) {
        throw std::runtime_error("--lambdas did not contain any values");
    }
    return lambdas;
}

int parse_nev(int argc, char** argv) {
    int nev = 24;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--nev") {
            nev = std::stoi(argv[i + 1]);
        }
    }
    return nev;
}

void write_global_levels(const std::vector<SpectrumDiagnostics>& spectra) {
    std::ofstream out(output_dir() / "global_lowest_levels.csv");
    if (!out) {
        throw std::runtime_error("failed to write global lowest levels");
    }
    out << std::setprecision(17);
    out << "lambda,global_rank,energy,K1,K2,sector_rank,residual,H_dec_expect,H_ud_expect\n";
    for (const auto& spectrum : spectra) {
        const size_t count = std::min<size_t>(30, spectrum.global_levels.size());
        for (size_t rank = 0; rank < count; ++rank) {
            const auto& level = spectrum.global_levels[rank];
            out << spectrum.lambda << ","
                << rank << ","
                << level.energy << ","
                << level.K1 << ","
                << level.K2 << ","
                << level.sector_rank << ","
                << level.residual << ","
                << level.Hdec_expect << ","
                << level.Hud_expect << "\n";
        }
    }
}

void write_subspace_overlap_summary(
    const std::vector<SpectrumDiagnostics>& spectra,
    const std::vector<double>& overlaps
) {
    std::ofstream out(output_dir() / "subspace_overlap_summary.csv");
    if (!out) {
        throw std::runtime_error("failed to write subspace overlap summary");
    }
    out << std::setprecision(17);
    out << "lambda,O9,w9,Delta9,R9,lowest9_sector_multiset\n";
    for (size_t i = 0; i < spectra.size(); ++i) {
        out << spectra[i].lambda << ","
            << overlaps[i] << ","
            << spectra[i].w9 << ","
            << spectra[i].delta9 << ","
            << spectra[i].R9 << ","
            << "\"" << sector_multiset(spectra[i].global_levels, 9) << "\"\n";
    }
}

void write_candidate_manifold_diagnostics(const std::vector<SpectrumDiagnostics>& spectra) {
    std::ofstream out(output_dir() / "candidate_manifold_diagnostics.csv");
    if (!out) {
        throw std::runtime_error("failed to write candidate diagnostics");
    }
    out << std::setprecision(17);
    out << "lambda,m,w_m,Delta_m,R_m,sectors_in_first_m,next_sector\n";
    for (const auto& spectrum : spectra) {
        for (const auto& diagnostic : spectrum.candidate_diagnostics) {
            out << spectrum.lambda << ","
                << diagnostic.m << ","
                << diagnostic.width << ","
                << diagnostic.gap << ","
                << diagnostic.ratio << ","
                << "\"" << diagnostic.sectors_in_first_m << "\","
                << "\"" << diagnostic.next_sector << "\"\n";
        }
    }
}

void write_energy_component_expectations(const std::vector<SpectrumDiagnostics>& spectra) {
    std::ofstream out(output_dir() / "energy_component_expectations.csv");
    if (!out) {
        throw std::runtime_error("failed to write energy component expectations");
    }
    out << std::setprecision(17);
    out << "lambda,rank,K1,K2,energy,H_dec_expect,H_ud_expect\n";
    for (const auto& spectrum : spectra) {
        const size_t count = std::min<size_t>(24, spectrum.global_levels.size());
        for (size_t rank = 0; rank < count; ++rank) {
            const auto& level = spectrum.global_levels[rank];
            out << spectrum.lambda << ","
                << rank << ","
                << level.K1 << ","
                << level.K2 << ","
                << level.energy << ","
                << level.Hdec_expect << ","
                << level.Hud_expect << "\n";
        }
    }
}

void write_occupation_diagnostics(const std::vector<OccupationSummary>& summaries) {
    std::ofstream out(output_dir() / "occupation_diagnostics.csv");
    if (!out) {
        throw std::runtime_error("failed to write occupation diagnostics");
    }
    out << std::setprecision(17);
    out << "lambda,scope,orbital,k1,k2,n_up,n_down,spin_imbalance\n";
    for (const auto& summary : summaries) {
        for (int orbital = 0; orbital < Norb; ++orbital) {
            const auto [k1, k2] = momentum(orbital, N1, N2);
            const double nup = summary.n_up[static_cast<size_t>(orbital)];
            const double ndown = summary.n_down[static_cast<size_t>(orbital)];
            out << summary.lambda << ","
                << summary.scope << ","
                << orbital << ","
                << k1 << ","
                << k2 << ","
                << nup << ","
                << ndown << ","
                << (nup - ndown) << "\n";
        }
    }
}

void write_summary(
    const std::vector<SpectrumDiagnostics>& spectra,
    const std::vector<double>& overlaps,
    double exploratory_O3_lambda1
) {
    std::ofstream out(output_dir() / "eigenvector_diagnostics_summary.txt");
    if (!out) {
        throw std::runtime_error("failed to write text diagnostics summary");
    }
    out << std::setprecision(17);
    out << "stage=selected-lambda-eigenvector-diagnostics\n";
    out << "data_convention=corrected flat-band Gaussian alpha=10\n";
    out << "model_caveat=two-identical-QWZ-channel spinful benchmark; not physical BHZ time-reversed down-channel data\n";
    out << "system=N1xN2_3x4_Nphi12_Nup4_Ndown4\n";
    out << "nev=24\n";
    out << "projected_structure_factor_status=not_computed; corrected target inputs do not include an unambiguous projected density-operator/form-factor CSV for this spinful diagnostic\n";
    out << "occupation_diagnostic_status=completed\n";
    out << "\nO9_table=lambda,O9,w9,Delta9,R9,lowest9_sector_multiset\n";
    for (size_t i = 0; i < spectra.size(); ++i) {
        out << spectra[i].lambda << ","
            << overlaps[i] << ","
            << spectra[i].w9 << ","
            << spectra[i].delta9 << ","
            << spectra[i].R9 << ","
            << sector_multiset(spectra[i].global_levels, 9) << "\n";
    }
    out << "exploratory_O3_lambda1=" << exploratory_O3_lambda1 << "\n";
    out << "\ncandidate_manifolds=lambda,m,w_m,Delta_m,R_m,sectors,next_sector\n";
    for (const auto& spectrum : spectra) {
        for (const auto& diagnostic : spectrum.candidate_diagnostics) {
            out << spectrum.lambda << ","
                << diagnostic.m << ","
                << diagnostic.width << ","
                << diagnostic.gap << ","
                << diagnostic.ratio << ","
                << diagnostic.sectors_in_first_m << ","
                << diagnostic.next_sector << "\n";
        }
    }
    out << "\nenergy_components_first_five=lambda,rank,K1,K2,energy,H_dec,H_ud\n";
    for (const auto& spectrum : spectra) {
        const size_t count = std::min<size_t>(5, spectrum.global_levels.size());
        for (size_t rank = 0; rank < count; ++rank) {
            const auto& level = spectrum.global_levels[rank];
            out << spectrum.lambda << ","
                << rank << ","
                << level.K1 << ","
                << level.K2 << ","
                << level.energy << ","
                << level.Hdec_expect << ","
                << level.Hud_expect << "\n";
        }
    }
    out << "\nconclusion=";
    const double last_O9 = overlaps.empty() ? std::numeric_limits<double>::quiet_NaN() : overlaps.back();
    if (std::isfinite(last_O9) && last_O9 > 0.75) {
        out << "finite-lambda low-energy states retain large overlap with the lambda=0 nine-state product manifold; R9 collapse is primarily broadening/intrusion in this diagnostic.\n";
    } else {
        out << "finite-lambda low-energy states lose substantial overlap with the lambda=0 nine-state product manifold; this indicates genuine low-energy reorganization in this diagnostic.\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    int nev = 24;
    std::vector<double> lambdas;
    try {
        nev = parse_nev(argc, argv);
        lambdas = parse_lambdas(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << "error: " << err.what() << "\n";
        return 1;
    }

    SlepcInitialize(nullptr, nullptr, nullptr, nullptr);

#if !defined(PETSC_USE_COMPLEX)
    PetscPrintf(PETSC_COMM_WORLD, "diagnose_spinful_eigenvectors_Nphi12 requires a complex PETSc/SLEPc build\n");
    SlepcFinalize();
    return 1;
#else
    try {
        ensure_output_dir();

        const Inputs inputs = load_inputs();
        const SpinfulBasis basis(N1, N2, Nup, Ndown);
        const auto dimensions = sector_dimensions(basis);

        std::vector<SpectrumDiagnostics> spectra;
        spectra.reserve(lambdas.size());
        for (const double lambda : lambdas) {
            std::cout << "diagnostics_lambda=" << lambda << "\n";
            spectra.push_back(solve_lambda(inputs, basis, dimensions, nev, lambda));
        }
        if (spectra.empty() || std::abs(spectra.front().lambda) > 1e-12) {
            throw std::runtime_error("first selected lambda must be 0 for reference-overlap diagnostics");
        }

        std::vector<double> overlaps;
        overlaps.reserve(spectra.size());
        for (const auto& spectrum : spectra) {
            overlaps.push_back(normalized_overlap(spectra.front(), 9, spectrum, 9));
        }

        double exploratory_O3_lambda1 = std::numeric_limits<double>::quiet_NaN();
        for (const auto& spectrum : spectra) {
            if (std::abs(spectrum.lambda - 1.0) < 1e-12) {
                exploratory_O3_lambda1 = normalized_overlap(spectra.front(), 3, spectrum, 3);
            }
        }

        std::vector<OccupationSummary> occupations;
        for (const auto& spectrum : spectra) {
            occupations.push_back(occupation_summary(spectrum, basis, 1, "ground"));
            occupations.push_back(occupation_summary(spectrum, basis, 9, "avg_first9"));
        }

        write_global_levels(spectra);
        write_subspace_overlap_summary(spectra, overlaps);
        write_candidate_manifold_diagnostics(spectra);
        write_energy_component_expectations(spectra);
        write_occupation_diagnostics(occupations);
        write_summary(spectra, overlaps, exploratory_O3_lambda1);

        std::cout << std::setprecision(17);
        std::cout << "eigenvectors_retrieved=true\n";
        for (size_t i = 0; i < spectra.size(); ++i) {
            std::cout << "lambda=" << spectra[i].lambda
                      << " O9=" << overlaps[i]
                      << " w9=" << spectra[i].w9
                      << " Delta9=" << spectra[i].delta9
                      << " R9=" << spectra[i].R9
                      << " wall_time_sec=" << spectra[i].wall_time_sec << "\n";
        }
        std::cout << "exploratory_O3_lambda1=" << exploratory_O3_lambda1 << "\n";
        std::cout << "output_dir=analysis/spinful_Nphi12_eigenvector_diagnostics\n";

        SlepcFinalize();
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "error: " << err.what() << "\n";
        SlepcFinalize();
        return 1;
    }
#endif
}
