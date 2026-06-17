#include "SpinfulInterspinHamiltonian.hpp"

#include "SpinfulFermionOps.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

using TermKey = std::array<int, 4>;

TermKey key_for(const InterspinDensityTransferTerm& term) {
    return {term.up_create, term.up_annihilate, term.down_create, term.down_annihilate};
}

TermKey adjoint_key_for(const InterspinDensityTransferTerm& term) {
    return {term.up_annihilate, term.up_create, term.down_annihilate, term.down_create};
}

std::string trim(const std::string& input) {
    const auto first = input.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = input.find_last_not_of(" \t\r\n");
    return input.substr(first, last - first + 1);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(trim(field));
    }
    return fields;
}

int parse_int(const std::string& field, const std::string& label) {
    try {
        size_t pos = 0;
        const int value = std::stoi(field, &pos);
        if (pos != field.size()) {
            throw std::runtime_error("trailing characters");
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error("failed to parse integer field " + label + ": " + field);
    }
}

double parse_finite_double(const std::string& field, const std::string& label) {
    try {
        size_t pos = 0;
        const double value = std::stod(field, &pos);
        if (pos != field.size() || !std::isfinite(value)) {
            throw std::runtime_error("non-finite or trailing characters");
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error("failed to parse finite floating field " + label + ": " + field);
    }
}

void validate_Norb(int Norb) {
    if (Norb < 1 || Norb > 64) {
        throw std::invalid_argument("interspin density-transfer CSV reader requires 1 <= Norb <= 64");
    }
}

void validate_orbital_for_csv(int orbital, int Norb) {
    if (orbital < 0 || orbital >= Norb) {
        throw std::runtime_error("interspin density-transfer orbital index is out of range");
    }
}

}  // namespace

std::vector<InterspinDensityTransferTerm> interspin_density_terms_from_projected_density_csv(
    const std::vector<TwoBodyTerm>& density_transfer_terms
) {
    std::vector<InterspinDensityTransferTerm> terms;
    terms.reserve(density_transfer_terms.size());
    for (const auto& term : density_transfer_terms) {
        terms.push_back({
            term.a,
            term.d,
            term.b,
            term.c,
            term.amplitude,
        });
    }
    return terms;
}

std::vector<InterspinDensityTransferTerm> hermitian_interspin_density_terms_from_projected_density_csv(
    const std::vector<TwoBodyTerm>& density_transfer_terms,
    double drop_tolerance
) {
    return hermitian_interspin_density_terms(
        interspin_density_terms_from_projected_density_csv(density_transfer_terms),
        drop_tolerance
    );
}

std::vector<InterspinDensityTransferTerm> hermitian_interspin_density_terms(
    const std::vector<InterspinDensityTransferTerm>& raw_terms,
    double drop_tolerance
) {
    if (drop_tolerance < 0.0) {
        throw std::invalid_argument("drop_tolerance must be nonnegative");
    }
    std::map<TermKey, std::complex<double>> values;
    for (const auto& term : raw_terms) {
        values[key_for(term)] += 0.5 * term.amplitude;
        values[adjoint_key_for(term)] += 0.5 * std::conj(term.amplitude);
    }

    std::vector<InterspinDensityTransferTerm> terms;
    terms.reserve(values.size());
    for (const auto& item : values) {
        if (std::abs(item.second) <= drop_tolerance) {
            continue;
        }
        terms.push_back({
            item.first[0],
            item.first[1],
            item.first[2],
            item.first[3],
            item.second,
        });
    }
    return terms;
}

std::vector<InterspinDensityTransferTerm> read_interspin_density_transfer_csv(
    const std::string& path,
    int Norb
) {
    validate_Norb(Norb);
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open interspin density-transfer CSV: " + path);
    }

    bool saw_header = false;
    std::vector<InterspinDensityTransferTerm> terms;
    std::string line;
    while (std::getline(input, line)) {
        const std::string stripped = trim(line);
        if (stripped.empty() || stripped[0] == '#') {
            continue;
        }

        if (!saw_header) {
            if (split_csv_line(stripped) != std::vector<std::string>{"up_create", "up_annihilate", "down_create", "down_annihilate", "re", "im"}) {
                throw std::runtime_error("interspin density-transfer CSV has unexpected header");
            }
            saw_header = true;
            continue;
        }

        const auto fields = split_csv_line(stripped);
        if (fields.size() != 6) {
            throw std::runtime_error("interspin density-transfer CSV row does not have 6 fields");
        }
        const int up_create = parse_int(fields[0], "up_create");
        const int up_annihilate = parse_int(fields[1], "up_annihilate");
        const int down_create = parse_int(fields[2], "down_create");
        const int down_annihilate = parse_int(fields[3], "down_annihilate");
        validate_orbital_for_csv(up_create, Norb);
        validate_orbital_for_csv(up_annihilate, Norb);
        validate_orbital_for_csv(down_create, Norb);
        validate_orbital_for_csv(down_annihilate, Norb);
        terms.push_back({
            up_create,
            up_annihilate,
            down_create,
            down_annihilate,
            {parse_finite_double(fields[4], "re"), parse_finite_double(fields[5], "im")},
        });
    }

    if (!saw_header) {
        throw std::runtime_error("interspin density-transfer CSV is missing header");
    }
    return terms;
}

SpinfulInterspinHamiltonian::SpinfulInterspinHamiltonian(
    const SpinfulMomentumSector& sector,
    int Norb
) : sector_(sector), Norb_(Norb) {
    if (Norb_ < 1 || Norb_ > 64) {
        throw std::invalid_argument("SpinfulInterspinHamiltonian requires 1 <= Norb <= 64");
    }
}

SparseMatrixBuilder SpinfulInterspinHamiltonian::build_sparse(
    const std::vector<InterspinDensityTransferTerm>& terms,
    std::complex<double> prefactor,
    double drop_tolerance
) const {
    validate_terms(terms);

    SparseMatrixBuilder matrix(static_cast<int>(sector_.size()), static_cast<int>(sector_.size()));
    for (size_t col = 0; col < sector_.states().size(); ++col) {
        const SpinfulState state = sector_.states()[col];
        for (const auto& term : terms) {
            const SpinfulOpResult result = apply_interspin_density_transfer(
                state,
                term.up_create,
                term.up_annihilate,
                term.down_create,
                term.down_annihilate
            );
            if (!result.valid) {
                continue;
            }
            const int row = sector_.index_of(result.state);
            if (row >= 0) {
                matrix.add(
                    row,
                    static_cast<int>(col),
                    prefactor * term.amplitude * static_cast<double>(result.sign)
                );
            }
        }
    }

    matrix.finalize(drop_tolerance);
    return matrix;
}

void SpinfulInterspinHamiltonian::validate_orbital(int orbital) const {
    if (orbital < 0 || orbital >= Norb_) {
        throw std::invalid_argument("interspin density-transfer orbital index is out of range");
    }
}

void SpinfulInterspinHamiltonian::validate_terms(
    const std::vector<InterspinDensityTransferTerm>& terms
) const {
    for (const auto& term : terms) {
        validate_orbital(term.up_create);
        validate_orbital(term.up_annihilate);
        validate_orbital(term.down_create);
        validate_orbital(term.down_annihilate);
    }
}
